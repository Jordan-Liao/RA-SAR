#!/usr/bin/env python3
"""
Stage 7A: Pure-Source Attribution, Training-Crop / Dual-Scale Study & Pre-Target Freeze
STRICTLY SOURCE-ONLY: `assert d.base.AUDIT.target_reads == 0` enforced from start to finish!
NO target files (`test_factory`, `test_urban`, `test_woodland`) are ever opened in this script!

Executes ALL source-side scientific & methodological requirements BEFORE freezing Stage 7:
  1. Exact Single-Factor Local M1_v2 Attribution (`L1_CE_NoM1` vs Stage 5 `L1_CE_WithM1`, 3 seeds):
     - Matches Stage 5 `L1_CE` BIT-FOR-BIT in initial weight SHA-256 (`init_digest`) AND all 18
       epoch pixel-stream SHA-256 hashes (`epoch_pixel_hashes` verified against Stage 5 manifests!).
     - Only change: `risk_7x7 = 0` during training, validation, and inference.
     - Also fixes 2-channel `Rot90` control so BOTH `p_rev` and `p_tie` rotate by the SAME per-chip k in {1, 3}!
  2. Separate Source-Side Training-Crop & Concentric Dual-Scale Local Study (3 seeds each):
     - Precomputes pure-source counterfactual bank (`11,424 x 4` perturbed views in {diffuse, dir_std,
       hard_wall, real_bg}; Panel C oblique walls 100% sealed out!) with exact `M1_v2` maps & Pass-2 peaks!
     - `V1_Pass2Crop_56` (3 seeds): Same 4-ch `56x56` `LocalSIPCNet` (L3 loss), replacing CleanPeak View-2
       crops with the perturbed image's ACTUAL `Pass2M1Peak +- 4px` (isolates training-crop alignment!).
     - `V2_Pass2Crop_Dual56_84` (3 seeds): Upgrades `V1` with concentric `84x84` anti-AGC context+shadow
       channels (`8-ch` input: 4 tight `56x56` body + 4 `84x84` full-truck & near-shadow -> `112x112`).
     - Inclusion decision into frozen Stage 7 champion is made AUTOMATICALLY on pure-source `master_val`!
  3. Unconfounded Crop, Gate & Counterfactual Sink-Debiasing Locks on `master_val` -> `master_test`:
     - Uses strict half-open `[x0, x1) x [y0, y1)` mask (`< x1` & `< y1`).
     - Includes `(br=0, bu=0)` inside search grid with explicit `guard_floor` fallback.
     - Isolates `beta_r` at IDENTICAL `(a0*, bu*)` (`RelGate(a0*, br*, bu*)` vs `RelCertOnly(a0*, 0, bu*)`),
       and isolates `beta_u` at IDENTICAL `(a0*, br*)` (`RelGate` vs `RelRiskOnly(a0*, br*, 0)`).
     - Compares `Pass2M1Peak` vs `Pass1Peak` vs consistent 2-ch `Rot90Peak` at ONE IDENTICAL FROZEN GATE,
       reporting peak displacement vs clean peak, GT-center distance, GT-box containment %, solo & fused CIs!
     - Locks & tests pure-source counterfactual clutter-sink debiasing (`-lam* r_chip b_clut`, `lam=0` nested).
  4. Writes cryptographic `stage7_pre_target_freeze_manifest.json` (`total_target_reads == 0`)!
"""

import copy
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

OUT_DIR = Path(r"F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage7_final_source_locked_20261128")
OUT_DIR.mkdir(parents=True, exist_ok=True)

S2_DIR = OUT_DIR.parent
S6_DIR = S2_DIR / "stage6_paper_complete_hmt_20261128"
S5_DIR = S2_DIR / "stage5_full_3stage_hmt_20261128"
S4A_DIR = S2_DIR / "stage4a_lean_r4_dynamic_m1_20261128"
S3A_DIR = S2_DIR / "stage3a_cotrain_3seed_20261127"
S2F_DIR = S2_DIR / "stage2f_universal_beta_and_target_20261127"
S2E_DIR = S2_DIR / "stage2e_cloudhead_v2_20261127"
S2D_DIR = S2_DIR / "stage2d_oracle_reversal_gate_20261127"
S2C_DIR = S2_DIR / "stage2c_native_bridge_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")

for _p in (S6_DIR, S5_DIR, S4A_DIR, S3A_DIR, S2F_DIR, S2E_DIR, S2D_DIR, S2C_DIR, S2_DIR, SARATRX_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stage2a1_data as d  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2f_universal_beta_and_target as s2f  # noqa: E402
import stage3a_cotrain_3seed as s3a  # noqa: E402
import stage4a_lean_r4_dynamic_m1 as s4a  # noqa: E402
import stage5_full_3stage_hmt as s5  # noqa: E402
import stage6_paper_complete_hmt as s6  # noqa: E402

SEEDS = [20261128, 20261129, 20261130]
BASE_SEED = 20261128
EPOCHS = 18
BATCH_SIZE = 64
LR_LOCAL = 8e-4
WD_LOCAL = 2e-4
EMA_DECAY = 0.995
N_DOMAINS = 5
LAMBDA_PART = 0.50
LAMBDA_KL = 0.35
LAMBDA_CDAN_MAX = 0.25
CROP56 = 56
CROP84 = 84
LOCAL_IMG_SIZE = 112


# =============================================================================
# GEOMETRY, EXACT 2-CH ROT90, HALF-OPEN RISK SPLIT & DUAL-SCALE LOCAL NETWORK
# =============================================================================
def fixed_box_sz(px: float, py: float, sz: int) -> tuple[int, int, int, int]:
    half = sz / 2.0
    x0 = int(round(px - half))
    y0 = int(round(py - half))
    x0 = max(0, min(128 - sz, x0))
    y0 = max(0, min(128 - sz, y0))
    return x0, y0, x0 + sz, y0 + sz


def peaks_to_boxes_sz(px_arr: np.ndarray, py_arr: np.ndarray, sz: int) -> np.ndarray:
    out = np.empty((len(px_arr), 4), dtype=np.int32)
    for i in range(len(px_arr)):
        out[i] = fixed_box_sz(float(px_arr[i]), float(py_arr[i]), sz)
    return out


def extract_crops_sz_u8(imgs_u8: np.ndarray, boxes: np.ndarray, sz: int) -> np.ndarray:
    N = len(imgs_u8)
    out = np.empty((N, sz, sz), dtype=np.uint8)
    for i in range(N):
        x0, y0, x1, y1 = int(boxes[i, 0]), int(boxes[i, 1]), int(boxes[i, 2]), int(boxes[i, 3])
        out[i] = imgs_u8[i, y0:y1, x0:x1]
    return out


def make_bp_mask_sz(sz: int, device: torch.device, low: float = 0.03, high: float = 0.38) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(sz, device=device), torch.arange(sz, device=device), indexing="ij")
    c = sz / 2.0
    r = torch.sqrt((yy - c) ** 2 + (xx - c) ** 2) / c
    return ((r >= low) & (r <= high)).float().unsqueeze(0).unsqueeze(0)


def build_anti_agc_4ch_sz(crops_u8: torch.Tensor, bp_mask: torch.Tensor) -> torch.Tensor:
    raw01 = crops_u8.float().unsqueeze(1) / 255.0
    log_x = torch.log1p(raw01 * 255.0)
    loc_mean = F.avg_pool2d(log_x, kernel_size=11, stride=1, padding=5)
    loc_lc = (log_x - loc_mean) / 1.5
    f = torch.fft.fft2(raw01.float())
    bp = torch.fft.ifft2(torch.fft.ifftshift(torch.fft.fftshift(f, dim=(-2, -1)) * bp_mask, dim=(-2, -1))).real
    bp_sd = bp.flatten(1).std(dim=1, keepdim=True).clamp_min(1e-4).view(-1, 1, 1, 1)
    bp_n = (bp / bp_sd).clamp(-4.0, 4.0) / 2.0
    dy = F.pad(log_x[:, :, 1:, :] - log_x[:, :, :-1, :], (0, 0, 0, 1))
    dx = F.pad(log_x[:, :, :, 1:] - log_x[:, :, :, :-1], (0, 1, 0, 0))
    grad = torch.sqrt(dx * dx + dy * dy + 1e-6) / 1.5
    x4 = torch.cat([raw01, loc_lc, bp_n, grad], dim=1)
    return F.interpolate(x4, size=(LOCAL_IMG_SIZE, LOCAL_IMG_SIZE), mode="bilinear", align_corners=False)


class DualScaleLocalSIPCNet(nn.Module):
    """
    Concentric Dual-Scale Anti-AGC Local Specialist (8 channels: 4ch 56x56 tight body + 4ch 84x84
    full-truck & near-shadow -> 112x112), sharing exact HighRes-ResNet18 + M1 7x7 risk pooling + CDAN head!
    """

    def __init__(self, in_ch: int = 8, num_classes: int = 40, n_domains: int = N_DOMAINS, rand_dim: int = 256):
        super().__init__()
        bb = tvm.resnet18(weights=None)
        bb.conv1 = nn.Conv2d(in_ch, 64, kernel_size=3, stride=2, padding=1, bias=False)
        bb.maxpool = nn.Identity()
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu)
        self.layer1 = bb.layer1
        self.layer2 = bb.layer2
        self.layer3 = bb.layer3
        self.layer4 = bb.layer4
        self.vis_attn = nn.Sequential(nn.Conv2d(512, 64, kernel_size=1), nn.SiLU(), nn.Conv2d(64, 1, kernel_size=1))
        self.u_rev = nn.Parameter(torch.tensor(math.log(math.expm1(2.0)), dtype=torch.float32))
        self.u_tie = nn.Parameter(torch.tensor(math.log(math.expm1(0.5)), dtype=torch.float32))
        self.head_norm = nn.LayerNorm(512)
        self.head_drop = nn.Dropout(0.30)
        self.classifier = nn.Linear(512, num_classes)
        self.register_buffer("R_f", torch.randn(512, rand_dim) / math.sqrt(512.0))
        self.register_buffer("R_g", torch.randn(num_classes, rand_dim) / math.sqrt(num_classes))
        self.dom_disc = nn.Sequential(
            nn.Linear(rand_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.20), nn.Linear(128, n_domains)
        )

    def forward(self, x_112: torch.Tensor, risk_7x7: torch.Tensor, grl_lambda: float = 0.0):
        f = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x_112)))))
        p_rev = risk_7x7[:, 0].reshape(-1, 49)
        p_tie = risk_7x7[:, 1].reshape(-1, 49)
        dp_rev = p_rev - p_rev.mean(dim=1, keepdim=True)
        dp_tie = p_tie - p_tie.mean(dim=1, keepdim=True)
        s_vis = self.vis_attn(f).reshape(-1, 49)
        w = torch.softmax(s_vis - F.softplus(self.u_rev) * dp_rev - F.softplus(self.u_tie) * dp_tie, dim=1)
        h_loc = torch.bmm(f.flatten(2), w.unsqueeze(-1)).squeeze(-1)
        h_norm = self.head_norm(h_loc)
        logits = self.classifier(self.head_drop(h_norm))
        dom_logits = None
        if grl_lambda > 0.0:
            p_hat = torch.softmax(logits.float(), dim=1).detach()
            h_rev = s5.grad_reverse(h_norm.float(), grl_lambda)
            dom_logits = self.dom_disc((h_rev @ self.R_f) * (p_hat @ self.R_g))
        return logits, f, h_norm, dom_logits


def rotate_m1_2ch_consistent(m1_2ch: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Reviewer fix: Rotates BOTH channels (p_rev, p_tie) of each chip by the EXACT SAME per-chip
    random k in {1 (+90 deg), 3 (-90 deg)}, returning (m1_2ch_rot (N,2,8,8), rev_flat_rot (N,64)).
    """
    rng = np.random.default_rng(seed)
    N = len(m1_2ch)
    ks = rng.choice([1, 3], size=N)
    out = np.empty_like(m1_2ch)
    for i in range(N):
        out[i] = np.rot90(m1_2ch[i], k=int(ks[i]), axes=(1, 2))
    return out, out[:, 0].astype(np.float32).reshape(N, 64)


def rloc_rext_half_open(m1_2ch: np.ndarray, boxes56: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strict half-open [x0, x1) x [y0, y1) interior/exterior risk split."""
    comb = m1_2ch[:, 0].astype(np.float32) + 0.35 * m1_2ch[:, 1].astype(np.float32)
    coords = 16.0 + (np.arange(8, dtype=np.float32) + 0.5) * 12.0
    YY, XX = np.meshgrid(coords, coords, indexing="ij")
    N = len(m1_2ch)
    rl, re = np.empty(N, np.float32), np.empty(N, np.float32)
    for i in range(N):
        x0, y0, x1, y1 = boxes56[i]
        m_in = (XX >= x0) & (XX < x1) & (YY >= y0) & (YY < y1)
        m_out = ~m_in
        rl[i] = float(comb[i][m_in].mean()) if m_in.any() else float(comb[i].mean())
        re[i] = float(comb[i][m_out].mean()) if m_out.any() else float(comb[i].mean())
    return rl, re


def normalized_certainty_np(logits: np.ndarray, T: float) -> np.ndarray:
    z = logits.astype(np.float64) / float(T)
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    p = ez / np.maximum(ez.sum(axis=1, keepdims=True), 1e-12)
    ent = -(p * np.log(np.maximum(p, 1e-12))).sum(axis=1)
    return np.clip(1.0 - ent / math.log(logits.shape[1]), 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def forward_lean_r4_pass2_with_a24(
    r4_enc: nn.Module,
    pre_cache: np.ndarray,
    dp_rev_196: np.ndarray,
    a_rev_attn: float,
    a_rev_pool: float,
    sorted_to_tid: np.ndarray,
    device: torch.device,
    batch_size: int = 192,
) -> tuple[np.ndarray, np.ndarray]:
    """No additional backbone pass: extracts block-24 attention & final logits during Pass 2."""
    r4_enc.eval()
    N = len(pre_cache)
    logits = np.empty((N, 40), dtype=np.float32)
    A24_m1 = np.empty((N, 14, 14), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        x = torch.from_numpy(pre_cache[s:e]).to(device, non_blocking=True)
        dp = torch.from_numpy(dp_rev_196[s:e]).to(device, non_blocking=True).float()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            kb = (-float(a_rev_attn) * dp).unsqueeze(1).unsqueeze(2)
            for bi in range(10, 30):
                blk = r4_enc.blocks[bi]
                if bi == 24:
                    h = blk.norm1(x)
                    B, Nt, C = h.shape
                    nh = blk.attn.num_heads
                    qkv = blk.attn.qkv(h).reshape(B, Nt, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
                    q, k = qkv[0], qkv[1]
                    sc_attn = (q.float() @ k.float().transpose(-2, -1)) * blk.attn.scale + kb.float()
                    A24_m1[s:e] = sc_attn.softmax(dim=-1).mean(dim=(1, 2)).cpu().numpy().reshape(B, 14, 14)
                x = s3a.SIPCHiViT_v3A._forward_block_sdpa(blk, x, kb)
            w = torch.softmax(-float(a_rev_pool) * dp, dim=1)
            h_out = torch.sum(x * w.to(x.dtype).unsqueeze(-1), dim=1)
            lg = r4_enc.head(r4_enc.fc_norm(h_out)).float().cpu().numpy()
            logits[s:e] = lg[:, sorted_to_tid]
    return logits, A24_m1


def acq_bootstrap_diff(ca: np.ndarray, cb: np.ndarray, acqs: np.ndarray, seed: int, n_boot: int = 2000) -> dict:
    diff = (ca - cb).astype(np.float64)
    uniq, inv = np.unique(acqs, return_inverse=True)
    G = len(uniq)
    g_sum = np.bincount(inv, weights=diff, minlength=G)
    g_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    boots = g_sum[idx].sum(axis=1) / g_cnt[idx].sum(axis=1)
    return {
        "diff_pp": round(float(diff.mean() * 100.0), 3),
        "ci95_lo_pp": round(float(np.percentile(boots, 2.5) * 100.0), 3),
        "ci95_hi_pp": round(float(np.percentile(boots, 97.5) * 100.0), 3),
        "n_acqs": int(G),
    }


@torch.no_grad()
def eval_local_any(
    model: nn.Module,
    imgs_u8: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    m1_2ch: np.ndarray,
    bp56: torch.Tensor,
    bp84: torch.Tensor,
    device: torch.device,
    dual_scale: bool = False,
    zero_risk: bool = False,
    bs: int = 256,
) -> np.ndarray:
    model.eval()
    N = len(imgs_u8)
    bx56 = peaks_to_boxes_sz(px, py, CROP56)
    c56 = extract_crops_sz_u8(imgs_u8, bx56, CROP56)
    c84 = extract_crops_sz_u8(imgs_u8, peaks_to_boxes_sz(px, py, CROP84), CROP84) if dual_scale else None
    out = np.empty((N, 40), dtype=np.float32)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        x4_56 = build_anti_agc_4ch_sz(torch.from_numpy(c56[s:e]).to(device, non_blocking=True), bp56)
        if dual_scale:
            x4_84 = build_anti_agc_4ch_sz(torch.from_numpy(c84[s:e]).to(device, non_blocking=True), bp84)
            x_in = torch.cat([x4_56, x4_84], dim=1)
        else:
            x_in = x4_56
        if zero_risk:
            r7 = torch.zeros((e - s, 2, 7, 7), dtype=torch.float32, device=device)
        else:
            r7 = s5.sample_m1_to_crop_7x7(
                torch.from_numpy(m1_2ch[s:e]).to(device, non_blocking=True),
                torch.from_numpy(bx56[s:e]).to(device, non_blocking=True),
            )
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg, _, _, _ = model(x_in, r7, grl_lambda=0.0)
        out[s:e] = lg.float().cpu().numpy()
    return out


# =============================================================================
# STEP 1: BIT-EXACT `L1_CE_NoM1` TRAINING (54/54 EPOCH PIXEL HASHES VERIFIED!)
# =============================================================================
def materialize_s5_epoch_pixels_only(tr_pack: dict, clean_peaks_xy: np.ndarray, ep_seed: int) -> dict:
    """Bit-exact clone of s5.materialize_paired_local_epoch WITHOUT redundant M1 inference."""
    rng = np.random.default_rng(ep_seed)
    n_k = len(tr_pack["keys"])
    N = n_k * 4
    order = rng.permutation(N)
    usable_d = [i for i in range(n_k) if tr_pack["usable_donor"][i]]
    acqs = [k[1:] for k in tr_pack["keys"]]

    crops1 = np.empty((N, CROP56, CROP56), dtype=np.uint8)
    crops2 = np.empty((N, CROP56, CROP56), dtype=np.uint8)
    boxes_shared = np.empty((N, 4), dtype=np.int32)
    lbls = np.empty(N, dtype=np.int64)

    for pos, idx_flat in enumerate(order):
        ki, pi = divmod(int(idx_flat), 4)
        y0 = tr_pack["tifs"][ki, pi]
        px0, py0 = float(clean_peaks_xy[idx_flat, 0]), float(clean_peaks_xy[idx_flat, 1])
        jdx = int(rng.integers(-8, 9))
        jdy = int(rng.integers(-8, 9))
        x0, y0_b, x1, y1_b = s5.fixed_box_56(px0 + jdx, py0 + jdy)
        boxes_shared[pos] = (x0, y0_b, x1, y1_b)
        u = float(rng.random())
        d2 = 0 if u < 0.12 else (1 if u < 0.34 else (2 if u < 0.56 else (3 if u < 0.78 else 4)))
        d_ki = -1
        if d2 == 4:
            while True:
                cand = usable_d[int(rng.integers(len(usable_d)))]
                if acqs[cand] != acqs[ki]:
                    d_ki = cand
                    break
        y2 = s5.perturb_single_domain(
            y0, d2, rng,
            tr_pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
            tr_pack["boxes"][d_ki] if d_ki >= 0 else None,
        )
        crops1[pos] = y0[y0_b:y1_b, x0:x1]
        crops2[pos] = y2[y0_b:y1_b, x0:x1]
        lbls[pos] = tr_pack["lbls"][ki]

    pix_sha = hashlib.sha256(crops1.tobytes() + crops2.tobytes() + boxes_shared.tobytes()).hexdigest()
    return {"crops1": crops1, "crops2": crops2, "boxes": boxes_shared, "lbls": lbls, "pix_sha": pix_sha}


def train_l1_ce_nom1_3seeds(
    tr_pack: dict,
    clean_peaks_tr: np.ndarray,
    val_panels_p1: dict,
    bp56: torch.Tensor,
    bp84: torch.Tensor,
    device: torch.device,
) -> tuple[dict, dict]:
    """Trains 3-seed L1_CE_NoM1 matching Stage 5 L1_CE init_digest & all 18 epoch_pixel_hashes bit-for-bit!"""
    print("\n" + "=" * 82)
    print("S7-1: BIT-EXACT SINGLE-FACTOR `L1_CE_NoM1` TRAINING (54/54 EPOCH HASHES VERIFIED)")
    print("=" * 82, flush=True)

    N_tr = len(clean_peaks_tr)
    steps_per_ep = N_tr // BATCH_SIZE + (1 if (N_tr % BATCH_SIZE) >= 2 else 0)
    models, meta = {}, {}

    for sd in SEEDS:
        s5_man = json.loads((S5_DIR / f"seed{sd}_local_manifest.json").read_text(encoding="utf-8"))
        ckpt_p = OUT_DIR / f"seed{sd}_L1_CE_NoM1.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            if ck.get("verified_54_hashes") is True:
                m = s5.LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
                m.load_state_dict(ck["state_dict"])
                m.eval()
                models[sd] = m
                meta[str(sd)] = {"ckpt_sha256": d.sha(ckpt_p), "best_ep": ck["epoch"], "val_obj": ck["val_obj"], "resumed": True}
                print(f"  [RESUME] Loaded verified {ckpt_p.name} (val_obj={ck['val_obj']*100:.2f}%)", flush=True)
                continue

        t0 = time.time()
        torch.manual_seed(sd)
        m = s5.LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
        init_dig = s5.model_state_digest(m)
        assert init_dig == s5_man["init_digest"], f"Init digest mismatch on {sd}: {init_dig} != {s5_man['init_digest']}"
        em = copy.deepcopy(m)
        m.to(device)
        em.to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=LR_LOCAL, weight_decay=WD_LOCAL)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps_per_ep, eta_min=LR_LOCAL * 0.02)

        best_obj, best_ep, best_sd = -1.0, 0, None
        for ep in range(1, EPOCHS + 1):
            ep_pack = materialize_s5_epoch_pixels_only(tr_pack, clean_peaks_tr, sd * 100 + 6000 + ep)
            assert ep_pack["pix_sha"] == s5_man["epoch_pixel_hashes"][ep - 1], f"Pixel hash mismatch {sd} ep {ep}!"

            m.train()
            N = len(ep_pack["lbls"])
            for s in range(0, N, BATCH_SIZE):
                e = min(N, s + BATCH_SIZE)
                if e - s < 2:
                    continue
                c1 = torch.from_numpy(ep_pack["crops1"][s:e]).to(device, non_blocking=True)
                c2 = torch.from_numpy(ep_pack["crops2"][s:e]).to(device, non_blocking=True)
                yb = torch.from_numpy(ep_pack["lbls"][s:e]).to(device, non_blocking=True)
                x1 = build_anti_agc_4ch_sz(c1, bp56)
                x2 = build_anti_agc_4ch_sz(c2, bp56)
                rz = torch.zeros((e - s, 2, 7, 7), dtype=torch.float32, device=device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lg1, _, _, _ = m(x1, rz, grl_lambda=0.0)
                    lg2, _, _, _ = m(x2, rz, grl_lambda=0.0)
                    loss = 0.5 * (F.cross_entropy(lg1, yb, label_smoothing=0.08) + F.cross_entropy(lg2, yb, label_smoothing=0.08))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
                sched.step()
                s2c.update_ema_trainable(em, m, EMA_DECAY)

            if ep in (6, 10, 14, 16, 17, 18):
                vaccs = {}
                for pk_n, vp in val_panels_p1.items():
                    lg_v = eval_local_any(em, vp["imgs"], vp["px_p1"], vp["py_p1"], vp["m1_2ch"], bp56, bp84, device, dual_scale=False, zero_risk=True)
                    vaccs[pk_n] = float((lg_v.argmax(1) == vp["lbls"]).mean())
                obj = float(np.mean(list(vaccs.values())))
                if obj > best_obj:
                    best_obj, best_ep = obj, ep
                    best_sd = {k: v.cpu() for k, v in em.state_dict().items()}

        torch.save(
            {
                "state_dict": best_sd,
                "seed": sd,
                "arm": "L1_CE_NoM1",
                "epoch": best_ep,
                "val_obj": round(best_obj, 6),
                "init_digest": init_dig,
                "verified_54_hashes": True,
            },
            ckpt_p,
        )
        m_cpu = s5.LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
        m_cpu.load_state_dict(best_sd)
        m_cpu.eval()
        models[sd] = m_cpu
        meta[str(sd)] = {
            "init_digest_matched_s5": init_dig,
            "all_18_epoch_pixel_hashes_matched_s5": True,
            "best_ep": best_ep,
            "val_obj": round(best_obj, 6),
            "s5_L1_CE_val_obj": s5_man["training_summary"]["L1_CE"]["best_val_obj"],
            "ckpt_sha256": d.sha(ckpt_p),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"  [Seed {sd} L1_CE_NoM1] 18/18 ep hashes BIT-EXACT | best_ep={best_ep} val_obj={best_obj*100:.2f}% "
            f"(vs S5 L1_CE={s5_man['training_summary']['L1_CE']['best_val_obj']*100:.2f}%) ({time.time()-t0:.1f}s)",
            flush=True,
        )
        del m, em, opt
        torch.cuda.empty_cache()

    assert d.base.AUDIT.target_reads == 0
    return models, meta


# =============================================================================
# STEP 2: SEPARATE SOURCE-SIDE PASS2-CROP & DUAL-SCALE (56+84) STUDY (3 SEEDS)
# =============================================================================
def precompute_pass2_counterfactual_bank(
    tr_pack: dict,
    r4_enc: nn.Module,
    m1_bank: dict,
    bp224: torch.Tensor,
    sorted_to_tid: np.ndarray,
    device: torch.device,
) -> dict:
    """
    Precomputes 4 perturbed counterfactual views per training chip (dom 1..4; dom 0 = clean/AGC)
    along with their exact M1_v2 8x8 maps AND exact Pass-2 M1-modulated blk24 peaks!
    """
    cache_p = OUT_DIR / "cache_train_pass2_bank.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        print(f"  [CACHE HIT] Loaded {cache_p.name}", flush=True)
        return {k: z[k] for k in z.files}

    t0 = time.time()
    n_k = len(tr_pack["keys"])
    N = n_k * 4
    usable_d = [i for i in range(n_k) if tr_pack["usable_donor"][i]]
    acqs = [k[1:] for k in tr_pack["keys"]]
    rng = np.random.default_rng(BASE_SEED + 777)

    # Views: 0=AGC_clean, 1=diffuse, 2=dir_std, 3=hard_wall, 4=real_bg (5 balanced counterfactual domains!)
    pert_imgs = np.empty((5, N, 128, 128), dtype=np.uint8)
    pert_m1 = np.empty((5, N, 2, 8, 8), dtype=np.float16)
    pert_peaks = np.empty((5, N, 2), dtype=np.float32)
    lbls = np.empty(N, dtype=np.int64)

    for v_dom in range(5):
        tv = time.time()
        pos = 0
        for ki in range(n_k):
            for pi in range(4):
                y0 = tr_pack["tifs"][ki, pi]
                d_ki = -1
                if v_dom == 4:
                    while True:
                        cand = usable_d[int(rng.integers(len(usable_d)))]
                        if acqs[cand] != acqs[ki]:
                            d_ki = cand
                            break
                pert_imgs[v_dom, pos] = s5.perturb_single_domain(
                    y0, v_dom, rng,
                    tr_pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
                    tr_pack["boxes"][d_ki] if d_ki >= 0 else None,
                )
                lbls[pos] = tr_pack["lbls"][ki]
                pos += 1

        imgs_v = pert_imgs[v_dom]
        z0 = np.zeros(N, np.int64)
        _, _, pre10 = s4a.run_lean_r4_pass1(r4_enc, imgs_v, bp224, sorted_to_tid, device, cache_block=10)
        cm = s5.compute_m1_fixed_maps_full(imgs_v, m1_bank, device, BASE_SEED + 2000 + v_dom)
        dp = s4a.project_and_center_rev_maps(cm["Ea_rev"], z0, z0)
        _, A24_p2 = forward_lean_r4_pass2_with_a24(r4_enc, pre10, dp, 3.0, 11.2, sorted_to_tid, device)
        del pre10
        px, py, _, _ = s4a.attn_to_peak_shift(A24_p2)
        pert_m1[v_dom] = cm["m1_2ch"]
        pert_peaks[v_dom, :, 0] = px
        pert_peaks[v_dom, :, 1] = py
        print(f"  Precomputed bank dom={v_dom} ({N} chips, {time.time()-tv:.1f}s)", flush=True)

    bank = {"pert_imgs": pert_imgs, "pert_m1": pert_m1, "pert_peaks": pert_peaks, "lbls": lbls}
    np.savez_compressed(cache_p, **bank)
    print(f"  Saved Pass-2 counterfactual bank -> {cache_p.name} ({time.time()-t0:.1f}s)", flush=True)
    return bank


def train_pass2_and_dualscale_arms(
    tr_clean_imgs: np.ndarray,
    clean_peaks_tr: np.ndarray,
    clean_m1_tr: np.ndarray,
    bank: dict,
    val_panels: dict,
    bp56: torch.Tensor,
    bp84: torch.Tensor,
    device: torch.device,
) -> tuple[dict, dict, dict]:
    """
    Trains TWO separate 3-seed pure-source candidate arms (decided strictly on master_val!):
      - `V1_Pass2Crop_56`      : 4-ch 56x56 LocalSIPCNet, View 1 = clean@CleanPeak, View 2 = pert@PertPass2Peak!
      - `V2_Pass2Crop_Dual56_84`: 8-ch Concentric Dual-Scale (56x56 + 84x84), same Pass2Peak training!
    Note: In both V1 and V2, View 1 and View 2 no longer share pixel-aligned spatial grids when Pass2Peak shifts,
    so we use visibility-weighted KL logit consistency + 5-domain CDAN (omitting pixel-grid cosine tie when shifted >6px).
    """
    print("\n" + "=" * 82)
    print("S7-2: PURE-SOURCE PASS2-CROP (`V1`) & DUAL-SCALE 56+84 (`V2`) TRAINING (3 SEEDS)")
    print("=" * 82, flush=True)

    N_tr = len(tr_clean_imgs)
    steps_per_ep = N_tr // BATCH_SIZE + (1 if (N_tr % BATCH_SIZE) >= 2 else 0)
    v1_models, v2_models, meta = {}, {}, {"V1_Pass2Crop_56": {}, "V2_Pass2Crop_Dual56_84": {}}

    for arm_name, dual_scale, dst_dict in [
        ("V1_Pass2Crop_56", False, v1_models),
        ("V2_Pass2Crop_Dual56_84", True, v2_models),
    ]:
        for sd in SEEDS:
            ckpt_p = OUT_DIR / f"seed{sd}_{arm_name}.pt"
            if ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                m = DualScaleLocalSIPCNet(in_ch=8) if dual_scale else s5.LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
                m.load_state_dict(ck["state_dict"])
                m.eval()
                dst_dict[sd] = m
                meta[arm_name][str(sd)] = {"ckpt_sha256": d.sha(ckpt_p), "best_ep": ck["epoch"], "val_obj": ck["val_obj"], "resumed": True}
                print(f"  [RESUME] Loaded {ckpt_p.name} (val_obj={ck['val_obj']*100:.2f}%)", flush=True)
                continue

            t0 = time.time()
            torch.manual_seed(sd + (200 if dual_scale else 100))
            m = DualScaleLocalSIPCNet(in_ch=8) if dual_scale else s5.LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
            em = copy.deepcopy(m)
            m.to(device)
            em.to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=LR_LOCAL, weight_decay=WD_LOCAL)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps_per_ep, eta_min=LR_LOCAL * 0.02)
            rng = np.random.default_rng(sd + 7000)

            best_obj, best_ep, best_sd = -1.0, 0, None
            lbls_all = bank["lbls"]

            for ep in range(1, EPOCHS + 1):
                m.train()
                order = rng.permutation(N_tr)
                prog = float(ep - 1) / float(max(1, EPOCHS - 1))
                grl_lam = LAMBDA_CDAN_MAX * (2.0 / (1.0 + math.exp(-8.0 * prog)) - 1.0)

                # Sample domain per chip for View 2 (12% dom0, 22% each dom1..4)
                u_dom = rng.random(N_tr)
                d2_arr = np.where(u_dom < 0.12, 0, np.where(u_dom < 0.34, 1, np.where(u_dom < 0.56, 2, np.where(u_dom < 0.78, 3, 4)))).astype(np.int64)
                jx1 = rng.integers(-6, 7, size=N_tr)
                jy1 = rng.integers(-6, 7, size=N_tr)
                jx2 = rng.integers(-4, 5, size=N_tr)
                jy2 = rng.integers(-4, 5, size=N_tr)

                for s in range(0, N_tr, BATCH_SIZE):
                    e = min(N_tr, s + BATCH_SIZE)
                    if e - s < 2:
                        continue
                    idx = order[s:e]
                    d2b = d2_arr[s:e]

                    px1 = clean_peaks_tr[idx, 0] + jx1[s:e]
                    py1 = clean_peaks_tr[idx, 1] + jy1[s:e]
                    px2 = bank["pert_peaks"][d2b, idx, 0] + jx2[s:e]
                    py2 = bank["pert_peaks"][d2b, idx, 1] + jy2[s:e]

                    im1 = tr_clean_imgs[idx]
                    im2 = bank["pert_imgs"][d2b, idx]
                    bx1_56 = peaks_to_boxes_sz(px1, py1, CROP56)
                    bx2_56 = peaks_to_boxes_sz(px2, py2, CROP56)

                    x1 = build_anti_agc_4ch_sz(torch.from_numpy(extract_crops_sz_u8(im1, bx1_56, CROP56)).to(device, non_blocking=True), bp56)
                    x2 = build_anti_agc_4ch_sz(torch.from_numpy(extract_crops_sz_u8(im2, bx2_56, CROP56)).to(device, non_blocking=True), bp56)
                    if dual_scale:
                        x1_84 = build_anti_agc_4ch_sz(torch.from_numpy(extract_crops_sz_u8(im1, peaks_to_boxes_sz(px1, py1, CROP84), CROP84)).to(device, non_blocking=True), bp84)
                        x2_84 = build_anti_agc_4ch_sz(torch.from_numpy(extract_crops_sz_u8(im2, peaks_to_boxes_sz(px2, py2, CROP84), CROP84)).to(device, non_blocking=True), bp84)
                        x1 = torch.cat([x1, x1_84], dim=1)
                        x2 = torch.cat([x2, x2_84], dim=1)

                    r1 = s5.sample_m1_to_crop_7x7(torch.from_numpy(clean_m1_tr[idx]).to(device, non_blocking=True), torch.from_numpy(bx1_56).to(device, non_blocking=True))
                    r2 = s5.sample_m1_to_crop_7x7(torch.from_numpy(bank["pert_m1"][d2b, idx]).to(device, non_blocking=True), torch.from_numpy(bx2_56).to(device, non_blocking=True))
                    yb = torch.from_numpy(lbls_all[idx]).to(device, non_blocking=True)
                    d1_t = torch.zeros_like(yb)
                    d2_t = torch.from_numpy(d2b).to(device, non_blocking=True)
                    close_mask = torch.from_numpy((np.hypot(px1 - px2, py1 - py2) <= 6.0).astype(np.float32)).to(device, non_blocking=True)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        lg1, fsp1, _, dom1_lg = m(x1, r1, grl_lambda=grl_lam)
                        lg2, fsp2, _, dom2_lg = m(x2, r2, grl_lambda=grl_lam)
                        loss = 0.5 * (F.cross_entropy(lg1, yb, label_smoothing=0.08) + F.cross_entropy(lg2, yb, label_smoothing=0.08))

                        # Same-part cosine invariance ONLY on pairs whose centers remain within <=6px
                        m_clear = ((1.0 - r1[:, 0]) * (1.0 - r2[:, 0])).clamp(0.0, 1.0) * close_mask[:, None, None]
                        if float(m_clear.sum().item()) > 1.0:
                            cos_sp = (F.normalize(fsp1.float(), dim=1) * F.normalize(fsp2.float(), dim=1)).sum(dim=1)
                            loss = loss + LAMBDA_PART * (((1.0 - cos_sp) * m_clear).sum() / m_clear.sum().clamp_min(1.0))

                        w_vis = (1.0 - r2[:, 0].mean(dim=(1, 2))).clamp(0.1, 1.0)
                        p1_t = F.softmax(lg1.float().detach() / 1.5, dim=1)
                        lp2_t = F.log_softmax(lg2.float() / 1.5, dim=1)
                        loss_kl = (F.kl_div(lp2_t, p1_t, reduction="none").sum(dim=1) * w_vis).mean()
                        loss = loss + LAMBDA_KL * loss_kl
                        if dom1_lg is not None:
                            loss_dom = 0.5 * (F.cross_entropy(dom1_lg, d1_t) + F.cross_entropy(dom2_lg, d2_t))
                            loss = loss + loss_dom

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                    opt.step()
                    sched.step()
                    s2c.update_ema_trainable(em, m, EMA_DECAY)

                if ep in (6, 10, 14, 16, 17, 18):
                    vaccs = {}
                    for pk_n, vp in val_panels.items():
                        lg_v = eval_local_any(em, vp["imgs"], vp["px_p2"], vp["py_p2"], vp["m1_2ch"], bp56, bp84, device, dual_scale=dual_scale, zero_risk=False)
                        vaccs[pk_n] = float((lg_v.argmax(1) == vp["lbls"]).mean())
                    obj = float(np.mean(list(vaccs.values())))
                    if obj > best_obj:
                        best_obj, best_ep = obj, ep
                        best_sd = {k: v.cpu() for k, v in em.state_dict().items()}

            torch.save({"state_dict": best_sd, "seed": sd, "arm": arm_name, "epoch": best_ep, "val_obj": round(best_obj, 6)}, ckpt_p)
            m_cpu = DualScaleLocalSIPCNet(in_ch=8) if dual_scale else s5.LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
            m_cpu.load_state_dict(best_sd)
            m_cpu.eval()
            dst_dict[sd] = m_cpu
            meta[arm_name][str(sd)] = {"best_ep": best_ep, "val_obj": round(best_obj, 6), "ckpt_sha256": d.sha(ckpt_p), "elapsed_s": round(time.time() - t0, 1)}
            print(f"  [Seed {sd} {arm_name:23s}] best_ep={best_ep} val_obj(Pass2)={best_obj*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)
            del m, em, opt
            torch.cuda.empty_cache()

    assert d.base.AUDIT.target_reads == 0
    return v1_models, v2_models, meta


def main():
    t0 = time.time()
    device = torch.device("cuda")
    script_sha = d.sha(Path(__file__).resolve())
    print("=" * 82)
    print("STAGE 7A: PURE-SOURCE ATTRIBUTION, CANDIDATE TRAINING & PRE-TARGET FREEZE")
    print("=" * 82, flush=True)

    ms = d.base.build_master_split(np.random.default_rng(20261127))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    sorted_to_tid = s4a.build_sorted_to_tid(ms, cls_names)
    tif = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    r4_enc, r4_sha = s4a.load_frozen_lean_r4(device)
    m1_bank = s2f.load_frozen_m1_bank(S2E_DIR / "M1_MLP_v2", device)
    bp224 = s2c.make_bp_mask_224(device, 0.02, 0.30)
    bp56 = s5.make_bp_mask_56(device)
    bp84 = make_bp_mask_sz(CROP84, device)

    # Load frozen Stage 5 L1_CE & L3_PairInv_CDAN (3 seeds each)
    s5_l1, s5_l3 = {}, {}
    for sd in SEEDS:
        for an, dst in [("L1_CE", s5_l1), ("L3_PairInv_CDAN", s5_l3)]:
            ck = torch.load(S5_DIR / f"seed{sd}_{an}.pt", map_location="cpu", weights_only=False)
            m = s5.LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
            m.load_state_dict(ck["state_dict"])
            dst[sd] = m.eval()

    # Precompute clean training peaks & M1 maps
    tr_imgs_flat = tif["train"]["tifs"].reshape(-1, 128, 128)
    A24_tr, _, _ = s4a.run_lean_r4_pass1(r4_enc, tr_imgs_flat, bp224, sorted_to_tid, device, cache_block=24)
    px_tr, py_tr, _, _ = s4a.attn_to_peak_shift(A24_tr)
    clean_peaks_tr = np.stack([px_tr, py_tr], axis=-1).astype(np.float32)
    clean_m1_tr = s5.compute_m1_fixed_maps_full(tr_imgs_flat, m1_bank, device, BASE_SEED + 100)["m1_2ch"]
    del A24_tr

    # Build pure-source val & test panels with BOTH Pass-1 AND Pass-2 M1 peaks + consistent 2-ch Rot90!
    def build_full_source_panel(split: str, ptype: str, sh: int, soff: int) -> dict:
        pk = s4a.build_source_panel_with_shift(tif[split], ptype, sh, soff)
        imgs, y, acqs, gt_c = pk["imgs"], pk["lbls"], pk["acqs"], pk["gt_centers"]
        N = len(y)
        z0 = np.zeros(N, np.int64)
        wh = np.repeat(np.array([[b[2] - b[0], b[3] - b[1]] for b in tif[split]["boxes"]], np.float32), 4, axis=0)
        gt_boxes = np.stack([gt_c[:, 0] - wh[:, 0] / 2, gt_c[:, 1] - wh[:, 1] / 2, gt_c[:, 0] + wh[:, 0] / 2, gt_c[:, 1] + wh[:, 1] / 2], axis=1)

        A24_p1, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, imgs, bp224, sorted_to_tid, device, cache_block=10)
        px_p1, py_p1, _, _ = s4a.attn_to_peak_shift(A24_p1)
        cm = s5.compute_m1_fixed_maps_full(imgs, m1_bank, device, BASE_SEED + soff + 5)
        m1_rot2ch, rev_rot_flat = rotate_m1_2ch_consistent(cm["m1_2ch"], BASE_SEED + soff + 77)

        dp_ea = s4a.project_and_center_rev_maps(cm["Ea_rev"], z0, z0)
        dp_rot = s4a.project_and_center_rev_maps(rev_rot_flat, z0, z0)
        Lg_m1, A24_p2 = forward_lean_r4_pass2_with_a24(r4_enc, pre10, dp_ea, 3.0, 11.2, sorted_to_tid, device)
        _, A24_rot = forward_lean_r4_pass2_with_a24(r4_enc, pre10, dp_rot, 3.0, 11.2, sorted_to_tid, device)
        del pre10

        px_p2, py_p2, _, _ = s4a.attn_to_peak_shift(A24_p2)
        px_rt, py_rt, _, _ = s4a.attn_to_peak_shift(A24_rot)
        r_chip = (cm["m1_2ch"][:, 0].astype(np.float32) + 0.35 * cm["m1_2ch"][:, 1].astype(np.float32)).mean(axis=(1, 2))
        return {
            "imgs": imgs, "lbls": y, "acqs": acqs, "gt_centers": gt_c, "gt_boxes": gt_boxes,
            "L_r4": L_r4, "Lg_m1": Lg_m1,
            "m1_2ch": cm["m1_2ch"], "m1_rot2ch": m1_rot2ch, "r_chip": r_chip,
            "px_p1": px_p1, "py_p1": py_p1,
            "px_p2": px_p2, "py_p2": py_p2,
            "px_rt": px_rt, "py_rt": py_rt,
        }

    print("\nBuilding pure-source val & test panels (target_reads == 0)...", flush=True)
    val_panels = {
        "clean": build_full_source_panel("val", "clean", 0, 321000),
        "panel_a": build_full_source_panel("val", "panel_a_std", 0, 322000),
        "panel_b_sh0": build_full_source_panel("val", "panel_b_hard_dir", 0, 323000),
        "panel_b_sh16": build_full_source_panel("val", "panel_b_hard_dir", 16, 324000),
    }
    test_panels = {
        "clean": build_full_source_panel("test", "clean", 0, 331000),
        "panel_a_sh0": build_full_source_panel("test", "panel_a_std", 0, 332000),
        "panel_b_sh0": build_full_source_panel("test", "panel_b_hard_dir", 0, 333000),
        "panel_b_sh16": build_full_source_panel("test", "panel_b_hard_dir", 16, 334000),
        "panel_c_sh0": build_full_source_panel("test", "panel_c_unseen", 0, 335000),
        "panel_c_sh16": build_full_source_panel("test", "panel_c_unseen", 16, 336000),
    }
    assert d.base.AUDIT.target_reads == 0

    # S7-1: Train 3-seed bit-exact L1_CE_NoM1
    l1_nom1, s7_1_meta = train_l1_ce_nom1_3seeds(tif["train"], clean_peaks_tr, val_panels, bp56, bp84, device)

    # S7-2: Precompute counterfactual Pass2 bank & train V1_Pass2Crop_56 + V2_Pass2Crop_Dual56_84
    bank = precompute_pass2_counterfactual_bank(tif["train"], r4_enc, m1_bank, bp224, sorted_to_tid, device)
    v1_models, v2_models, s7_2_meta = train_pass2_and_dualscale_arms(
        tr_imgs_flat, clean_peaks_tr, clean_m1_tr, bank, val_panels, bp56, bp84, device
    )
    del bank

    # Compute pure-source 40-D clutter logit-drift vector b_clut strictly on master_train (3,200 paired chips)!
    pk_tr_cln = s4a.build_source_panel_with_shift(tif["train"], "clean", 0, 310000)
    pk_tr_b = s4a.build_source_panel_with_shift(tif["train"], "panel_b_hard_dir", 0, 311000)
    sub_idx = np.sort(np.random.default_rng(BASE_SEED + 7).choice(len(pk_tr_cln["lbls"]), size=3200, replace=False))

    def _glob_sub(im_s, sadd):
        N = len(im_s)
        z0 = np.zeros(N, np.int64)
        _, _, p10 = s4a.run_lean_r4_pass1(r4_enc, im_s, bp224, sorted_to_tid, device, cache_block=10)
        cm = s5.compute_m1_fixed_maps_full(im_s, m1_bank, device, BASE_SEED + sadd)
        dp = s4a.project_and_center_rev_maps(cm["Ea_rev"], z0, z0)
        lg, _ = s4a.forward_lean_r4_from_cache(r4_enc, p10, 10, dp, 10, 3.0, 11.2, sorted_to_tid, device)
        rc = (cm["m1_2ch"][:, 0].astype(np.float32) + 0.35 * cm["m1_2ch"][:, 1].astype(np.float32)).mean(axis=(1, 2))
        return lg, rc

    lg_c0, rc0 = _glob_sub(pk_tr_cln["imgs"][sub_idx], 901)
    lg_cb, rcb = _glob_sub(pk_tr_b["imgs"][sub_idx], 902)
    del pk_tr_cln, pk_tr_b
    raw_drift = (lg_cb - lg_c0).mean(axis=0) / max(float((rcb - rc0).mean()), 1e-4)
    b_clut = (raw_drift - raw_drift.mean()).astype(np.float32)
    np.save(OUT_DIR / "b_clut_pure_source_40d.npy", b_clut)

    # =========================================================================
    # PURE-SOURCE SELECTION & LOCKING ON `master_val` (ZERO TARGET READS!)
    # =========================================================================
    print("\n" + "=" * 82)
    print("S7-3: PURE-SOURCE CANDIDATE SELECTION & UNCONFOUNDED GATE LOCK ON `master_val`")
    print("=" * 82, flush=True)

    # Compare S5_L3 (CleanCrop_56) vs V1_Pass2Crop_56 vs V2_Pass2Crop_Dual56_84 on master_val (Pass-2 crops!)
    cand_val_scores = {}
    val_local_logits = {k: { vp_k: {} for vp_k in val_panels } for k in ("S5_L3_56", "V1_Pass2_56", "V2_Pass2_Dual56_84")}
    for cname, mdict, is_dual in [
        ("S5_L3_56", s5_l3, False),
        ("V1_Pass2_56", v1_models, False),
        ("V2_Pass2_Dual56_84", v2_models, True),
    ]:
        all4, stress2 = [], []
        for sd in SEEDS:
            ml = mdict[sd].to(device)
            for vp_k, vp in val_panels.items():
                val_local_logits[cname][vp_k][sd] = eval_local_any(ml, vp["imgs"], vp["px_p2"], vp["py_p2"], vp["m1_2ch"], bp56, bp84, device, dual_scale=is_dual, zero_risk=False)
            ml.cpu()
            a4 = float(np.mean([(val_local_logits[cname][k][sd].argmax(1) == val_panels[k]["lbls"]).mean() for k in ("clean", "panel_a", "panel_b_sh0", "panel_b_sh16")]))
            s2 = float(np.mean([(val_local_logits[cname][k][sd].argmax(1) == val_panels[k]["lbls"]).mean() for k in ("panel_b_sh0", "panel_b_sh16")]))
            all4.append(a4)
            stress2.append(s2)
        cand_val_scores[cname] = {"val_4panel_mean": round(float(np.mean(all4)), 5), "val_stress_b_mean": round(float(np.mean(stress2)), 5)}
        print(f"  [Local Candidate val] {cname:22s}: 4-panel={cand_val_scores[cname]['val_4panel_mean']*100:.2f}% | stress_B={cand_val_scores[cname]['val_stress_b_mean']*100:.2f}%", flush=True)

    # Pre-declared source-only winner selection (highest val_stress_b_mean subject to val_4panel_mean >= S5_L3 - 0.003)
    s5_floor = cand_val_scores["S5_L3_56"]["val_4panel_mean"] - 0.003
    eligible_locals = [c for c in ("S5_L3_56", "V1_Pass2_56", "V2_Pass2_Dual56_84") if cand_val_scores[c]["val_4panel_mean"] >= s5_floor]
    chosen_local_name = max(eligible_locals, key=lambda c: cand_val_scores[c]["val_stress_b_mean"])
    print(f"  >>> PURE-SOURCE SELECTED LOCAL SPECIALIST: {chosen_local_name}", flush=True)

    # Lock Global Sink-Debiasing lambda* on master_val (0.0 included!)
    st_names = ("panel_a", "panel_b_sh0", "panel_b_sh16")
    guard_floor = float((val_panels["panel_a"]["Lg_m1"].argmax(1) == val_panels["panel_a"]["lbls"]).mean()) - 0.010
    lam_cands = []
    for lam in (0.0, 0.25, 0.50, 0.75):
        pa = float(((val_panels["panel_a"]["Lg_m1"] - lam * val_panels["panel_a"]["r_chip"][:, None] * b_clut[None, :]).argmax(1) == val_panels["panel_a"]["lbls"]).mean())
        pb = 0.5 * sum(
            float(((val_panels[k]["Lg_m1"] - lam * val_panels[k]["r_chip"][:, None] * b_clut[None, :]).argmax(1) == val_panels[k]["lbls"]).mean())
            for k in ("panel_b_sh0", "panel_b_sh16")
        )
        lam_cands.append((lam, pb, pa))
    best_lam = max([c for c in lam_cands if c[2] >= guard_floor] or [lam_cands[0]], key=lambda c: c[1])[0]
    print(f"  [Sink-Debias val] cands={[(c[0], round(c[1]*100,2), round(c[2]*100,2)) for c in lam_cands]} -> lam*={best_lam}", flush=True)

    # Lock NLL temperatures & unconfounded RelGate both for Frozen S5_L3 (Primary Interface Lock) AND Chosen Local!
    val_r_p2 = {k: rloc_rext_half_open(val_panels[k]["m1_2ch"], peaks_to_boxes_sz(val_panels[k]["px_p2"], val_panels[k]["py_p2"], CROP56)) for k in st_names}
    y_st = np.concatenate([val_panels[k]["lbls"] for k in st_names])

    def lock_gate_for(loc_key: str, use_debias: bool) -> dict:
        Lg_dict = {
            k: val_panels[k]["Lg_m1"] - (best_lam if use_debias else 0.0) * val_panels[k]["r_chip"][:, None] * b_clut[None, :]
            for k in st_names
        }
        T_g = s6.fit_temperature_nll(np.concatenate([Lg_dict[k] for k in st_names]), y_st)
        T_l = round(float(np.mean([s6.fit_temperature_nll(np.concatenate([val_local_logits[loc_key][k][sd] for k in st_names]), y_st) for sd in SEEDS])), 4)

        def _sc(a0, br, bu, uc):
            sa, sb = [], []
            for sd in SEEDS:
                for k in st_names:
                    rl, re = val_r_p2[k]
                    lg_f = s6.fuse_2branch_relgate(Lg_dict[k], val_local_logits[loc_key][k][sd], re, rl, T_g, T_l, a0, br, bu, uc)
                    acc_k = float((lg_f.argmax(1) == val_panels[k]["lbls"]).mean())
                    if k == "panel_a":
                        sa.append(acc_k)
                    else:
                        sb.append(acc_k)
            return float(np.mean(sb)), float(np.mean(sa))

        def _pick(cands, fb):
            valid = [c for c in cands if c[-1] >= guard_floor]
            return (max(valid, key=lambda c: c[-2]), True) if valid else (fb, False)

        A_GRID = (0.4, 0.6, 0.8, 1.0, 1.2)
        b_raw, _ = _pick([(a, *_sc(a, 0.0, 0.0, False)) for a in A_GRID], (0.8, *_sc(0.8, 0.0, 0.0, False)))
        b_cal, _ = _pick([(a, *_sc(a, 0.0, 0.0, True)) for a in A_GRID], (0.8, *_sc(0.8, 0.0, 0.0, True)))
        # Joint search INCLUDES CalStatic (br=0, bu=0) on the EXACT SAME A_GRID!
        b_jnt, ok_j = _pick(
            [(a, br, bu, *_sc(a, br, bu, True)) for a in A_GRID for br in (0.0, 0.5, 1.0, 1.5, 2.5) for bu in (0.0, 0.5, 1.0, 1.5, 2.2)],
            (b_cal[0], 0.0, 0.0, b_cal[1], b_cal[2]),
        )
        a_star, br_star, bu_star = b_jnt[0], b_jnt[1], b_jnt[2]
        # Exact unconfounded controls AT IDENTICAL (a_star, br_star, bu_star):
        cal_same_a = _sc(a_star, 0.0, 0.0, True)
        risk_same_a = _sc(a_star, br_star, 0.0, True)
        cert_same_abu = _sc(a_star, 0.0, bu_star, True)
        return {
            "T_g": T_g, "T_l": T_l, "guard_ok": ok_j,
            "RawStatic": {"a0": b_raw[0], "val_b": round(b_raw[1], 5)},
            "CalStatic_BestA": {"a0": b_cal[0], "val_b": round(b_cal[1], 5)},
            "RelGate_Locked": {"a0": a_star, "br": br_star, "bu": bu_star, "val_b": round(b_jnt[3], 5), "val_a": round(b_jnt[4], 5)},
            "SameA_Decomp_ValB": {
                "CalStatic_SameA": round(cal_same_a[0], 5),
                "RelRiskOnly_SameABr": round(risk_same_a[0], 5),
                "RelCertOnly_SameABu": round(cert_same_abu[0], 5),
                "RelGate_Full": round(b_jnt[3], 5),
            },
        }

    gate_s5_nod = lock_gate_for("S5_L3_56", use_debias=False)
    gate_champ = lock_gate_for(chosen_local_name, use_debias=True)
    print(f"  [Gate S5_L3 NoDebias]: {gate_s5_nod['RelGate_Locked']} | decomp={gate_s5_nod['SameA_Decomp_ValB']}", flush=True)
    print(f"  [Gate Champ Upgraded]: {gate_champ['RelGate_Locked']} | decomp={gate_champ['SameA_Decomp_ValB']}", flush=True)

    # =========================================================================
    # HELD-OUT PURE-SOURCE `master_test` EVALUATION OF ALL PRE-FROZEN CONTRASTS!
    # =========================================================================
    print("\n" + "=" * 82)
    print("S7-4: HELD-OUT PURE-SOURCE `master_test` EVALUATION (ALL 6 PANELS, target_reads==0)")
    print("=" * 82, flush=True)

    chosen_mdict = {"S5_L3_56": s5_l3, "V1_Pass2_56": v1_models, "V2_Pass2_Dual56_84": v2_models}[chosen_local_name]
    chosen_is_dual = chosen_local_name == "V2_Pass2_Dual56_84"
    test_summary = {}

    for pname, P in test_panels.items():
        y, acqs = P["lbls"], P["acqs"]

        # 1. Single-factor Local M1_v2 under CE (`L1_CE_WithM1` vs `L1_CE_NoM1` + consistent 2-ch Rot90, Pass-1 crop)
        c_l1_m1, c_l1_no, c_l1_rot = [], [], []
        for sd in SEEDS:
            m_w = s5_l1[sd].to(device)
            m_n = l1_nom1[sd].to(device)
            lw = eval_local_any(m_w, P["imgs"], P["px_p1"], P["py_p1"], P["m1_2ch"], bp56, bp84, device, False, False)
            lr = eval_local_any(m_w, P["imgs"], P["px_p1"], P["py_p1"], P["m1_rot2ch"], bp56, bp84, device, False, False)
            ln = eval_local_any(m_n, P["imgs"], P["px_p1"], P["py_p1"], P["m1_2ch"], bp56, bp84, device, False, True)
            m_w.cpu()
            m_n.cpu()
            c_l1_m1.append((lw.argmax(1) == y).astype(np.float64))
            c_l1_no.append((ln.argmax(1) == y).astype(np.float64))
            c_l1_rot.append((lr.argmax(1) == y).astype(np.float64))
        c_l1_m1, c_l1_no, c_l1_rot = np.mean(c_l1_m1, 0), np.mean(c_l1_no, 0), np.mean(c_l1_rot, 0)

        # 2. Primary Crop Interface Contrast (`Pass2M1Peak` vs `Pass1Peak` vs `Rot90Peak` at ONE IDENTICAL FROZEN GATE!)
        rg0 = gate_s5_nod["RelGate_Locked"]
        Tg0, Tl0 = gate_s5_nod["T_g"], gate_s5_nod["T_l"]
        rl_p1, re_p1 = rloc_rext_half_open(P["m1_2ch"], peaks_to_boxes_sz(P["px_p1"], P["py_p1"], CROP56))
        rl_p2, re_p2 = rloc_rext_half_open(P["m1_2ch"], peaks_to_boxes_sz(P["px_p2"], P["py_p2"], CROP56))
        rl_rt, re_rt = rloc_rext_half_open(P["m1_rot2ch"], peaks_to_boxes_sz(P["px_rt"], P["py_rt"], CROP56))

        s_p1, s_p2, s_rt, f_p1, f_p2, f_rt = [], [], [], [], [], []
        s_v1, s_v2 = [], []
        L_ch_seeds = []
        for sd in SEEDS:
            ml3 = s5_l3[sd].to(device)
            lp1 = eval_local_any(ml3, P["imgs"], P["px_p1"], P["py_p1"], P["m1_2ch"], bp56, bp84, device, False, False)
            lp2 = eval_local_any(ml3, P["imgs"], P["px_p2"], P["py_p2"], P["m1_2ch"], bp56, bp84, device, False, False)
            lrt = eval_local_any(ml3, P["imgs"], P["px_rt"], P["py_rt"], P["m1_rot2ch"], bp56, bp84, device, False, False)
            ml3.cpu()
            s_p1.append((lp1.argmax(1) == y).astype(np.float64))
            s_p2.append((lp2.argmax(1) == y).astype(np.float64))
            s_rt.append((lrt.argmax(1) == y).astype(np.float64))
            f_p1.append((s6.fuse_2branch_relgate(P["Lg_m1"], lp1, re_p1, rl_p1, Tg0, Tl0, rg0["a0"], rg0["br"], rg0["bu"], True).argmax(1) == y).astype(np.float64))
            f_p2.append((s6.fuse_2branch_relgate(P["Lg_m1"], lp2, re_p2, rl_p2, Tg0, Tl0, rg0["a0"], rg0["br"], rg0["bu"], True).argmax(1) == y).astype(np.float64))
            f_rt.append((s6.fuse_2branch_relgate(P["Lg_m1"], lrt, re_rt, rl_rt, Tg0, Tl0, rg0["a0"], rg0["br"], rg0["bu"], True).argmax(1) == y).astype(np.float64))

            mv1 = v1_models[sd].to(device)
            mv2 = v2_models[sd].to(device)
            lv1 = eval_local_any(mv1, P["imgs"], P["px_p2"], P["py_p2"], P["m1_2ch"], bp56, bp84, device, False, False)
            lv2 = eval_local_any(mv2, P["imgs"], P["px_p2"], P["py_p2"], P["m1_2ch"], bp56, bp84, device, True, False)
            mv1.cpu()
            mv2.cpu()
            s_v1.append((lv1.argmax(1) == y).astype(np.float64))
            s_v2.append((lv2.argmax(1) == y).astype(np.float64))
            L_ch_seeds.append({"S5_L3_56": lp2, "V1_Pass2_56": lv1, "V2_Pass2_Dual56_84": lv2}[chosen_local_name])

        s_p1, s_p2, s_rt = np.mean(s_p1, 0), np.mean(s_p2, 0), np.mean(s_rt, 0)
        f_p1, f_p2, f_rt = np.mean(f_p1, 0), np.mean(f_p2, 0), np.mean(f_rt, 0)
        s_v1, s_v2 = np.mean(s_v1, 0), np.mean(s_v2, 0)

        # 3. Full Upgraded Stage 7 Champion (Chosen Local + SinkDebias + SameA/SameABu RelGate + 3-Seed Ensemble)
        Lg_deb = P["Lg_m1"] - best_lam * P["r_chip"][:, None] * b_clut[None, :]
        rgc = gate_champ["RelGate_Locked"]
        Tgc, Tlc = gate_champ["T_g"], gate_champ["T_l"]
        f_ch_1s = np.mean(
            [(s6.fuse_2branch_relgate(Lg_deb, ls, re_p2, rl_p2, Tgc, Tlc, rgc["a0"], rgc["br"], rgc["bu"], True).argmax(1) == y).astype(np.float64) for ls in L_ch_seeds],
            axis=0,
        )
        Lens = np.mean(L_ch_seeds, axis=0)
        f_ch_ens = (s6.fuse_2branch_relgate(Lg_deb, Lens, re_p2, rl_p2, Tgc, Tlc, rgc["a0"], rgc["br"], rgc["bu"], True).argmax(1) == y).astype(np.float64)

        gt_b = P["gt_boxes"]
        inb_p1 = float(((P["px_p1"] >= gt_b[:, 0]) & (P["px_p1"] < gt_b[:, 2]) & (P["py_p1"] >= gt_b[:, 1]) & (P["py_p1"] < gt_b[:, 3])).mean() * 100.0)
        inb_p2 = float(((P["px_p2"] >= gt_b[:, 0]) & (P["px_p2"] < gt_b[:, 2]) & (P["py_p2"] >= gt_b[:, 1]) & (P["py_p2"] < gt_b[:, 3])).mean() * 100.0)

        test_summary[pname] = {
            "L1_CE_ablation": {
                "WithM1_pct": round(float(c_l1_m1.mean() * 100), 2),
                "NoM1_pct": round(float(c_l1_no.mean() * 100), 2),
                "Rot90_2ch_pct": round(float(c_l1_rot.mean() * 100), 2),
                "WithM1_minus_NoM1": acq_bootstrap_diff(c_l1_m1, c_l1_no, acqs, BASE_SEED + 101),
                "WithM1_minus_Rot90_2ch": acq_bootstrap_diff(c_l1_m1, c_l1_rot, acqs, BASE_SEED + 102),
            },
            "crop_interface_same_gate": {
                "peak_in_gtbox_p1_vs_p2_pct": [round(inb_p1, 2), round(inb_p2, 2)],
                "solo_p1_p2_rot_pct": [round(float(s_p1.mean() * 100), 2), round(float(s_p2.mean() * 100), 2), round(float(s_rt.mean() * 100), 2)],
                "fused_p1_p2_rot_pct": [round(float(f_p1.mean() * 100), 2), round(float(f_p2.mean() * 100), 2), round(float(f_rt.mean() * 100), 2)],
                "Solo_Pass2_minus_Pass1": acq_bootstrap_diff(s_p2, s_p1, acqs, BASE_SEED + 103),
                "Fused_Pass2_minus_Pass1_SameGate": acq_bootstrap_diff(f_p2, f_p1, acqs, BASE_SEED + 104),
                "Fused_Pass2_minus_Rot90_SameGate": acq_bootstrap_diff(f_p2, f_rt, acqs, BASE_SEED + 105),
            },
            "local_candidates_solo_pass2_pct": {
                "S5_L3_56": round(float(s_p2.mean() * 100), 2),
                "V1_Pass2_56": round(float(s_v1.mean() * 100), 2),
                "V2_Pass2_Dual56_84": round(float(s_v2.mean() * 100), 2),
                "V2_minus_S5_L3": acq_bootstrap_diff(s_v2, s_p2, acqs, BASE_SEED + 106),
                "V1_minus_S5_L3": acq_bootstrap_diff(s_v1, s_p2, acqs, BASE_SEED + 107),
            },
            "global_sink_debias": {
                "G_base_pct": round(float((P["Lg_m1"].argmax(1) == y).mean() * 100), 2),
                "G_debias_pct": round(float((Lg_deb.argmax(1) == y).mean() * 100), 2),
                "Debias_minus_Base": acq_bootstrap_diff((Lg_deb.argmax(1) == y).astype(np.float64), (P["Lg_m1"].argmax(1) == y).astype(np.float64), acqs, BASE_SEED + 108),
            },
            "stage7_champion_progression": {
                "Base_Pass1_S5L3_1Seed_pct": round(float(f_p1.mean() * 100), 2),
                "Champ_1Seed_pct": round(float(f_ch_1s.mean() * 100), 2),
                "Champ_3SeedEns_pct": round(float(f_ch_ens.mean() * 100), 2),
                "Champ1Seed_minus_Base": acq_bootstrap_diff(f_ch_1s, f_p1, acqs, BASE_SEED + 109),
                "ChampEns_minus_Base": acq_bootstrap_diff(f_ch_ens, f_p1, acqs, BASE_SEED + 110),
            },
        }
        ts = test_summary[pname]
        print(
            f"  [{pname:12s}] L1(M1-NoM1)={ts['L1_CE_ablation']['WithM1_minus_NoM1']['diff_pp']:+.2f}pp | "
            f"CropFused(P2-P1)={ts['crop_interface_same_gate']['Fused_Pass2_minus_Pass1_SameGate']['diff_pp']:+.2f}pp | "
            f"LocSolo(S5/V1/V2)={ts['local_candidates_solo_pass2_pct']['S5_L3_56']:.2f}/{ts['local_candidates_solo_pass2_pct']['V1_Pass2_56']:.2f}/{ts['local_candidates_solo_pass2_pct']['V2_Pass2_Dual56_84']:.2f} | "
            f"Sys: {ts['stage7_champion_progression']['Base_Pass1_S5L3_1Seed_pct']:.2f} -> {ts['stage7_champion_progression']['Champ_1Seed_pct']:.2f} (1s) / {ts['stage7_champion_progression']['Champ_3SeedEns_pct']:.2f} (3s)",
            flush=True,
        )

    assert d.base.AUDIT.target_reads == 0, "FATAL: target_reads != 0 before freeze!"

    freeze_manifest = {
        "stage": "Stage 7 Pre-Target Cryptographic Freeze Manifest (STRICTLY SOURCE-ONLY)",
        "script_sha256": script_sha,
        "r4_checkpoint_sha256": r4_sha,
        "b_clut_sha256": d.sha(OUT_DIR / "b_clut_pure_source_40d.npy"),
        "source_access_audit": d.base.AUDIT.summary(),
        "locked_choices": {
            "chosen_local_specialist": chosen_local_name,
            "local_val_comparison": cand_val_scores,
            "lambda_sink_debias": best_lam,
            "gate_s5_l3_nodebias": gate_s5_nod,
            "gate_champion": gate_champ,
        },
        "checkpoint_hashes": {
            "L1_CE_NoM1": {str(sd): d.sha(OUT_DIR / f"seed{sd}_L1_CE_NoM1.pt") for sd in SEEDS},
            "S5_L1_CE_WithM1": {str(sd): d.sha(S5_DIR / f"seed{sd}_L1_CE.pt") for sd in SEEDS},
            "S5_L3_56": {str(sd): d.sha(S5_DIR / f"seed{sd}_L3_PairInv_CDAN.pt") for sd in SEEDS},
            "V1_Pass2Crop_56": {str(sd): d.sha(OUT_DIR / f"seed{sd}_V1_Pass2Crop_56.pt") for sd in SEEDS},
            "V2_Pass2Crop_Dual56_84": {str(sd): d.sha(OUT_DIR / f"seed{sd}_V2_Pass2Crop_Dual56_84.pt") for sd in SEEDS},
        },
        "prespecified_target_contrasts": [
            "C1_Primary_Interface: S5_L3 Pass2M1Peak vs S5_L3 Pass1Peak at identical frozen gate_s5_l3_nodebias",
            "C2_TableIII_SingleFactor_LocalM1: S5_L1_CE_WithM1 vs L1_CE_NoM1 (bit-identical init & 54/54 epoch streams)",
            "C3_Tail_RiskTerm_SameABu: RelGate(a*,br*,bu*) vs RelCertOnly(a*,0,bu*) & CalStatic(a*,0,0)",
            "C4_Counterfactual_SinkDebias: WithSinkDebias(lam*) vs NoSinkDebias(0)",
            "C5_LocalSpecialist_Upgrade: ChosenLocal(Pass2) vs S5_L3(Pass2) & 3-Seed Local Ensemble",
        ],
    }
    man_p = OUT_DIR / "stage7_pre_target_freeze_manifest.json"
    man_p.write_text(json.dumps(freeze_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    full_rep = {
        "freeze_manifest": freeze_manifest,
        "freeze_manifest_sha256": d.sha(man_p),
        "s7_1_l1_nom1_training": s7_1_meta,
        "s7_2_pass2_dualscale_training": s7_2_meta,
        "s7_4_master_test_evaluation": test_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    rep_p = OUT_DIR / "stage7a_source_attribution_report.json"
    rep_p.write_text(json.dumps(full_rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[FROZEN AT total_target_reads=0] Manifest -> {man_p} (SHA={d.sha(man_p)[:16]}..., {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
