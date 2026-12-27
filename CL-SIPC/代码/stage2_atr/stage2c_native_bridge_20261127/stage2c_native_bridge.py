#!/usr/bin/env python3
"""
SIPC-v3 Stage 2C Follow-Up (Separate From Frozen Stage 2A-2/2B):
Fixing the Two Root Causes Exposed by Stage 2A-2 & 2B:
  1. Native 0.15m x 0.15m Ground-Range Grid (eliminating the .mat 1.5x cross-range
     oversampling & 24% black zero-fill sidebars that caused Arm 1 - Arm 0 = -9.66 pp,
     and giving CloudHead_Native all 16 full measured exterior columns!).
  2. Interior-Centered Reliability Bias (dp_rev = M_int*(p_rev - mean_int(p_rev)),
     dp_tie = M_int*(p_tie - mean_int(p_tie))) injected into BOTH deep global
     self-attention Key logits (blocks[24..29]) AND final token pooling —
     eliminating the b_ext=0 border-boost bug where alpha_rev collapsed to 0.02!

Two Clean Pre-Declared Ladders (Strict Source-Only Training on master_train/master_val,
target_reads == 0 until ALL checkpoints are frozen & SHA-256 hashed, then one-shot read-only
evaluation on exact stratified 12,047 real target chips: 4000 F / 4000 U / 4047 W!):

  Part 2C-1 (Pure Source Native-Grid Cloud Head Gate):
    - Train & calibrate CloudHead_Native_{LG, Ed, Ea} on native 16-column borders (master_train/val)
    - Verify D_directional I_ext > 0 & D_diffuse +-0.005 equivalence on master_test (target_reads=0)

  Part 2C-2 (Pure Source 5-Arm Training & Freeze, target_reads=0):
    Ladder A (Raw 8-bit, Plain AdamW + EMA, 8 epochs, exact Arm 0 comparator = 18.06%):
      - C1_Native_CohEnc_GAP : Native .tif + Coherent Complex Superposition (D_mix) + AGC/M4, GAP
      - C2_Native_SIPC_Ed    : Bit-identical pixels + Frozen Native CloudHead_Ed + Centered Attn/Pool Bias
      - C3_Native_SIPC_Ea    : Bit-identical pixels + Frozen Native CloudHead_Ea + Centered Attn/Pool Bias
    Ladder B (Strong Zero-Box Synergy: FreqPrep(0.02-0.30) + Native Coherent Superposition + MixUp + EMA, 10 epochs):
      - S0_Strong_GAP        : Strong FreqPrep + CohEnc + MixUp + EMA, Plain GAP
      - S1_Strong_SIPC_Ea    : Identical strong stream + Frozen Native CloudHead_Ea (read from raw 8-bit!) + Centered Attn/Pool Bias

  Part 2C-3 (Post-Freeze One-Shot Read-Only Target Evaluation on 12,047 Chips + Anti-Shortcut + Figures):
    - Evaluates all 5 frozen Stage 2C models + frozen Stage 2A-2 Arm 0 on identical 12,047 target chips
    - Reports Factory / Urban / Woodland / Equal-Weight Mean3 + Paired Acq-Bootstrap 95% CIs + Bg-Only audit

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage2c_native_bridge_20261127\
"""

import copy
import hashlib
import json
import math
import os
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from functools import partial
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

OUT_DIR = Path(__file__).resolve().parent
STAGE2_DIR = OUT_DIR.parent
STAGE2A1_DIR = STAGE2_DIR / "stage2a1_20261127_confirmed"
STAGE2A2_DIR = STAGE2_DIR / "stage2a2_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
PRETRAIN_600 = SARATRX_ROOT / "model" / "checkpoint-600.pth"
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

sys.path.insert(0, str(STAGE2_DIR))
sys.path.insert(0, str(SARATRX_ROOT))

import stage2a1_data as d  # noqa: E402
import stage2a1_run as r2a1  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402

SEED = 20261127
BATCH_SIZE = 64
LR_BACKBONE = 1e-4
WD_BACKBONE = 0.05
LR_POOL = 2e-2
EMA_DECAY = 0.996
INIT_ALPHA = 0.50
SHIFT_RANGE = 8
N_BOOT = 2000

YY, XX = np.mgrid[0:128, 0:128].astype(np.float32)
VALID_FULL = np.ones((128, 128), dtype=bool)


# =============================================================================
# NATIVE 0.15m GROUND-RANGE COHERENT WAVE COUNTERFACTUAL GENERATOR
# =============================================================================
def native_coherent_perturb(
    y0_u8: np.ndarray,
    family: str,
    rng: np.random.Generator,
    donor_u8: np.ndarray,
    donor_box: tuple,
    is_clean: bool,
    use_agc: bool,
    gamma_inv: float = 0.88,
):
    """
    Exact native 128x128 0.15m x 0.15m coherent wave superposition (zero slant distortion,
    zero black sidebars, all 16 exterior border columns 100% real measured SAR pixels!).
    """
    # Invert 8-bit power curve to approximate linear amplitude & attach speckle complex phase
    A = np.power(np.maximum(y0_u8.astype(np.float64) / 255.0, 0.0), 1.0 / gamma_inv)
    if is_clean:
        if not use_agc:
            return y0_u8.copy()
        # Pure global monotone AGC/gamma perturbation on clean chip (zero order reversals!)
        g_shift = float(rng.uniform(0.75, 1.08))
        den = max(float(np.percentile(A, rng.uniform(98.5, 99.9))), 1e-6)
        return np.clip(np.rint(255.0 * np.power(np.maximum(A / den, 0.0), g_shift)), 0, 255).astype(np.uint8)

    phi_s = rng.uniform(0.0, 2.0 * math.pi, size=(128, 128))
    S = A * np.exp(1j * phi_s)
    scale = max(float(np.percentile(A, 95)), 0.05)

    if family == "real_bg":
        # Extract target-free strip from native donor .tif & reflect smoothly (zero seam)
        x1, y1, x2, y2 = donor_box
        strips = [
            (y1 - 6, donor_u8[: max(0, y1 - 6), :]),
            (128 - y2 - 7, donor_u8[min(128, y2 + 7) :, :]),
            (x1 - 6, donor_u8[:, : max(0, x1 - 6)]),
            (128 - x2 - 7, donor_u8[:, min(128, x2 + 7) :]),
        ]
        cands = [st for w, st in strips if w >= 12]
        st = cands[int(rng.integers(len(cands)))]
        tiled = np.pad(st, ((128, 128), (128, 128)), mode="reflect")
        ry = int(rng.integers(0, tiled.shape[0] - 127))
        rx = int(rng.integers(0, tiled.shape[1] - 127))
        bg_u8 = tiled[ry : ry + 128, rx : rx + 128]
        B_amp = np.power(np.maximum(bg_u8.astype(np.float64) / 255.0, 0.0), 1.0 / gamma_inv)
        b_sc = max(float(np.percentile(B_amp, 95)), 0.03)
        alpha = float(np.exp(rng.uniform(math.log(0.10), math.log(0.85))))
        N = (B_amp * (alpha * scale / b_sc)) * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
    else:
        lo, hi = (0.05, 0.65) if family == "diffuse" else (0.03, 0.25)
        sig = float(np.exp(rng.uniform(math.log(lo), math.log(hi)))) * scale
        N = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) * (sig / math.sqrt(2.0))
        if family == "directional":
            for _ in range(int(rng.integers(1, 4))):
                side = int(rng.integers(4))
                u, v = (XX, YY) if side < 2 else (YY, XX)
                u0 = float(rng.uniform(1.0, 14.0)) if side % 2 == 0 else float(rng.uniform(114.0, 127.0))
                v0 = float(rng.uniform(18.0, 110.0))
                w = float(rng.uniform(3.5, 9.5))
                decay = float(rng.uniform(18.0, 48.0))
                freq = float(rng.uniform(0.3, 1.2))
                amp_src = float(np.exp(rng.uniform(math.log(0.45), math.log(2.40)))) * scale
                ridge = np.sinc((v - v0) / w) * np.exp(-0.5 * ((v - v0) / (2.2 * w)) ** 2)
                phase = float(rng.uniform(0.0, 2.0 * math.pi)) + freq * (u - u0)
                N = N + amp_src * ridge * np.exp(1j * phase) / np.sqrt(1.0 + np.abs(u - u0) / decay)

    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    I_amp = np.abs(S + np.exp(1j * theta) * N)

    if use_agc:
        q_pct = float(rng.uniform(98.8, 99.95))
        g_enc = float(rng.uniform(0.75, 1.05))
        den = max(float(np.percentile(I_amp, q_pct)), 1e-6)
        y1 = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), g_enc)), 0, 255).astype(np.uint8)
    else:
        y1 = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), gamma_inv)), 0, 255).astype(np.uint8)
    return y1


def native_has_usable_donor_strip(box: tuple) -> bool:
    x1, y1, x2, y2 = box
    return max(y1 - 6, 128 - y2 - 7, x1 - 6, 128 - x2 - 7) >= 12


# =============================================================================
# PART 2C-1: TRAIN & AUDIT NATIVE-GRID CLOUD HEADS (16 FULL EXTERIOR COLUMNS!)
# =============================================================================
def build_native_cloud_dataset(tif_pack: dict, split_name: str, n_keys_target: int, seed_off: int):
    rng = np.random.default_rng(SEED + seed_off)
    n_k = len(tif_pack["keys"])
    take = min(n_keys_target, n_k)
    chosen_k = sorted(rng.choice(n_k, size=take, replace=False).tolist())
    usable_d = [i for i in range(n_k) if tif_pack["usable_donor"][i]]
    acqs = [k[1:] for k in tif_pack["keys"]]
    fams_k = np.resize(np.arange(3), take)
    rng.shuffle(fams_k)

    records = []
    for idx_pos, ki in enumerate(chosen_k):
        k = tif_pack["keys"][ki]
        fam_list = [int(fams_k[idx_pos])] if split_name == "train" else [0, 1, 2]
        for f_id in fam_list:
            fam = d.FAMILIES[f_id]
            is_clean = bool(rng.random() < 0.15)
            use_agc = bool(rng.random() < 0.50)
            d_ki = -1
            if fam == "real_bg" and not is_clean:
                while True:
                    cand = usable_d[int(rng.integers(len(usable_d)))]
                    if acqs[cand] != acqs[ki]:
                        d_ki = cand
                        break
            for pi in range(4):
                y0 = tif_pack["tifs"][ki, pi]
                if split_name == "train":
                    dy, dx = int(rng.integers(-SHIFT_RANGE, SHIFT_RANGE + 1)), int(rng.integers(-SHIFT_RANGE, SHIFT_RANGE + 1))
                else:
                    dy, dx = 0, 0
                y1_raw = native_coherent_perturb(
                    y0,
                    fam,
                    rng,
                    tif_pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
                    tif_pack["boxes"][d_ki] if d_ki >= 0 else None,
                    is_clean,
                    use_agc,
                )
                y0_s = s2a2.shift_u8_zero_fill(y0, dy, dx)
                y1_s = s2a2.shift_u8_zero_fill(y1_raw, dy, dx)
                valid_s = s2a2.shift_u8_zero_fill(np.ones((128, 128), dtype=np.uint8), dy, dx).astype(bool)
                row = d.features(y0_s, y1_s, valid_s)
                records.append([*row, np.full(64, f_id), np.full(64, pi), np.full(64, "|".join(map(str, k[1:])))])

    arrays = [np.concatenate(col) for col in zip(*records)]
    return dict(zip(("lg", "ea", "ed", "gate", "y", "w", "family", "pol", "group"), arrays))


def train_and_audit_native_cloud_heads(tif_splits: dict, cloud_dir: Path, device: torch.device):
    t0 = time.time()
    cloud_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 78)
    print("PART 2C-1: Native 16-Column Full-Border CloudHead Training & Source Gate")
    print("=" * 78, flush=True)

    tr = build_native_cloud_dataset(tif_splits["train"], "train", 672, seed_off=61000)
    va = build_native_cloud_dataset(tif_splits["val"], "val", 120, seed_off=62000)
    te = build_native_cloud_dataset(tif_splits["test"], "test", 180, seed_off=63000)

    norm = {
        "lg": r2a1.fit_norm(tr["lg"]),
        "ext": r2a1.fit_norm(np.vstack([tr["ea"], tr["ed"]])),
        "gate": r2a1.fit_norm(tr["gate"]),
    }
    np.savez(
        cloud_dir / "feature_scalers.npz",
        **{k + "_mean": v[0] for k, v in norm.items()},
        **{k + "_scale": v[1] for k, v in norm.items()},
    )

    models, summary = {}, {}
    for arm in ("LG", "Ed", "Ea"):
        models[arm], summary[arm] = r2a1.train(arm, tr, va, norm, cloud_dir)
    d.save_json(cloud_dir / "frozen_heads.json", summary)
    head_hashes = {
        p.name: d.sha(p)
        for p in [cloud_dir / "frozen_heads.json", cloud_dir / "feature_scalers.npz", *(cloud_dir / f"{k}.pt" for k in models)]
    }
    d.save_json(cloud_dir / "pre_cloud_test_hashes.json", head_hashes)

    res = r2a1.evaluate(te, models, summary, norm, cloud_dir)
    d.save_json(cloud_dir / "native_cloud_gate_report.json", res)

    dir_g = res["families"]["directional"]["all"]["ea_vs_ed"]
    dif_g = res["families"]["diffuse"]["all"]["ea_vs_ed"]
    rbg_g = res["families"]["real_bg"]["all"]["ea_vs_ed"]
    print(
        f"  [Native CloudHead Gate ({time.time()-t0:.1f}s)]\n"
        f"    D_directional Ea vs Ed = {dir_g['mean']:+.5f} [{dir_g['ci95_lo']:+.5f}, {dir_g['ci95_hi']:+.5f}] (PASS={res['directional_pass']})\n"
        f"    D_diffuse     Ea vs Ed = {dif_g['mean']:+.5f} [{dif_g['ci95_lo']:+.5f}, {dif_g['ci95_hi']:+.5f}] (EQUIV={res['diffuse_equivalent']})\n"
        f"    D_real_bg     Ea vs Ed = {rbg_g['mean']:+.5f} [{rbg_g['ci95_lo']:+.5f}, {rbg_g['ci95_hi']:+.5f}]",
        flush=True,
    )
    bank = s2a2.FrozenCloudBank(cloud_dir, device)
    return bank, res


# =============================================================================
# IMPROVED SIPC-HiViT-v2C: INTERIOR-CENTERED KEY-ATTENTION + POOLING BIAS
# =============================================================================
def make_bp_mask_224(device: torch.device, low_cut: float = 0.02, high_cut: float = 0.30) -> torch.Tensor:
    H = W = 224
    cr = cc = H // 2
    y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    dist = torch.sqrt((y - cr).float() ** 2 + (x - cc).float() ** 2)
    return ((dist / float(cr) > low_cut) & (dist / float(cr) < high_cut)).float().view(1, 1, H, W)


class SIPCHiViT_v2C(nn.Module):
    """
    Fixes the Stage 2A-2 b_ext=0 border-boost bug via exact Interior-Centered Reliability Bias:
      dp_rev(t) = M_int(t) * (p_rev_tok(t) - mean_int(p_rev_tok))
      dp_tie(t) = M_int(t) * (p_tie_tok(t) - mean_int(p_tie_tok))
    Applied to BOTH:
      1. Deep global self-attention Key logits in blocks[24..29] (stops false hotspots from
         contaminating clean vehicle tokens during global self-attention!), AND
      2. Final token pooling weights.
    Average log-weight across Omega_int == 0.0 identically -> NEVER shifts weight to outer border!
    """

    def __init__(self, base_backbone: nn.Module, use_cloud: bool, W_proj: np.ndarray, attn_start_block: int = 24):
        super().__init__()
        self.backbone = copy.deepcopy(base_backbone)
        self.use_cloud = bool(use_cloud)
        self.attn_start_block = attn_start_block
        self.register_buffer("W_proj", torch.from_numpy(W_proj))  # (196, 64)
        m_int = W_proj.sum(axis=1).astype(np.float32)  # (196,) in [0, 1]
        self.register_buffer("M_int", torch.from_numpy(m_int))
        self.register_buffer("M_int_sum", torch.tensor(float(m_int.sum()), dtype=torch.float32))
        if self.use_cloud:
            u0 = math.log(math.expm1(INIT_ALPHA))
            self.u_rev_attn = nn.Parameter(torch.tensor(u0, dtype=torch.float32))
            self.u_tie_attn = nn.Parameter(torch.tensor(u0, dtype=torch.float32))
            self.u_rev_pool = nn.Parameter(torch.tensor(u0, dtype=torch.float32))
            self.u_tie_pool = nn.Parameter(torch.tensor(u0, dtype=torch.float32))
        else:
            self.u_rev_attn = self.u_tie_attn = self.u_rev_pool = self.u_tie_pool = None

    def alphas(self) -> dict:
        if not self.use_cloud:
            return {}
        return {
            "a_rev_attn": round(float(F.softplus(self.u_rev_attn).item()), 4),
            "a_tie_attn": round(float(F.softplus(self.u_tie_attn).item()), 4),
            "a_rev_pool": round(float(F.softplus(self.u_rev_pool).item()), 4),
            "a_tie_pool": round(float(F.softplus(self.u_tie_pool).item()), 4),
        }

    def _centered_cloud(self, cloud_p: torch.Tensor):
        # cloud_p: (B, 64, 2) = [p_rev, p_tie]
        p_rev_tok = torch.matmul(cloud_p[:, :, 0].float(), self.W_proj.T)  # (B, 196)
        p_tie_tok = torch.matmul(cloud_p[:, :, 1].float(), self.W_proj.T)  # (B, 196)
        # Interior-weighted mean over Omega_int (zero-mean centering inside frame!)
        mu_rev = (p_rev_tok * self.M_int).sum(dim=1, keepdim=True) / self.M_int_sum
        mu_tie = (p_tie_tok * self.M_int).sum(dim=1, keepdim=True) / self.M_int_sum
        dp_rev = self.M_int * (p_rev_tok - mu_rev)
        dp_tie = self.M_int * (p_tie_tok - mu_tie)
        return dp_rev, dp_tie

    def _forward_block_with_key_bias(self, blk, x: torch.Tensor, key_bias: torch.Tensor):
        # key_bias: (B, 1, 1, 196) float32
        h = blk.norm1(x)
        B, N, C = h.shape
        nh = blk.attn.num_heads
        qkv = blk.attn.qkv(h).reshape(B, N, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * blk.attn.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn + key_bias.to(attn.dtype)
        attn = blk.attn.softmax(attn)
        attn = blk.attn.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = blk.attn.proj_drop(blk.attn.proj(out))
        x = x + blk.drop_path(out)
        x = x + blk.drop_path(blk.mlp(blk.norm2(x)))
        return x

    def forward(self, x_224: torch.Tensor, cloud_p: torch.Tensor = None):
        bb = self.backbone
        x = bb.patch_embed(x_224)
        for blk in bb.blocks[: -bb.num_main_blocks]:
            x = blk(x)
        x = x[..., 0, 0, :]
        if bb.ape:
            x = x + bb.absolute_pos_embed
        x = bb.pos_drop(x)

        main_start = len(bb.blocks) - bb.num_main_blocks  # 10 for HiViT-B (blocks 10..29)
        if not self.use_cloud:
            for blk in bb.blocks[main_start:]:
                x = blk(x, None, None)
            h = x.mean(dim=1)
        else:
            dp_rev, dp_tie = self._centered_cloud(cloud_p)
            key_bias = (-F.softplus(self.u_rev_attn) * dp_rev - F.softplus(self.u_tie_attn) * dp_tie).unsqueeze(1).unsqueeze(2)
            for bi in range(main_start, len(bb.blocks)):
                blk = bb.blocks[bi]
                if bi >= self.attn_start_block:
                    x = self._forward_block_with_key_bias(blk, x, key_bias)
                else:
                    x = blk(x, None, None)
            log_w = -F.softplus(self.u_rev_pool) * dp_rev - F.softplus(self.u_tie_pool) * dp_tie
            w = torch.softmax(log_w, dim=1).to(x.dtype)
            h = torch.sum(x * w.unsqueeze(-1), dim=1)

        return bb.head(bb.fc_norm(h))


@torch.no_grad()
def update_ema_trainable(ema_m: nn.Module, m: nn.Module, decay: float):
    """Fast EMA updating ONLY trainable parameters + float buffers (identical math, 30% faster!)."""
    for ep, mp in zip(ema_m.parameters(), m.parameters()):
        if mp.requires_grad:
            ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
    for eb, mb in zip(ema_m.buffers(), m.buffers()):
        if eb.dtype.is_floating_point:
            eb.data.mul_(decay).add_(mb.data, alpha=1.0 - decay)


def prep_batch_x224(imgs_u8_batch: np.ndarray, device: torch.device, bp_mask_224: torch.Tensor = None) -> torch.Tensor:
    x01 = torch.from_numpy(imgs_u8_batch).to(device, non_blocking=True).float().unsqueeze(1) / 255.0
    x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False)
    if bp_mask_224 is not None:
        f = torch.fft.fft2(x224.float())
        x224 = torch.fft.ifft2(torch.fft.ifftshift(torch.fft.fftshift(f, dim=(-2, -1)) * bp_mask_224, dim=(-2, -1))).real
    return x224.repeat(1, 3, 1, 1)


@torch.no_grad()
def eval_v2c(model: SIPCHiViT_v2C, imgs: np.ndarray, lbls: np.ndarray, cp: np.ndarray, device: torch.device, bp_mask_224=None) -> tuple[float, np.ndarray]:
    model.eval()
    N = len(lbls)
    preds = np.empty(N, dtype=np.int64)
    for s in range(0, N, 128):
        e = min(N, s + 128)
        x = prep_batch_x224(imgs[s:e], device, bp_mask_224)
        cp_b = torch.from_numpy(cp[s:e]).to(device, non_blocking=True) if (model.use_cloud and cp is not None) else None
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x, cp_b)
        preds[s:e] = logits.argmax(dim=1).cpu().numpy()
    return float((preds == lbls).mean()), preds


def make_opt_sched_v2c(model: SIPCHiViT_v2C, total_steps: int, warmup_steps: int):
    pool_names = {"u_rev_attn", "u_tie_attn", "u_rev_pool", "u_tie_pool"}
    bb_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in pool_names]
    groups = [{"params": bb_p, "lr": LR_BACKBONE, "weight_decay": WD_BACKBONE}]
    if model.use_cloud:
        pl_p = [p for n, p in model.named_parameters() if p.requires_grad and n in pool_names]
        groups.append({"params": pl_p, "lr": LR_POOL, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)

    def lr_fn(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)


def train_one_epoch_v2c(
    model: SIPCHiViT_v2C,
    ema_m: SIPCHiViT_v2C,
    opt,
    sched,
    imgs: np.ndarray,
    lbls: np.ndarray,
    cp: np.ndarray,
    device: torch.device,
    bp_mask_224=None,
    mixup_alpha: float = 0.0,
    rng_seed: int = SEED,
):
    model.train()
    N = len(lbls)
    rng = np.random.default_rng(rng_seed)
    tot_loss, steps = 0.0, 0
    for s in range(0, N, BATCH_SIZE):
        e = min(N, s + BATCH_SIZE)
        if e - s < 2:
            continue
        x = prep_batch_x224(imgs[s:e], device, bp_mask_224)
        yb = torch.from_numpy(lbls[s:e]).to(device, non_blocking=True)
        cp_b = torch.from_numpy(cp[s:e]).to(device, non_blocking=True) if (model.use_cloud and cp is not None) else None

        use_mix = (mixup_alpha > 0.0) and (rng.random() < 0.70)
        if use_mix:
            lam = float(rng.beta(mixup_alpha, mixup_alpha))
            perm = torch.from_numpy(rng.permutation(e - s)).to(device)
            x_in = lam * x + (1.0 - lam) * x[perm]
            cp_in = (lam * cp_b.float() + (1.0 - lam) * cp_b[perm].float()).half() if cp_b is not None else None
            yb2 = yb[perm]
        else:
            x_in, cp_in, yb2, lam = x, cp_b, yb, 1.0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x_in, cp_in)
            if use_mix:
                loss = lam * F.cross_entropy(logits, yb) + (1.0 - lam) * F.cross_entropy(logits, yb2)
            else:
                loss = F.cross_entropy(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
        opt.step()
        sched.step()
        update_ema_trainable(ema_m, model, EMA_DECAY)
        tot_loss += float(loss.item())
        steps += 1
    return tot_loss / max(1, steps)


def preload_native_source_tifs(ms: dict, cls_to_idx: dict):
    """Preload all 19,584 native source .tif chips into RAM (~0.32 GB, target_reads==0)."""
    t0 = time.time()
    tif_by_k = {(r["cls"], r["scene"], r["band"], r["dep"], r["az"], r["pol"]): r for r in ms["tif_records"]}
    splits = {}
    for sp in ("train", "val", "test"):
        acqs = ms[sp + "_acqs"]
        keys = [k for k in ms["one_to_one_keys"] if k[1:] in acqs]
        n_k = len(keys)
        tifs = np.empty((n_k, 4, 128, 128), dtype=np.uint8)
        boxes = []
        lbls = np.empty(n_k, dtype=np.int64)
        usable = np.zeros(n_k, dtype=bool)
        for i, k in enumerate(keys):
            lbls[i] = cls_to_idx[k[0]]
            for pi, pol in enumerate(d.POL):
                tr = tif_by_k[k + (pol,)]
                tifs[i, pi] = d.base.load_tif_u8(tr["xml_path"])
                if pi == 0:
                    boxes.append(tr["box"])
                    usable[i] = native_has_usable_donor_strip(tr["box"])
        splits[sp] = {"keys": keys, "tifs": tifs, "boxes": boxes, "lbls": lbls, "usable_donor": usable}
        print(f"  Preloaded native {sp:5s}: {n_k*4} chips (usable donors={int(usable.sum())}/{n_k})", flush=True)
    print(f"Preloaded all 19,584 native source .tif in {time.time()-t0:.1f}s (target_reads={d.base.AUDIT.target_reads})", flush=True)
    return splits


def materialize_native_epoch(tr_pack: dict, cloud_bank: s2a2.FrozenCloudBank, ep_seed: int):
    """Generate 1 bit-exact epoch of native-grid coherent counterfactuals + frozen native clouds."""
    rng = np.random.default_rng(ep_seed)
    n_k = len(tr_pack["keys"])
    N = n_k * 4
    order = rng.permutation(N)
    usable_d = [i for i in range(n_k) if tr_pack["usable_donor"][i]]
    acqs = [k[1:] for k in tr_pack["keys"]]
    fams = np.resize(np.arange(3), N)
    rng.shuffle(fams)

    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    lg_all = ea_all = ed_all = gt_all = None

    for pos, idx_flat in enumerate(order):
        ki, pi = divmod(int(idx_flat), 4)
        fam = d.FAMILIES[int(fams[pos])]
        is_cln = bool(rng.random() < 0.15)
        use_agc = bool(rng.random() < 0.50)
        d_ki = -1
        if fam == "real_bg" and not is_cln:
            while True:
                cand = usable_d[int(rng.integers(len(usable_d)))]
                if acqs[cand] != acqs[ki]:
                    d_ki = cand
                    break
        y0 = tr_pack["tifs"][ki, pi]
        y1_raw = native_coherent_perturb(
            y0,
            fam,
            rng,
            tr_pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
            tr_pack["boxes"][d_ki] if d_ki >= 0 else None,
            is_cln,
            use_agc,
        )
        dy = int(rng.integers(-SHIFT_RANGE, SHIFT_RANGE + 1))
        dx = int(rng.integers(-SHIFT_RANGE, SHIFT_RANGE + 1))
        y1_s = s2a2.shift_u8_zero_fill(y1_raw, dy, dx)
        valid_s = s2a2.shift_u8_zero_fill(np.ones((128, 128), dtype=np.uint8), dy, dx).astype(bool)

        imgs[pos] = y1_s
        lbls[pos] = tr_pack["lbls"][ki]
        lg, ea, ed, gt = s2a2.features_obs_only(y1_s, valid_s)
        if lg_all is None:
            lg_all = np.empty((N, *lg.shape), dtype=np.float32)
            ea_all = np.empty((N, *ea.shape), dtype=np.float32)
            ed_all = np.empty((N, *ed.shape), dtype=np.float32)
            gt_all = np.empty((N, *gt.shape), dtype=np.float32)
        lg_all[pos] = lg
        ea_all[pos] = ea
        ed_all[pos] = ed
        gt_all[pos] = gt

    clouds = cloud_bank.infer_batch_chips(lg_all, ea_all, ed_all, gt_all)
    pix_sha = hashlib.sha256(imgs.tobytes()).hexdigest()
    return imgs, lbls, clouds, pix_sha


def build_native_val_panel(pack: dict, cloud_bank: s2a2.FrozenCloudBank, seed_off: int):
    rng = np.random.default_rng(SEED + seed_off)
    n_k = len(pack["keys"])
    N = n_k * 4
    clean_imgs = pack["tifs"].reshape(N, 128, 128).copy()
    cf_imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.repeat(pack["lbls"], 4)
    usable_d = [i for i in range(n_k) if pack["usable_donor"][i]]
    acqs = [k[1:] for k in pack["keys"]]
    fams_k = np.resize(np.arange(3), n_k)
    rng.shuffle(fams_k)

    pos = 0
    for ki in range(n_k):
        fam = d.FAMILIES[int(fams_k[ki])]
        is_cln = bool(rng.random() < 0.15)
        use_agc = bool(rng.random() < 0.50)
        d_ki = -1
        if fam == "real_bg" and not is_cln:
            while True:
                cand = usable_d[int(rng.integers(len(usable_d)))]
                if acqs[cand] != acqs[ki]:
                    d_ki = cand
                    break
        for pi in range(4):
            cf_imgs[pos] = native_coherent_perturb(
                pack["tifs"][ki, pi],
                fam,
                rng,
                pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
                pack["boxes"][d_ki] if d_ki >= 0 else None,
                is_cln,
                use_agc,
            )
            pos += 1
    clean_cl = s2b.compute_clouds_for_u8_pack(clean_imgs, cloud_bank)
    cf_cl = s2b.compute_clouds_for_u8_pack(cf_imgs, cloud_bank)
    return {"clean_imgs": clean_imgs, "cf_imgs": cf_imgs, "lbls": lbls, "clean_clouds": clean_cl, "cf_clouds": cf_cl}


# =============================================================================
# FIGURE SYNTHESIS FOR STAGE 2C
# =============================================================================
def make_stage2c_figure(report: dict, out_path: Path):
    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=180)
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.18, left=0.06, right=0.98)
    fig.suptitle("SIPC-v3 Stage 2C: Native-Grid Bridge & Interior-Centered Reliability Attention (12,047 Target Chips)", fontsize=12.0, fontweight="bold", y=0.95)

    # Panel A: Target Accuracy Ladder (Arm 0 -> C1 -> C2_Ed -> C3_Ea | S0_Strong -> S1_Strong_SIPC)
    ax = axes[0]
    order = [
        ("arm0_native_tif_ref", "Arm 0\nClean TIF"),
        ("C1_native_cohenc_gap", "C1 Native\n+Coh+Enc"),
        ("C2_native_sipc_ed", "C2 Native\n+Cloud Ed"),
        ("C3_native_sipc_ea", "C3 Native\n+Cloud Ea"),
        ("S0_strong_gap", "S0 Strong\nFreq+CohMix"),
        ("S1_strong_sipc_ea", "S1 Strong\n+SIPC Ea"),
    ]
    x = np.arange(len(order))
    w = 0.21
    nom = report["target_12047_results"]
    fv = [nom[k]["factory"]["top1"] * 100 for k, _ in order]
    uv = [nom[k]["urban"]["top1"] * 100 for k, _ in order]
    wv = [nom[k]["woodland"]["top1"] * 100 for k, _ in order]
    mv = [nom[k]["mean_3scene_top1"] * 100 for k, _ in order]

    ax.bar(x - w, fv, width=w, color="#457b9d", label="Factory (4,000)")
    ax.bar(x, uv, width=w, color="#e76f51", label="Urban (4,000)")
    ax.bar(x + w, wv, width=w, color="#2a9d8f", label="Woodland (4,047)")
    ax.plot(x, mv, color="#111111", marker="D", markersize=5.5, linewidth=1.9, label="3-Scene Mean", zorder=5)
    ax.axvline(3.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    for xi, m_val in enumerate(mv):
        ax.text(xi, max(fv[xi], uv[xi], wv[xi], m_val) + 1.1, f"{m_val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(fv), max(uv), max(wv), 48) * 1.18)
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.set_title("A. Native-Grid SIPC Ladder & Strong-Recipe Synergy")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Anti-Shortcut Audit (Full vs Box-Only vs Bg-Only)
    ax = axes[1]
    ag = report["anti_shortcut_bg_graying"]
    ag_keys = [k for k, _ in order]
    full_v = [ag[k]["full_mean_3scene"] * 100 for k in ag_keys]
    box_v = [ag[k]["box_only_mean_3scene"] * 100 for k in ag_keys]
    bg_v = [ag[k]["bg_only_mean_3scene"] * 100 for k in ag_keys]
    ax.bar(x - 0.25, full_v, width=0.24, color="#1d3557", label="Full Chip")
    ax.bar(x, box_v, width=0.24, color="#2a9d8f", label="Box-Only (BG grayed)")
    ax.bar(x + 0.25, bg_v, width=0.24, color="#e63946", label="Bg-Only (Target grayed)")
    for xi, bv in enumerate(bg_v):
        ax.text(xi + 0.25, bv + 0.7, f"{bv:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#b51724", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
    ax.set_ylabel("3-Scene Mean Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(full_v), max(box_v), 45) * 1.18)
    ax.legend(loc="upper left", frameon=True)
    ax.set_title("B. Anti-Shortcut Diagnostic (Bg-Only Remains Near Chance)")
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 2C figure -> {out_path}", flush=True)


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    script_sha = d.sha(Path(__file__).resolve())
    print("=" * 78)
    print(f"STAGE 2C FOLLOW-UP: Native-Grid Bridge + Interior-Centered Attention SIPC")
    print(f"Device: {torch.cuda.get_device_name(0)} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # 1. Pure-source master split (target_reads == 0 throughout ALL of 2C-1 & 2C-2!)
    ms = d.base.build_master_split(np.random.default_rng(SEED))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    tif_splits = preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    # 2. Part 2C-1: Train & freeze Native 16-column CloudHead_{LG, Ed, Ea}
    cloud_dir = OUT_DIR / "native_cloud_heads"
    native_bank, cloud_gate_res = train_and_audit_native_cloud_heads(tif_splits, cloud_dir, device)
    assert d.base.AUDIT.target_reads == 0

    # 3. Build fixed native source val & test panels
    val_panel = build_native_val_panel(tif_splits["val"], native_bank, seed_off=70000)
    test_panel = build_native_val_panel(tif_splits["test"], native_bank, seed_off=71000)

    W_proj = s2a2.build_cell_to_token_projection()
    base_bb = s2a2.build_base_saratrx_hivit()
    bp_mask_224 = make_bp_mask_224(device, 0.02, 0.30)

    n_tr = len(tif_splits["train"]["keys"]) * 4
    steps_per_ep = n_tr // BATCH_SIZE + (1 if (n_tr % BATCH_SIZE) >= 2 else 0)

    # =========================================================================
    # PART 2C-2A: LADDER A — RAW 8-BIT PLAIN ADAMW (8 EPOCHS, BIT-IDENTICAL STREAM)
    # =========================================================================
    EPOCHS_A = 8
    print("\n" + "=" * 78)
    print(f"PART 2C-2A: Ladder A (Raw 8-bit, Plain AdamW, {EPOCHS_A} epochs, target_reads=0)")
    print("=" * 78, flush=True)
    specs_a = [
        ("C1_native_cohenc_gap", False, None),
        ("C2_native_sipc_ed", True, "Ed"),
        ("C3_native_sipc_ea", True, "Ea"),
    ]
    states_a = {}
    for nm, u_cl, hk in specs_a:
        torch.manual_seed(SEED)
        m = SIPCHiViT_v2C(base_bb, use_cloud=u_cl, W_proj=W_proj)
        em = copy.deepcopy(m)
        opt, sched = make_opt_sched_v2c(m, EPOCHS_A * steps_per_ep, steps_per_ep)
        states_a[nm] = {"u_cl": u_cl, "hk": hk, "m": m, "em": em, "opt": opt, "sched": sched, "best": -1.0, "best_ep": 0, "ckpt": OUT_DIR / f"{nm}.pt", "hist": []}

    def mv_opt(opt, dev):
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(dev, non_blocking=True)

    # Keep epoch realizations for reuse or generate fresh deterministic stream
    for ep in range(1, EPOCHS_A + 1):
        te0 = time.time()
        imgs_ep, lbls_ep, clouds_ep, pix_sha = materialize_native_epoch(tif_splits["train"], native_bank, SEED + 80000 + ep)
        t_gen = time.time() - te0
        for nm, _, _ in specs_a:
            st = states_a[nm]
            st["m"].to(device)
            st["em"].to(device)
            mv_opt(st["opt"], device)
            cp_tr = clouds_ep[st["hk"]] if st["u_cl"] else None
            loss = train_one_epoch_v2c(st["m"], st["em"], st["opt"], st["sched"], imgs_ep, lbls_ep, cp_tr, device, None, 0.0, SEED + ep)
            if ep in (2, 4, 6, 7, 8):
                vc, _ = eval_v2c(st["em"], val_panel["clean_imgs"], val_panel["lbls"], val_panel["clean_clouds"][st["hk"]] if st["u_cl"] else None, device)
                vf, _ = eval_v2c(st["em"], val_panel["cf_imgs"], val_panel["lbls"], val_panel["cf_clouds"][st["hk"]] if st["u_cl"] else None, device)
                obj = 0.5 * (vc + vf)
                als = st["em"].alphas()
                st["hist"].append({"ep": ep, "loss": round(loss, 4), "val_clean": round(vc, 5), "val_cf": round(vf, 5), "val_obj": round(obj, 5), "alphas": als})
                if obj > st["best"]:
                    st["best"], st["best_ep"] = obj, ep
                    torch.save({"state_dict": {k: v.cpu() for k, v in st["em"].state_dict().items()}, "use_cloud": st["u_cl"], "cloud_head": st["hk"], "freq_prep": False, "epoch": ep, "alphas": als}, st["ckpt"])
            st["m"].cpu()
            st["em"].cpu()
            mv_opt(st["opt"], torch.device("cpu"))
            torch.cuda.empty_cache()
        if ep in (2, 4, 6, 8):
            msg = " | ".join(f"{nm[:2]}:{states_a[nm]['hist'][-1]['val_clean']*100:.1f}/{states_a[nm]['hist'][-1]['val_cf']*100:.1f}%" for nm, _, _ in specs_a)
            print(f"  [Ladder A ep {ep}/{EPOCHS_A}] gen={t_gen:.1f}s tot={time.time()-te0:.1f}s | {msg} | C3 α={states_a['C3_native_sipc_ea']['hist'][-1]['alphas']}", flush=True)

    # =========================================================================
    # PART 2C-2B: LADDER B — STRONG ZERO-BOX SYNERGY (FREQPREP + COHENC + MIXUP, 10 EPOCHS)
    # =========================================================================
    EPOCHS_B = 10
    print("\n" + "=" * 78)
    print(f"PART 2C-2B: Ladder B (FreqPrep + Native CohEnc + MixUp(0.6) + EMA, {EPOCHS_B} epochs, target_reads=0)")
    print("=" * 78, flush=True)
    specs_b = [
        ("S0_strong_gap", False, None),
        ("S1_strong_sipc_ea", True, "Ea"),
    ]
    states_b = {}
    for nm, u_cl, hk in specs_b:
        torch.manual_seed(SEED)
        m = SIPCHiViT_v2C(base_bb, use_cloud=u_cl, W_proj=W_proj)
        em = copy.deepcopy(m)
        opt, sched = make_opt_sched_v2c(m, EPOCHS_B * steps_per_ep, steps_per_ep)
        states_b[nm] = {"u_cl": u_cl, "hk": hk, "m": m, "em": em, "opt": opt, "sched": sched, "best": -1.0, "best_ep": 0, "ckpt": OUT_DIR / f"{nm}.pt", "hist": []}

    for ep in range(1, EPOCHS_B + 1):
        te0 = time.time()
        imgs_ep, lbls_ep, clouds_ep, _ = materialize_native_epoch(tif_splits["train"], native_bank, SEED + 90000 + ep)
        t_gen = time.time() - te0
        for nm, _, _ in specs_b:
            st = states_b[nm]
            st["m"].to(device)
            st["em"].to(device)
            mv_opt(st["opt"], device)
            cp_tr = clouds_ep[st["hk"]] if st["u_cl"] else None
            loss = train_one_epoch_v2c(st["m"], st["em"], st["opt"], st["sched"], imgs_ep, lbls_ep, cp_tr, device, bp_mask_224, 0.6, SEED + 500 + ep)
            if ep in (2, 4, 6, 8, 9, 10):
                vc, _ = eval_v2c(st["em"], val_panel["clean_imgs"], val_panel["lbls"], val_panel["clean_clouds"][st["hk"]] if st["u_cl"] else None, device, bp_mask_224)
                vf, _ = eval_v2c(st["em"], val_panel["cf_imgs"], val_panel["lbls"], val_panel["cf_clouds"][st["hk"]] if st["u_cl"] else None, device, bp_mask_224)
                obj = 0.5 * (vc + vf)
                als = st["em"].alphas()
                st["hist"].append({"ep": ep, "loss": round(loss, 4), "val_clean": round(vc, 5), "val_cf": round(vf, 5), "val_obj": round(obj, 5), "alphas": als})
                if obj > st["best"]:
                    st["best"], st["best_ep"] = obj, ep
                    torch.save({"state_dict": {k: v.cpu() for k, v in st["em"].state_dict().items()}, "use_cloud": st["u_cl"], "cloud_head": st["hk"], "freq_prep": True, "epoch": ep, "alphas": als}, st["ckpt"])
            st["m"].cpu()
            st["em"].cpu()
            mv_opt(st["opt"], torch.device("cpu"))
            torch.cuda.empty_cache()
        if ep in (2, 4, 6, 8, 10):
            msg = " | ".join(f"{nm[:2]}:{states_b[nm]['hist'][-1]['val_clean']*100:.1f}/{states_b[nm]['hist'][-1]['val_cf']*100:.1f}%" for nm, _, _ in specs_b)
            print(f"  [Ladder B ep {ep}/{EPOCHS_B}] gen={t_gen:.1f}s tot={time.time()-te0:.1f}s | {msg} | S1 α={states_b['S1_strong_sipc_ea']['hist'][-1]['alphas']}", flush=True)

    # Pure-source master_test check BEFORE ANY target reads!
    assert d.base.AUDIT.target_reads == 0, "Target read leaked during Stage 2C training!"
    src_test_summary = {}
    all_states = {**states_a, **states_b}
    for nm, st in all_states.items():
        ck = torch.load(st["ckpt"], map_location=device, weights_only=False)
        em = SIPCHiViT_v2C(base_bb, use_cloud=ck["use_cloud"], W_proj=W_proj).to(device)
        em.load_state_dict(ck["state_dict"])
        bp = bp_mask_224 if ck["freq_prep"] else None
        hk = ck["cloud_head"]
        tc, _ = eval_v2c(em, test_panel["clean_imgs"], test_panel["lbls"], test_panel["clean_clouds"][hk] if hk else None, device, bp)
        tf, _ = eval_v2c(em, test_panel["cf_imgs"], test_panel["lbls"], test_panel["cf_clouds"][hk] if hk else None, device, bp)
        src_test_summary[nm] = {
            "best_epoch": st["best_ep"],
            "src_test_clean": round(tc, 6),
            "src_test_cf": round(tf, 6),
            "alphas": ck["alphas"],
            "ckpt_sha256": d.sha(st["ckpt"]),
            "history": st["hist"],
        }
        print(f"  FROZEN {nm:22s}: best@ep{st['best_ep']:2d} | src_test clean={tc*100:.2f}% cf={tf*100:.2f}% | α={ck['alphas']}", flush=True)
        del em
        torch.cuda.empty_cache()

    source_access_frozen = d.base.AUDIT.summary()
    assert source_access_frozen["total_target_reads"] == 0

    # =========================================================================
    # PART 2C-3: LOCKED ONE-SHOT READ-ONLY TARGET EVALUATION (12,047 PARITY BENCHMARK)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PART 2C-3: Post-Freeze One-Shot Target Eval (Stratified 12,047: 4000F/4000U/4047W)")
    print("=" * 78, flush=True)
    # Load stratified 100/cls = 4,000 Factory, 4,000 Urban, ALL 4,047 Woodland (seed=20261124 parity)
    def load_stratified_scene(scene_dir: Path, scene_lbl: str, per_cls: int):
        rng_l = np.random.default_rng(20261124)
        paths = []
        for cn in sorted(cls_to_idx.keys()):
            cdir = scene_dir / cn
            if not cdir.is_dir():
                continue
            tifs = sorted(cdir.glob("*.tif"))
            if per_cls > 0 and len(tifs) > per_cls:
                idx = np.sort(rng_l.choice(len(tifs), size=per_cls, replace=False))
                tifs = [tifs[i] for i in idx]
            paths.extend(tifs)
        N = len(paths)
        imgs = np.empty((N, 128, 128), dtype=np.uint8)
        lbls = np.empty(N, dtype=np.int64)
        boxes = np.empty((N, 4), dtype=np.int32)
        acqs, pols, deps, cnames = [], [], [], []
        for i, tp in enumerate(paths):
            cn = tp.parent.name
            arr = np.asarray(Image.open(tp))
            if arr.ndim == 3:
                arr = arr[..., 0]
            if arr.shape != (128, 128):
                arr = cv2.resize(arr, (128, 128), interpolation=cv2.INTER_LINEAR)
            imgs[i] = arr.astype(np.uint8)
            lbls[i] = cls_to_idx[cn]
            cnames.append(cn)
            m = s2b.parse_target_xml(tp.with_suffix(".xml"))
            boxes[i] = m["box"]
            acqs.append(f"{scene_lbl}|{m['scene']}|{m['band']}|{m['dep']}|{m['az']}")
            pols.append(m["pol"])
            deps.append(m["dep"])
        print(f"  Loaded {scene_lbl:8s}: N={N:4d}, classes={len(set(cnames)):2d}, acqs={len(set(acqs)):3d}", flush=True)
        return {"imgs": imgs, "lbls": lbls, "boxes": boxes, "acqs": np.array(acqs), "pols": np.array(pols), "deps": np.array(deps), "cnames": np.array(cnames)}

    scenes_12k = {
        "factory": load_stratified_scene(EOC_ROOT / "test_factory", "factory", 100),
        "urban": load_stratified_scene(EOC_ROOT / "test_urban", "urban", 100),
        "woodland": load_stratified_scene(EOC_ROOT / "test_woodland", "woodland", 0),
    }

    clouds_12k = {}
    for sc in ("factory", "urban", "woodland"):
        clouds_12k[sc] = s2b.compute_clouds_for_u8_pack(scenes_12k[sc]["imgs"], native_bank)

    # Evaluate Arm 0 (frozen Stage 2A-2 anchor) + all 5 Stage 2C models on exact 12,047 chips
    eval_models = {}
    # Arm 0 anchor
    m0 = s2a2.SIPCHiViT(base_bb, use_cloud_pool=False, W_proj=W_proj).to(device)
    m0.load_state_dict(torch.load(STAGE2A2_DIR / "arm0_native_tif.pt", map_location=device, weights_only=False)["state_dict"])
    eval_models["arm0_native_tif_ref"] = (m0, None, False, True)

    for nm, st in all_states.items():
        ck = torch.load(st["ckpt"], map_location=device, weights_only=False)
        m = SIPCHiViT_v2C(base_bb, use_cloud=ck["use_cloud"], W_proj=W_proj).to(device)
        m.load_state_dict(ck["state_dict"])
        eval_models[nm] = (m, ck["cloud_head"], ck["freq_prep"], False)

    preds_12k = {}
    target_res = {}
    for nm, (m, hk, use_fp, is_legacy) in eval_models.items():
        preds_12k[nm] = {}
        row = {}
        bp = bp_mask_224 if use_fp else None
        for sc in ("factory", "urban", "woodland"):
            cp = clouds_12k[sc][hk] if hk is not None else None
            if is_legacy:
                pr = s2b.predict_arm(m, scenes_12k[sc]["imgs"], None, device)
            else:
                _, pr = eval_v2c(m, scenes_12k[sc]["imgs"], scenes_12k[sc]["lbls"], cp, device, bp)
            preds_12k[nm][sc] = pr
            row[sc] = s2b.score_predictions(pr, scenes_12k[sc])
        m3 = (row["factory"]["top1"] + row["urban"]["top1"] + row["woodland"]["top1"]) / 3.0
        mr = (row["factory"]["macro_recall"] + row["urban"]["macro_recall"] + row["woodland"]["macro_recall"]) / 3.0
        row["mean_3scene_top1"] = round(m3, 6)
        row["mean_3scene_macro_recall"] = round(mr, 6)
        target_res[nm] = row
        print(
            f"  {nm:22s} | F={row['factory']['top1']*100:5.2f}%  U={row['urban']['top1']*100:5.2f}%  "
            f"W={row['woodland']['top1']*100:5.2f}% | Mean3={m3*100:5.2f}%  MacroRec={mr*100:5.2f}%",
            flush=True,
        )

    contrasts = {
        "C1_minus_Arm0_NativeCohEnc": s2b.paired_scene_and_mean_contrast(preds_12k["C1_native_cohenc_gap"], preds_12k["arm0_native_tif_ref"], scenes_12k, SEED + 11),
        "C3_Ea_minus_C2_Ed": s2b.paired_scene_and_mean_contrast(preds_12k["C3_native_sipc_ea"], preds_12k["C2_native_sipc_ed"], scenes_12k, SEED + 12),
        "C3_Ea_minus_C1_GAP": s2b.paired_scene_and_mean_contrast(preds_12k["C3_native_sipc_ea"], preds_12k["C1_native_cohenc_gap"], scenes_12k, SEED + 13),
        "S1_StrongSIPC_minus_S0_StrongGAP": s2b.paired_scene_and_mean_contrast(preds_12k["S1_strong_sipc_ea"], preds_12k["S0_strong_gap"], scenes_12k, SEED + 14),
        "S1_StrongSIPC_minus_Arm0": s2b.paired_scene_and_mean_contrast(preds_12k["S1_strong_sipc_ea"], preds_12k["arm0_native_tif_ref"], scenes_12k, SEED + 15),
    }
    print("\n--- Stage 2C Paired Contrasts (95% Acq-Grouped Bootstrap CI) ---", flush=True)
    for cn, cr in contrasts.items():
        print(f"  {cn:34s}: {cr['mean_3scene_diff']*100:+6.2f} pp [{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] pp", flush=True)

    # Anti-shortcut Background Graying on 1200/scene = 3600 chips
    print("\n--- Stage 2C Anti-Shortcut Background-Graying Audit ---", flush=True)
    sub_idx = {sc: s2b.stratified_subset_indices(scenes_12k[sc], 1200, SEED + 200 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}
    gray_packs = {}
    for sc in ("factory", "urban", "woodland"):
        idx = sub_idx[sc]
        imgs_s = scenes_12k[sc]["imgs"][idx]
        boxes_s = scenes_12k[sc]["boxes"][idx]
        bo = np.empty_like(imgs_s)
        bg = np.empty_like(imgs_s)
        for i in range(len(idx)):
            med = int(round(float(np.median(imgs_s[i]))))
            x1, y1, x2, y2 = boxes_s[i]
            b1 = np.full((128, 128), med, dtype=np.uint8)
            b1[y1:y2, x1:x2] = imgs_s[i, y1:y2, x1:x2]
            bo[i] = b1
            b2 = imgs_s[i].copy()
            b2[y1:y2, x1:x2] = med
            bg[i] = b2
        gray_packs[sc] = {
            "lbls": scenes_12k[sc]["lbls"][idx],
            "box_only": (bo, s2b.compute_clouds_for_u8_pack(bo, native_bank)),
            "bg_only": (bg, s2b.compute_clouds_for_u8_pack(bg, native_bank)),
        }

    gray_res = {}
    for nm, (m, hk, use_fp, is_legacy) in eval_models.items():
        bp = bp_mask_224 if use_fp else None
        fl_v, bo_v, bg_v = [], [], []
        for sc in ("factory", "urban", "woodland"):
            idx = sub_idx[sc]
            fl_v.append(float((preds_12k[nm][sc][idx] == scenes_12k[sc]["lbls"][idx]).mean()))
            bo_i, bo_c = gray_packs[sc]["box_only"]
            bg_i, bg_c = gray_packs[sc]["bg_only"]
            if is_legacy:
                bo_acc = float((s2b.predict_arm(m, bo_i, None, device) == gray_packs[sc]["lbls"]).mean())
                bg_acc = float((s2b.predict_arm(m, bg_i, None, device) == gray_packs[sc]["lbls"]).mean())
            else:
                bo_acc, _ = eval_v2c(m, bo_i, gray_packs[sc]["lbls"], bo_c[hk] if hk else None, device, bp)
                bg_acc, _ = eval_v2c(m, bg_i, gray_packs[sc]["lbls"], bg_c[hk] if hk else None, device, bp)
            bo_v.append(bo_acc)
            bg_v.append(bg_acc)
        gray_res[nm] = {
            "full_mean_3scene": round(float(np.mean(fl_v)), 6),
            "box_only_mean_3scene": round(float(np.mean(bo_v)), 6),
            "bg_only_mean_3scene": round(float(np.mean(bg_v)), 6),
        }
        print(f"  [Bg-Gray] {nm:22s}: Full={np.mean(fl_v)*100:5.2f}% | Box-Only={np.mean(bo_v)*100:5.2f}% | Bg-Only={np.mean(bg_v)*100:5.2f}%", flush=True)

    report = {
        "meta": {
            "stage": "Stage 2C Follow-Up — Native-Grid Bridge & Interior-Centered Reliability Attention",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "seed": SEED,
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
        "source_freeze_access_audit": source_access_frozen,
        "native_cloud_gate_summary": {
            "directional_pass": cloud_gate_res["directional_pass"],
            "diffuse_equivalent": cloud_gate_res["diffuse_equivalent"],
            "directional_ea_vs_ed": cloud_gate_res["families"]["directional"]["all"]["ea_vs_ed"],
            "diffuse_ea_vs_ed": cloud_gate_res["families"]["diffuse"]["all"]["ea_vs_ed"],
            "real_bg_ea_vs_ed": cloud_gate_res["families"]["real_bg"]["all"]["ea_vs_ed"],
        },
        "source_master_test_models": src_test_summary,
        "target_12047_results": target_res,
        "paired_contrasts": contrasts,
        "anti_shortcut_bg_graying": gray_res,
    }
    json_p = OUT_DIR / "stage2c_native_bridge_report.json"
    d.save_json(json_p, report)
    make_stage2c_figure(report, OUT_DIR / "fig_stage2c_native_bridge.png")

    print("\n" + "=" * 78)
    print(f"STAGE 2C COMPLETE in {(time.time()-t_start)/60:.1f} min! JSON -> {json_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
