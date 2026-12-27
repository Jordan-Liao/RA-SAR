#!/usr/bin/env python3
"""
SIPC-v3 Stage 2A-2: Pure-Source 7-Arm SARATR-X HiViT-B Training & Cryptographic Freeze.

Strictly enforces STAGE_2_PROTOCOL.md:
  - target_reads == 0 (verified dynamically via stage2a1_data.base.AUDIT)
  - Verifies SHA-256 of frozen Stage 2A-1 cloud heads (LG.pt, Ed.pt, Ea.pt),
    feature_scalers.npz, frozen_heads.json, m4_train_fits.json, STAGE_2_PROTOCOL.md
  - Reuses the exact disjoint master split (112 train / 32 val / 48 test) across all 4 pols
  - Trains 7 arms (Arm 0 Anchor Native TIF + Arms 1..6 unified complex-projected pipeline)
    with bit-identical initial HiViT-B weights, shared hashed replay manifest, and
    bit-identical pixel tensors across Arms 3..6
  - Selects earliest maximizing EMA epoch on shared master_val objective:
      0.5 * Acc(clean_native_val) + 0.5 * Acc(fixed_counterfactual_val)
  - Evaluates frozen checkpoints on pure source master_test ONLY (target_reads == 0)
  - Persists all 7 frozen checkpoints + full SHA-256 manifest + active AccessAuditLog

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage2a2_20261127\
"""

import copy
import hashlib
import json
import math
import os
import sys
import time
import warnings
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
STAGE2A1_DIR = HERE / "stage2a1_20261127_confirmed"
OUT_DIR = HERE / "stage2a2_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
PRETRAIN_600 = SARATRX_ROOT / "model" / "checkpoint-600.pth"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SARATRX_ROOT))

import stage2a1_data as d  # noqa: E402
import stage2a1_run as r2a1  # noqa: E402
from model.HiVit import HiViT, interpolate_pos_embed  # noqa: E402
from timm.models.layers import trunc_normal_  # noqa: E402

SEED = 20261127
EPOCHS = 12
BATCH_SIZE = 64
LR_BACKBONE = 1e-4
WD_BACKBONE = 0.05
LR_POOL = 1e-2  # Un-starved scalar lr for softplus(u_rev), softplus(u_tie); identical across Arms 4..6
EMA_DECAY = 0.996
INIT_ALPHA = 0.05
SHIFT_RANGE = 8  # integer translation in [-8, +8], zero-fill without wrap


# =============================================================================
# EXACT CELL-TO-TOKEN OVERLAP PROJECTION (8x8 over [16:112] -> 14x14 tokens)
# =============================================================================
def build_cell_to_token_projection() -> np.ndarray:
    """
    Exact fractional area overlap matrix W_proj of shape (196, 64).
    Token (tr, tc) covers [tr*128/14, (tr+1)*128/14] x [tc*128/14, (tc+1)*128/14].
    Cell  (cr, cc) covers [16+12*cr, 16+12*(cr+1)]   x [16+12*cc, 16+12*(cc+1)].
    W_proj[t, c] = Area(token_t ∩ cell_c) / Area(token_t).
    Outside [16:112]^2 -> row sum == 0; on boundary tokens -> averaged over full token area.
    """
    step = 128.0 / 14.0
    tok_area = step * step
    W = np.zeros((196, 64), dtype=np.float32)
    for tr in range(14):
        ty0, ty1 = tr * step, (tr + 1) * step
        for tc in range(14):
            tx0, tx1 = tc * step, (tc + 1) * step
            t_idx = tr * 14 + tc
            for cr in range(8):
                cy0, cy1 = 16.0 + 12.0 * cr, 16.0 + 12.0 * (cr + 1)
                oy = max(0.0, min(ty1, cy1) - max(ty0, cy0))
                if oy <= 0.0:
                    continue
                for cc in range(8):
                    cx0, cx1 = 16.0 + 12.0 * cc, 16.0 + 12.0 * (cc + 1)
                    ox = max(0.0, min(tx1, cx1) - max(tx0, cx0))
                    if ox > 0.0:
                        W[t_idx, cr * 8 + cc] = (oy * ox) / tok_area
    return W


# =============================================================================
# OBSERVATION-ONLY FEATURE EXTRACTION (BIT-EXACT PARITY WITH stage2a1_data)
# =============================================================================
def features_obs_only(y1: np.ndarray, valid: np.ndarray):
    """Exact observation-side features matching stage2a1_data.features(y0, y1, valid)[:4]."""
    obs = y1.astype(np.float64) / 255.0
    b = d.cell_array(y1).astype(int)
    m = d.cell_array(valid)
    d1 = b[:, d.PAIR_I] - b[:, d.PAIR_J]
    good = m[:, d.PAIR_I] & m[:, d.PAIR_J]
    w = np.maximum(good.sum(axis=1), 1)
    tie = ((d1 == 0) & good).sum(axis=1) / w
    rr, cc = np.indices((8, 8))
    m_sum = np.maximum(m.sum(axis=1), 1)
    local = np.column_stack(
        [
            d.summary(b / 255.0, m),
            d.summary(np.abs(d1) / 255.0, good),
            tie,
            ((b == 255) & m).sum(axis=1) / m_sum,
            ((b <= 1) & m).sum(axis=1) / m_sum,
            rr.ravel() / 7.0,
            cc.ravel() / 7.0,
        ]
    )
    outer = valid.copy()
    outer[16:112, 16:112] = False
    glob = []
    for support in (outer, valid):
        vals = obs[support]
        if vals.size == 0:
            vals = np.zeros(1, dtype=np.float64)
        glob.extend(
            [
                vals.mean(),
                vals.std(),
                *np.percentile(vals, [10, 25, 50, 75, 90, 95, 99]),
                np.mean(vals == 1.0),
                np.mean(vals <= 1.0 / 255.0),
            ]
        )
    aligned, displaced, gate = d.strip_features(obs, valid)
    lg = np.column_stack([local, np.tile(glob, (64, 1))])
    return lg.astype(np.float32), aligned.astype(np.float32), displaced.astype(np.float32), gate.astype(np.float32)


def shift_u8_zero_fill(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Integer translation in [-8, +8] with zero-fill and no wrap (matching project shift)."""
    if dy == 0 and dx == 0:
        return img.copy()
    out = np.zeros_like(img)
    H, W = img.shape
    src_y0, src_y1 = max(0, -dy), min(H, H - dy)
    dst_y0, dst_y1 = max(0, dy), min(H, H + dy)
    src_x0, src_x1 = max(0, -dx), min(W, W - dx)
    dst_x0, dst_x1 = max(0, dx), min(W, W + dx)
    out[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return out


# =============================================================================
# FROZEN STAGE 2A-1 CLOUD HEAD WRAPPER (GPU BATCHED INFERENCE)
# =============================================================================
class FrozenCloudBank:
    def __init__(self, stage2a1_dir: Path, device: torch.device):
        self.device = device
        meta = json.loads((stage2a1_dir / "frozen_heads.json").read_text(encoding="utf-8"))
        hashes = json.loads((stage2a1_dir / "pre_cloud_test_hashes.json").read_text(encoding="utf-8"))
        # Verify exact SHA-256 of every Stage 2A-1 frozen head artifact
        for fname, exp_sha in hashes.items():
            got = d.sha(stage2a1_dir / fname)
            if got != exp_sha:
                raise RuntimeError(f"Frozen Stage 2A-1 hash mismatch on {fname}: {got} != {exp_sha}")

        sc = np.load(stage2a1_dir / "feature_scalers.npz")
        self.norm = {
            "lg": (torch.from_numpy(sc["lg_mean"]).to(device), torch.from_numpy(sc["lg_scale"]).to(device)),
            "ext": (torch.from_numpy(sc["ext_mean"]).to(device), torch.from_numpy(sc["ext_scale"]).to(device)),
            "gate": (torch.from_numpy(sc["gate_mean"]).to(device), torch.from_numpy(sc["gate_scale"]).to(device)),
        }
        n_lg = int(sc["lg_mean"].shape[0])
        n_ext = int(sc["ext_mean"].shape[0])
        n_gate = int(sc["gate_mean"].shape[0])

        self.models = {}
        self.temps = {}
        for arm in ("LG", "Ed", "Ea"):
            m = r2a1.CloudHead(n_lg, n_ext, n_gate).to(device)
            m.load_state_dict(torch.load(stage2a1_dir / f"{arm}.pt", map_location=device, weights_only=True))
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
            self.models[arm] = m
            self.temps[arm] = float(meta[arm]["temperature"])
        self.verified_hashes = hashes

    @torch.no_grad()
    def infer_batch_chips(self, lg_np: np.ndarray, ea_np: np.ndarray, ed_np: np.ndarray, gate_np: np.ndarray):
        """
        Inputs: (N_chips, 64, F) float32 arrays.
        Returns dict {'LG', 'Ed', 'Ea'} -> (N_chips, 64, 2) float16 [p_rev, p_tie].
        """
        N = lg_np.shape[0]
        lg_t = torch.from_numpy(lg_np.reshape(-1, lg_np.shape[-1])).to(self.device)
        ea_t = torch.from_numpy(ea_np.reshape(-1, ea_np.shape[-1])).to(self.device)
        ed_t = torch.from_numpy(ed_np.reshape(-1, ed_np.shape[-1])).to(self.device)
        gt_t = torch.from_numpy(gate_np.reshape(-1, gate_np.shape[-1])).to(self.device)

        x = (lg_t - self.norm["lg"][0]) / self.norm["lg"][1]
        e_a = (ea_t - self.norm["ext"][0]) / self.norm["ext"][1]
        e_d = (ed_t - self.norm["ext"][0]) / self.norm["ext"][1]
        a = (gt_t - self.norm["gate"][0]) / self.norm["gate"][1]
        z_e = torch.zeros_like(e_a)
        z_a = torch.zeros_like(a)

        out = {}
        bs = 16384
        for arm, (ei, ai) in [("LG", (z_e, z_a)), ("Ed", (e_d, a)), ("Ea", (e_a, a))]:
            m = self.models[arm]
            T = self.temps[arm]
            probs = []
            for s in range(0, x.shape[0], bs):
                e = min(x.shape[0], s + bs)
                z = m(x[s:e], ei[s:e], ai[s:e]) / T
                pr = torch.softmax(z, dim=1)[:, 1:3]  # [p_rev, p_tie]
                probs.append(pr.half().cpu().numpy())
            out[arm] = np.concatenate(probs, axis=0).reshape(N, 64, 2)
        return out


# =============================================================================
# SIPC-HiViT-B RECOGNITION MODEL (EXACT STAGE_2_PROTOCOL SECTION 3.1 & 3.3)
# =============================================================================
class SIPCHiViT(nn.Module):
    def __init__(self, base_backbone: nn.Module, use_cloud_pool: bool, W_proj: np.ndarray):
        super().__init__()
        self.backbone = copy.deepcopy(base_backbone)
        self.use_cloud_pool = bool(use_cloud_pool)
        self.register_buffer("W_proj", torch.from_numpy(W_proj))  # (196, 64)
        if self.use_cloud_pool:
            u0 = math.log(math.expm1(INIT_ALPHA))
            self.u_rev = nn.Parameter(torch.tensor(u0, dtype=torch.float32))
            self.u_tie = nn.Parameter(torch.tensor(u0, dtype=torch.float32))
        else:
            self.u_rev = None
            self.u_tie = None

    def alphas(self):
        if not self.use_cloud_pool:
            return None, None
        return float(F.softplus(self.u_rev).item()), float(F.softplus(self.u_tie).item())

    def forward(self, x_224: torch.Tensor, cloud_p: torch.Tensor = None):
        tok = self.backbone.forward_features(x_224)  # (B, 196, 512)
        if not self.use_cloud_pool:
            h = tok.mean(dim=1)
        else:
            # cloud_p: (B, 64, 2) = [p_rev, p_tie]
            p_rev_tok = torch.matmul(cloud_p[:, :, 0].float(), self.W_proj.T)  # (B, 196)
            p_tie_tok = torch.matmul(cloud_p[:, :, 1].float(), self.W_proj.T)  # (B, 196)
            a_rev = F.softplus(self.u_rev)
            a_tie = F.softplus(self.u_tie)
            log_w = -a_rev * p_rev_tok - a_tie * p_tie_tok  # b_ext == 0 fixed!
            w = torch.softmax(log_w, dim=1).to(tok.dtype)
            h = torch.sum(tok * w.unsqueeze(-1), dim=1)
        h = self.backbone.fc_norm(h)
        return self.backbone.head(h)


def build_base_saratrx_hivit() -> nn.Module:
    torch.manual_seed(SEED)
    m = HiViT(
        img_size=224,
        embed_dim=512,
        depths=[2, 2, 20],
        num_heads=8,
        stem_mlp_ratio=3.0,
        in_chans=3,
        mlp_ratio=4.0,
        num_classes=40,
        ape=True,
        rpe=False,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        drop_path_rate=0.0,
    )
    ck = torch.load(PRETRAIN_600, map_location="cpu", weights_only=False)["model"]
    ck = {k.replace("module.", ""): v for k, v in ck.items()}
    sd = m.state_dict()
    for k in ["head.weight", "head.bias"]:
        if k in ck and ck[k].shape != sd[k].shape:
            del ck[k]
    interpolate_pos_embed(m, ck)
    m.load_state_dict(ck, strict=False)
    trunc_normal_(m.head.weight, std=0.01)
    nn.init.zeros_(m.head.bias)
    m.head = nn.Sequential(nn.BatchNorm1d(m.head.in_features, affine=False, eps=1e-6), m.head)

    for name, p in m.named_parameters():
        p.requires_grad = False
        if name.startswith("fc_norm") or name.startswith("head"):
            p.requires_grad = True
        elif name.startswith("blocks."):
            bidx = int(name.split(".")[1])
            if bidx >= 14:
                p.requires_grad = True
    return m


@torch.no_grad()
def update_ema(ema_m: nn.Module, m: nn.Module, decay: float):
    for ep, mp in zip(ema_m.parameters(), m.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
    for eb, mb in zip(ema_m.buffers(), m.buffers()):
        if eb.dtype.is_floating_point:
            eb.data.mul_(decay).add_(mb.data, alpha=1.0 - decay)
        else:
            eb.data.copy_(mb.data)


def make_optimizer_and_sched(model: SIPCHiViT, total_steps: int, warmup_steps: int):
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n not in ("u_rev", "u_tie")]
    groups = [{"params": bb_params, "lr": LR_BACKBONE, "weight_decay": WD_BACKBONE}]
    if model.use_cloud_pool:
        groups.append({"params": [model.u_rev, model.u_tie], "lr": LR_POOL, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


@torch.no_grad()
def eval_model_on_pack(
    model: SIPCHiViT,
    imgs_u8: np.ndarray,
    labels: np.ndarray,
    cloud_p: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    N = len(labels)
    correct = 0
    for s in range(0, N, 128):
        e = min(N, s + 128)
        x01 = torch.from_numpy(imgs_u8[s:e]).to(device, non_blocking=True).float().unsqueeze(1) / 255.0
        x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        cp = torch.from_numpy(cloud_p[s:e]).to(device, non_blocking=True) if (model.use_cloud_pool and cloud_p is not None) else None
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x224, cp)
        preds = logits.argmax(dim=1).cpu().numpy()
        correct += int((preds == labels[s:e]).sum())
    return float(correct) / float(N)


def train_one_epoch(
    model: SIPCHiViT,
    ema_model: SIPCHiViT,
    opt,
    sched,
    imgs_u8: np.ndarray,
    labels: np.ndarray,
    cloud_p: np.ndarray,
    device: torch.device,
) -> float:
    model.train()
    N = len(labels)
    tot_loss = 0.0
    n_steps = 0
    for s in range(0, N, BATCH_SIZE):
        e = min(N, s + BATCH_SIZE)
        if e - s < 2:
            continue
        x01 = torch.from_numpy(imgs_u8[s:e]).to(device, non_blocking=True).float().unsqueeze(1) / 255.0
        x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        yb = torch.from_numpy(labels[s:e]).to(device, non_blocking=True)
        cp = torch.from_numpy(cloud_p[s:e]).to(device, non_blocking=True) if (model.use_cloud_pool and cloud_p is not None) else None

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x224, cp)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, EMA_DECAY)
        tot_loss += float(loss.item())
        n_steps += 1
    return tot_loss / max(1, n_steps)


# =============================================================================
# DATA PRELOADING & DETERMINISTIC REPLAY BUILDERS
# =============================================================================
def preload_source_all(ms: dict, cls_to_idx: dict):
    """
    Preload all 4,896 quad-pol .mat complex64 fields (~2.56 GB) and all 19,584 .tif uint8 chips (~0.32 GB)
    once into RAM, routed strictly through stage2a1_data.base.AUDIT.
    """
    t0 = time.time()
    tif_by_key = {}
    for r in ms["tif_records"]:
        tif_by_key[(r["cls"], r["scene"], r["band"], r["dep"], r["az"], r["pol"])] = r

    split_data = {}
    for split in ("train", "val", "test"):
        acqs = ms[split + "_acqs"]
        keys = [k for k in ms["one_to_one_keys"] if k[1:] in acqs]
        n_k = len(keys)
        mats = np.empty((n_k, 4, 128, 128), dtype=np.complex64)
        tifs = np.empty((n_k, 4, 128, 128), dtype=np.uint8)
        recs = []
        lbls = np.empty(n_k, dtype=np.int64)
        valid_donor_mask = np.zeros(n_k, dtype=bool)
        for i, k in enumerate(keys):
            rec = ms["mat_map"][k][0]
            recs.append(rec)
            lbls[i] = cls_to_idx[k[0]]
            valid_donor_mask[i] = len(d.donor_slices(rec)) > 0
            fields = d.load_fields(rec)
            for pi, p in enumerate(d.POL):
                mats[i, pi] = fields[pi].astype(np.complex64)
                tifs[i, pi] = d.base.load_tif_u8(tif_by_key[k + (p,)]["xml_path"])
        split_data[split] = {
            "keys": keys,
            "recs": recs,
            "mats": mats,
            "tifs": tifs,
            "lbls": lbls,
            "valid_donor_mask": valid_donor_mask,
        }
        print(
            f"  Preloaded {split:5s}: {n_k} keys x 4 pols = {n_k*4} chips "
            f"(usable donors={int(valid_donor_mask.sum())}/{n_k})",
            flush=True,
        )
    print(f"All 19,584 source chips preloaded in {time.time()-t0:.1f}s (target_reads={d.base.AUDIT.target_reads})", flush=True)
    return split_data


def encode_chip(amp: np.ndarray, valid: np.ndarray, m4_pars: tuple, m8_pars: dict, use_agc: bool, enc_jitter: tuple = None) -> np.ndarray:
    if use_agc:
        v = amp[valid]
        den = max(float(np.percentile(v, m8_pars["q_pct"])), 1e-12) if v.size > 0 else 1e-12
        val = 255.0 * np.power(np.maximum(amp / den, 0.0), m8_pars["gamma"])
        out = np.clip(np.rint(val), 0, 255).astype(np.uint8)
    else:
        a_p, g_p = m4_pars
        if enc_jitter is not None:
            g_mult, d_gam = enc_jitter
            a_p = a_p * g_mult
            g_p = max(0.35, min(1.35, g_p + d_gam))
        out = d.base.encode_m4_fixed(amp, a_p, g_p)
    out[~valid] = 0
    return out


def build_eval_panel(sd: dict, fits: dict, m8: dict, cloud_bank: FrozenCloudBank, seed_offset: int, split_name: str):
    """
    Build deterministic clean native TIF panel AND fixed counterfactual panel (balanced 1/3 each family,
    15% clean, 50% M4 / 50% M8, unshifted) plus frozen cloud predictions for all 3 heads.
    """
    rng = np.random.default_rng(SEED + seed_offset)
    n_k = len(sd["keys"])
    N = n_k * 4
    clean_imgs = np.empty((N, 128, 128), dtype=np.uint8)
    cf_imgs = np.empty((N, 128, 128), dtype=np.uint8)
    labels = np.empty(N, dtype=np.int64)
    families_used = np.empty(N, dtype=np.int32)

    valid_full = np.ones((128, 128), dtype=bool)
    clean_lg, clean_ea, clean_ed, clean_gt = [], [], [], []
    cf_lg, cf_ea, cf_ed, cf_gt = [], [], [], []

    # Usable donor indices grouped by acquisition
    usable_idx = [i for i in range(n_k) if sd["valid_donor_mask"][i]]
    acqs = [k[1:] for k in sd["keys"]]
    fams_key = np.resize(np.arange(3), n_k)
    rng.shuffle(fams_key)

    idx_out = 0
    for i in range(n_k):
        k = sd["keys"][i]
        rec = sd["recs"][i]
        maps = d.sample_map(rec, (0, 0))
        fam_id = int(fams_key[i])
        fam = d.FAMILIES[fam_id]
        is_clean = bool(rng.random() < 0.15)
        use_agc = bool(rng.random() < 0.50)

        d_idx = None
        if fam == "real_bg" and not is_clean:
            while True:
                cand = usable_idx[int(rng.integers(len(usable_idx)))]
                if acqs[cand] != acqs[i]:
                    d_idx = cand
                    break

        for pi, pol in enumerate(d.POL):
            # Clean native TIF chip
            tif = sd["tifs"][i, pi]
            clean_imgs[idx_out] = tif
            lg, ea, ed, gt = features_obs_only(tif, valid_full)
            clean_lg.append(lg)
            clean_ea.append(ea)
            clean_ed.append(ed)
            clean_gt.append(gt)

            # Fixed counterfactual projected chip
            S = sd["mats"][i, pi].astype(np.complex128)
            donor_bg = d.donor_background(sd["mats"][d_idx, pi].astype(np.complex128), sd["recs"][d_idx], rng) if d_idx is not None else None
            N_fld = d.field_noise(S, rec, fam, rng, donor_bg, is_clean)
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            amp_p = d.project(np.abs(S + np.exp(1j * theta) * N_fld), maps)
            y1 = encode_chip(amp_p, maps[2], fits[(k[2], k[3], pol)], m8, use_agc)
            cf_imgs[idx_out] = y1

            lg2, ea2, ed2, gt2 = features_obs_only(y1, maps[2])
            if idx_out == 0 and split_name == "val":
                # Bit-exact parity assertion against stage2a1_data.features!
                ref_row = d.features(y1, y1, maps[2])
                for a_got, a_ref in zip((lg2, ea2, ed2, gt2), ref_row[:4]):
                    np.testing.assert_allclose(a_got, a_ref, rtol=0.0, atol=1e-6)
                print("  [Parity Check] features_obs_only matches stage2a1_data.features to <1e-6!", flush=True)

            cf_lg.append(lg2)
            cf_ea.append(ea2)
            cf_ed.append(ed2)
            cf_gt.append(gt2)

            labels[idx_out] = sd["lbls"][i]
            families_used[idx_out] = fam_id
            idx_out += 1

    clean_clouds = cloud_bank.infer_batch_chips(np.stack(clean_lg), np.stack(clean_ea), np.stack(clean_ed), np.stack(clean_gt))
    cf_clouds = cloud_bank.infer_batch_chips(np.stack(cf_lg), np.stack(cf_ea), np.stack(cf_ed), np.stack(cf_gt))
    print(f"  Built fixed {split_name} panel: clean={N}, cf={N}", flush=True)
    return {
        "clean_imgs": clean_imgs,
        "cf_imgs": cf_imgs,
        "labels": labels,
        "clean_clouds": clean_clouds,
        "cf_clouds": cf_clouds,
        "families": families_used,
    }


def build_shared_replay_manifest(tr_sd: dict, out_dir: Path):
    """
    Pre-generate and hash the exact 12-epoch replay schedule shared across all 7 arms.
    Items are indexed flat: item_id = key_idx * 4 + pol_idx (0..11423).
    """
    rng = np.random.default_rng(SEED + 50000)
    n_k = len(tr_sd["keys"])
    N = n_k * 4
    usable_idx = [i for i in range(n_k) if tr_sd["valid_donor_mask"][i]]
    acqs = [k[1:] for k in tr_sd["keys"]]

    epochs_plan = []
    for ep in range(1, EPOCHS + 1):
        order = rng.permutation(N).tolist()
        shifts = rng.integers(-SHIFT_RANGE, SHIFT_RANGE + 1, size=(N, 2)).tolist()
        fams = np.resize(np.arange(3), N)
        rng.shuffle(fams)
        fams = fams.tolist()
        cleans = (rng.random(N) < 0.15).tolist()
        agcs = (rng.random(N) < 0.50).tolist()
        seeds = rng.integers(0, 2**31 - 1, size=N).tolist()
        # Channel B Arm-2 monotone gain/gamma jitters (used when not agc)
        arm2_gmult = np.exp(rng.uniform(math.log(0.60), math.log(1.65), size=N)).round(5).tolist()
        arm2_dgam = rng.uniform(-0.15, 0.15, size=N).round(5).tolist()

        donors = []
        for idx_flat, fam_id, is_cln in zip(order, fams, cleans):
            ki = idx_flat // 4
            if fam_id == 2 and not is_cln:
                while True:
                    cand = usable_idx[int(rng.integers(len(usable_idx)))]
                    if acqs[cand] != acqs[ki]:
                        donors.append(int(cand))
                        break
            else:
                donors.append(-1)

        epochs_plan.append(
            {
                "epoch": ep,
                "order": order,
                "shifts": shifts,
                "families": fams,
                "cleans": cleans,
                "agcs": agcs,
                "donors": donors,
                "seeds": seeds,
                "arm2_gmult": arm2_gmult,
                "arm2_dgam": arm2_dgam,
            }
        )

    manifest_path = out_dir / "replay_manifest.json"
    manifest_bytes = json.dumps({"seed": SEED, "epochs": EPOCHS, "n_items": N, "plan": epochs_plan}, separators=(",", ":")).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    m_sha = hashlib.sha256(manifest_bytes).hexdigest()
    print(f"Saved shared replay manifest ({len(manifest_bytes)/1e6:.2f} MB) sha256={m_sha[:16]}...", flush=True)
    return epochs_plan, m_sha


def materialize_epoch_arms012(tr_sd: dict, ep_plan: dict, mode: str, fits: dict, m8: dict):
    """Materialize one epoch of uint8 chips for Arm 0 (native TIF), Arm 1 (M4 proj), or Arm 2 (+Enc)."""
    order = ep_plan["order"]
    shifts = ep_plan["shifts"]
    agcs = ep_plan["agcs"]
    gmults = ep_plan["arm2_gmult"]
    dgams = ep_plan["arm2_dgam"]
    N = len(order)
    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    for pos, idx_flat in enumerate(order):
        ki, pi = divmod(idx_flat, 4)
        dy, dx = shifts[pos]
        lbls[pos] = tr_sd["lbls"][ki]
        if mode == "arm0":
            imgs[pos] = shift_u8_zero_fill(tr_sd["tifs"][ki, pi], dy, dx)
        else:
            k = tr_sd["keys"][ki]
            rec = tr_sd["recs"][ki]
            pol = d.POL[pi]
            maps = d.sample_map(rec, (dy, dx))
            amp = d.project(np.abs(tr_sd["mats"][ki, pi]), maps)
            if mode == "arm1":
                imgs[pos] = encode_chip(amp, maps[2], fits[(k[2], k[3], pol)], m8, use_agc=False)
            elif mode == "arm2":
                imgs[pos] = encode_chip(
                    amp,
                    maps[2],
                    fits[(k[2], k[3], pol)],
                    m8,
                    use_agc=bool(agcs[pos]),
                    enc_jitter=(gmults[pos], dgams[pos]),
                )
    return imgs, lbls


def materialize_epoch_arms3456(tr_sd: dict, ep_plan: dict, fits: dict, m8: dict, cloud_bank: FrozenCloudBank):
    """
    Materialize ONE bit-exact epoch of counterfactual uint8 chips + frozen cloud probabilities
    consumed identically by Arms 3, 4, 5, and 6.
    """
    order = ep_plan["order"]
    shifts = ep_plan["shifts"]
    fams = ep_plan["families"]
    cleans = ep_plan["cleans"]
    agcs = ep_plan["agcs"]
    donors = ep_plan["donors"]
    seeds = ep_plan["seeds"]
    N = len(order)

    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    lg_all = ea_all = ed_all = gt_all = None

    for pos, idx_flat in enumerate(order):
        ki, pi = divmod(idx_flat, 4)
        k = tr_sd["keys"][ki]
        rec = tr_sd["recs"][ki]
        pol = d.POL[pi]
        dy, dx = shifts[pos]
        fam = d.FAMILIES[fams[pos]]
        is_cln = bool(cleans[pos])
        use_agc = bool(agcs[pos])
        d_ki = donors[pos]
        g = np.random.default_rng(seeds[pos])

        S = tr_sd["mats"][ki, pi].astype(np.complex128)
        donor_bg = d.donor_background(tr_sd["mats"][d_ki, pi].astype(np.complex128), tr_sd["recs"][d_ki], g) if d_ki >= 0 else None
        N_fld = d.field_noise(S, rec, fam, g, donor_bg, is_cln)
        theta = float(g.uniform(0.0, 2.0 * math.pi))
        maps = d.sample_map(rec, (dy, dx))
        amp_p = d.project(np.abs(S + np.exp(1j * theta) * N_fld), maps)
        y1 = encode_chip(amp_p, maps[2], fits[(k[2], k[3], pol)], m8, use_agc=use_agc)

        imgs[pos] = y1
        lbls[pos] = tr_sd["lbls"][ki]
        lg, ea, ed, gt = features_obs_only(y1, maps[2])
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


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA RTX 4060 required for Stage 2A-2!"

    script_path = Path(__file__).resolve()
    script_sha = d.sha(script_path)
    print("=" * 78)
    print(f"STAGE 2A-2: Pure-Source 7-Arm SARATR-X HiViT-B Training & Freeze")
    print(f"Device: {torch.cuda.get_device_name(0)} | seed={SEED} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # 1. Verify frozen Stage 2A-1 provenance & load frozen artifacts
    pre_2a1 = json.loads((STAGE2A1_DIR / "pre_run_hashes.json").read_text(encoding="utf-8"))
    for fname, exp_sha in pre_2a1.items():
        if fname == "STAGE_2_PROTOCOL.md":
            p = HERE / fname
        elif fname in ("stage2a1_data.py", "stage2a1_run.py"):
            p = HERE / fname
        elif fname in ("00b_stage0r_replication.py", "stage0r_replication_report.json"):
            p = d.OLD / fname
        else:
            continue
        assert d.sha(p) == exp_sha, f"Frozen Stage 2A-1 dependency changed: {p}"
    print("Verified all Stage 2A-1 frozen protocol/script/0R SHA-256 hashes.", flush=True)

    cloud_bank = FrozenCloudBank(STAGE2A1_DIR, device)
    m4_raw = json.loads((STAGE2A1_DIR / "m4_train_fits.json").read_text(encoding="utf-8"))
    fits = {}
    for k_str, vals in m4_raw.items():
        b_s, dep_s, pol_s = k_str.split("|")
        fits[(b_s, int(dep_s), pol_s)] = (float(vals[0]), float(vals[1]))
    old_0r = json.loads((d.OLD / "stage0r_replication_report.json").read_text(encoding="utf-8"))
    m8_pars = old_0r["part_0a_radiometry_and_geometry"]["encoding_models_heldout"]["M8_perchip_pq_power"]["params"]

    # 2. Rebuild exact Stage 0R/2A-1 master acquisition split & verify against master_acquisitions.json
    ms = d.base.build_master_split(np.random.default_rng(SEED))
    saved_splits = json.loads((STAGE2A1_DIR / "master_acquisitions.json").read_text(encoding="utf-8"))
    for sp in ("train", "val", "test"):
        got_s = [list(x) for x in sorted(ms[sp + "_acqs"])]
        assert got_s == saved_splits[sp], f"Master split mismatch on {sp}!"
    print("Verified exact bit-for-bit parity with Stage 2A-1 master_acquisitions.json (112/32/48).", flush=True)

    # Class index mapping (sorted folder order) + verify target_id mapping
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    assert len(cls_names) == 40
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}

    # 3. Preload all 19,584 pure-source chips into RAM (target_reads == 0)
    split_data = preload_source_all(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    # 4. Build shared validation & source-test panels + shared 12-epoch replay manifest
    val_panel = build_eval_panel(split_data["val"], fits, m8_pars, cloud_bank, seed_offset=20000, split_name="val")
    test_panel = build_eval_panel(split_data["test"], fits, m8_pars, cloud_bank, seed_offset=30000, split_name="test")
    epochs_plan, replay_sha = build_shared_replay_manifest(split_data["train"], OUT_DIR)

    # 5. Build bit-identical initial HiViT-B weights & exact W_proj
    W_proj = build_cell_to_token_projection()
    assert abs(float(W_proj[0].sum())) < 1e-6 and abs(float(W_proj[7 * 14 + 7].sum()) - 1.0) < 1e-5
    base_backbone = build_base_saratrx_hivit()
    init_weights_sha = hashlib.sha256(
        b"".join(v.detach().cpu().numpy().tobytes() for _, v in sorted(base_backbone.state_dict().items()))
    ).hexdigest()
    print(f"Initialized shared SARATR-X HiViT-B base weights sha256={init_weights_sha[:16]}...", flush=True)

    n_train = len(split_data["train"]["keys"]) * 4
    steps_per_ep = n_train // BATCH_SIZE + (1 if (n_train % BATCH_SIZE) >= 2 else 0)
    total_steps = EPOCHS * steps_per_ep
    warmup_steps = steps_per_ep

    arms_summary = {}

    # =========================================================================
    # PHASE 1: ARMS 0, 1, 2 (No complex noise / No cloud pooling)
    # =========================================================================
    for arm_name, mode in [("arm0_native_tif", "arm0"), ("arm1_m4_clean", "arm1"), ("arm2_enc_only", "arm2")]:
        ta = time.time()
        print(f"\n--- Training {arm_name} ({EPOCHS} epochs, pure source) ---", flush=True)
        torch.manual_seed(SEED)
        model = SIPCHiViT(base_backbone, use_cloud_pool=False, W_proj=W_proj).to(device)
        ema_model = copy.deepcopy(model).to(device)
        opt, sched = make_optimizer_and_sched(model, total_steps, warmup_steps)

        best_score = -1.0
        best_ep = 0
        ckpt_path = OUT_DIR / f"{arm_name}.pt"
        hist = []

        for ep_idx, ep_plan in enumerate(epochs_plan, start=1):
            imgs, lbls = materialize_epoch_arms012(split_data["train"], ep_plan, mode, fits, m8_pars)
            tr_loss = train_one_epoch(model, ema_model, opt, sched, imgs, lbls, None, device)
            va_cln = eval_model_on_pack(ema_model, val_panel["clean_imgs"], val_panel["labels"], None, device)
            va_cf = eval_model_on_pack(ema_model, val_panel["cf_imgs"], val_panel["labels"], None, device)
            va_obj = 0.5 * (va_cln + va_cf)
            hist.append({"epoch": ep_idx, "train_loss": round(tr_loss, 5), "val_clean": round(va_cln, 5), "val_cf": round(va_cf, 5), "val_obj": round(va_obj, 5)})
            if va_obj > best_score:
                best_score = va_obj
                best_ep = ep_idx
                torch.save({"state_dict": ema_model.state_dict(), "arm": arm_name, "use_cloud_pool": False, "epoch": ep_idx, "val_obj": va_obj}, ckpt_path)
            if ep_idx in (1, 4, 8, 12):
                print(f"  [{arm_name}] ep {ep_idx:2d}: loss={tr_loss:.4f} | val_clean={va_cln*100:.2f}% val_cf={va_cf*100:.2f}% obj={va_obj*100:.2f}% (best={best_score*100:.2f}% @ep{best_ep})", flush=True)

        # Evaluate frozen best checkpoint on pure source master_test
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        ema_model.load_state_dict(ck["state_dict"])
        te_cln = eval_model_on_pack(ema_model, test_panel["clean_imgs"], test_panel["labels"], None, device)
        te_cf = eval_model_on_pack(ema_model, test_panel["cf_imgs"], test_panel["labels"], None, device)
        arms_summary[arm_name] = {
            "cloud_head": None,
            "use_cloud_pool": False,
            "best_epoch": best_ep,
            "best_val_obj": round(best_score, 6),
            "source_test_clean_acc": round(te_cln, 6),
            "source_test_cf_acc": round(te_cf, 6),
            "source_test_mean_acc": round(0.5 * (te_cln + te_cf), 6),
            "alpha_rev": None,
            "alpha_tie": None,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": d.sha(ckpt_path),
            "elapsed_sec": round(time.time() - ta, 1),
            "history": hist,
        }
        print(f"  FROZEN {arm_name}: best@ep{best_ep} | src_test clean={te_cln*100:.2f}% cf={te_cf*100:.2f}% ({time.time()-ta:.1f}s)", flush=True)
        del model, ema_model, opt, sched
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: ARMS 3, 4, 5, 6 (Epoch-Synchronized BIT-IDENTICAL Pixels!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 2: Synchronized Bit-Identical Counterfactual Training for Arms 3, 4, 5, 6")
    print("=" * 78, flush=True)
    p2_specs = [
        ("arm3_coh_enc_gap", False, None),
        ("arm4_cloud_lg", True, "LG"),
        ("arm5_cloud_ed", True, "Ed"),
        ("arm6_full_sipc_ea", True, "Ea"),
    ]
    # Keep all 4 arm states on CPU RAM between epochs, swapping 1 arm onto RTX 4060 at a time
    arm_states = {}
    for arm_name, use_cp, head_k in p2_specs:
        torch.manual_seed(SEED)
        m = SIPCHiViT(base_backbone, use_cloud_pool=use_cp, W_proj=W_proj)
        em = copy.deepcopy(m)
        opt, sched = make_optimizer_and_sched(m, total_steps, warmup_steps)
        arm_states[arm_name] = {
            "use_cp": use_cp,
            "head_k": head_k,
            "model": m,
            "ema": em,
            "opt": opt,
            "sched": sched,
            "best_score": -1.0,
            "best_ep": 0,
            "ckpt_path": OUT_DIR / f"{arm_name}.pt",
            "hist": [],
        }

    def move_opt_to(opt, dev):
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(dev, non_blocking=True)

    epoch_pixel_hashes = {}
    t_p2 = time.time()
    for ep_idx, ep_plan in enumerate(epochs_plan, start=1):
        te0 = time.time()
        imgs_ep, lbls_ep, clouds_ep, pix_sha = materialize_epoch_arms3456(split_data["train"], ep_plan, fits, m8_pars, cloud_bank)
        epoch_pixel_hashes[str(ep_idx)] = pix_sha
        t_gen = time.time() - te0

        for arm_name, _, _ in p2_specs:
            st = arm_states[arm_name]
            m, em, opt, sched = st["model"], st["ema"], st["opt"], st["sched"]
            m.to(device)
            em.to(device)
            move_opt_to(opt, device)

            cp_tr = clouds_ep[st["head_k"]] if st["use_cp"] else None
            tr_loss = train_one_epoch(m, em, opt, sched, imgs_ep, lbls_ep, cp_tr, device)

            cp_vc = val_panel["clean_clouds"][st["head_k"]] if st["use_cp"] else None
            cp_vf = val_panel["cf_clouds"][st["head_k"]] if st["use_cp"] else None
            va_cln = eval_model_on_pack(em, val_panel["clean_imgs"], val_panel["labels"], cp_vc, device)
            va_cf = eval_model_on_pack(em, val_panel["cf_imgs"], val_panel["labels"], cp_vf, device)
            va_obj = 0.5 * (va_cln + va_cf)
            ar, at = em.alphas()

            st["hist"].append(
                {
                    "epoch": ep_idx,
                    "train_loss": round(tr_loss, 5),
                    "val_clean": round(va_cln, 5),
                    "val_cf": round(va_cf, 5),
                    "val_obj": round(va_obj, 5),
                    "alpha_rev": round(ar, 5) if ar is not None else None,
                    "alpha_tie": round(at, 5) if at is not None else None,
                }
            )
            if va_obj > st["best_score"]:
                st["best_score"] = va_obj
                st["best_ep"] = ep_idx
                torch.save(
                    {
                        "state_dict": {k: v.cpu() for k, v in em.state_dict().items()},
                        "arm": arm_name,
                        "use_cloud_pool": st["use_cp"],
                        "cloud_head": st["head_k"],
                        "epoch": ep_idx,
                        "val_obj": va_obj,
                        "alpha_rev": ar,
                        "alpha_tie": at,
                    },
                    st["ckpt_path"],
                )

            # Move back to CPU to keep VRAM clean
            m.cpu()
            em.cpu()
            move_opt_to(opt, torch.device("cpu"))
            torch.cuda.empty_cache()

        if ep_idx in (1, 3, 6, 9, 12):
            line = " | ".join(
                f"{nm.split('_')[0]}:{arm_states[nm]['hist'][-1]['val_obj']*100:.2f}%"
                + (f"(α={arm_states[nm]['hist'][-1]['alpha_rev']:.2f}/{arm_states[nm]['hist'][-1]['alpha_tie']:.2f})" if arm_states[nm]["use_cp"] else "")
                for nm, _, _ in p2_specs
            )
            print(f"  [Ep {ep_idx:2d}/{EPOCHS}] gen={t_gen:.1f}s tot={time.time()-te0:.1f}s | {line}", flush=True)

    # Evaluate frozen Phase-2 checkpoints on pure source master_test
    print("\n--- Pure-Source master_test Evaluation (Arms 3..6, target_reads=0) ---", flush=True)
    for arm_name, use_cp, head_k in p2_specs:
        st = arm_states[arm_name]
        ck = torch.load(st["ckpt_path"], map_location=device, weights_only=False)
        em = SIPCHiViT(base_backbone, use_cloud_pool=use_cp, W_proj=W_proj).to(device)
        em.load_state_dict(ck["state_dict"])
        cp_tc = test_panel["clean_clouds"][head_k] if use_cp else None
        cp_tf = test_panel["cf_clouds"][head_k] if use_cp else None
        te_cln = eval_model_on_pack(em, test_panel["clean_imgs"], test_panel["labels"], cp_tc, device)
        te_cf = eval_model_on_pack(em, test_panel["cf_imgs"], test_panel["labels"], cp_tf, device)
        ar, at = em.alphas()
        arms_summary[arm_name] = {
            "cloud_head": head_k,
            "use_cloud_pool": use_cp,
            "best_epoch": st["best_ep"],
            "best_val_obj": round(st["best_score"], 6),
            "source_test_clean_acc": round(te_cln, 6),
            "source_test_cf_acc": round(te_cf, 6),
            "source_test_mean_acc": round(0.5 * (te_cln + te_cf), 6),
            "alpha_rev": round(ar, 5) if ar is not None else None,
            "alpha_tie": round(at, 5) if at is not None else None,
            "checkpoint_path": str(st["ckpt_path"]),
            "checkpoint_sha256": d.sha(st["ckpt_path"]),
            "history": st["hist"],
        }
        print(
            f"  FROZEN {arm_name:20s}: best@ep{st['best_ep']:2d} | src_test clean={te_cln*100:.2f}% cf={te_cf*100:.2f}% "
            f"| α_rev={ar} α_tie={at}",
            flush=True,
        )
        del em
        torch.cuda.empty_cache()

    # Final hard provenance assertion
    assert d.base.AUDIT.target_reads == 0, f"PROTOCOL VIOLATION: target_reads={d.base.AUDIT.target_reads}"

    manifest = {
        "meta": {
            "stage": "Stage 2A-2 — Pure-Source 7-Arm SARATR-X HiViT-B Training & Freeze",
            "protocol_file": str(HERE / "STAGE_2_PROTOCOL.md"),
            "protocol_sha256": d.sha(HERE / "STAGE_2_PROTOCOL.md"),
            "script_path": str(script_path),
            "script_sha256": script_sha,
            "stage2a1_dir": str(STAGE2A1_DIR),
            "stage2a1_head_hashes": cloud_bank.verified_hashes,
            "pretrain_ckpt": str(PRETRAIN_600),
            "init_weights_sha256": init_weights_sha,
            "replay_manifest_path": str(OUT_DIR / "replay_manifest.json"),
            "replay_manifest_sha256": replay_sha,
            "epoch_pixel_hashes_arms3456": epoch_pixel_hashes,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr_backbone": LR_BACKBONE,
            "wd_backbone": WD_BACKBONE,
            "lr_pool_scalars": LR_POOL,
            "ema_decay": EMA_DECAY,
            "b_ext_fixed": 0.0,
            "shift_range_px": [-SHIFT_RANGE, SHIFT_RANGE],
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
        "cls_names": cls_names,
        "provenance_and_access_audit": d.base.AUDIT.summary(),
        "arms": arms_summary,
    }
    (OUT_DIR / "source_read_paths.txt").write_text("\n".join(sorted(d.base.AUDIT.unique_paths)), encoding="utf-8")
    d.save_json(OUT_DIR / "stage2a2_freeze_manifest.json", manifest)

    print("\n" + "=" * 78)
    print(f"STAGE 2A-2 COMPLETE & PERMANENTLY FROZEN in {(time.time()-t_start)/60:.1f} min!")
    print(f"  source_reads={d.base.AUDIT.source_reads}, target_reads={d.base.AUDIT.target_reads}")
    print(f"  Manifest -> {OUT_DIR / 'stage2a2_freeze_manifest.json'}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
