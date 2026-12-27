#!/usr/bin/env python3
"""
Stage 2D Pure-Source Oracle-Reversal Causal Gate (target_reads == 0, ZERO backbone retraining).

Directly tests the theoretical bridge between local brightness-order reversal (f_rev)
and classifier vehicle-type evidence on held-out pure-source counterfactuals:
  - Panel A (Standard Stage 2C D_mix: 1/3 directional, 1/3 diffuse, 1/3 real_bg)
  - Panel B (Hard Localized Directional Clutter Stress: drops Flat Top-1 into 45%-65% range)

On IDENTICAL perturbed chips, IDENTICAL frozen classifiers (C3_native_sipc_ea & S1_strong_sipc_ea),
and IDENTICAL shared p_tie map, compares reversal-rate inputs:
  1. Pure_GAP        : dp_rev = 0, dp_tie = 0 (reference)
  2. Flat_rev        : dp_rev = 0, shared p_tie
  3. Oracle_rev      : exact ground-truth per-cell f_rev from (y0, y1)
  4. Rot90_Oracle    : +-90 deg rotated f_rev (exact multiset, TV, entropy, radial profile & ridge coherence)
  5. RingPerm_Oracle : concentric Chebyshev-ring derangement of f_rev (exact multiset, TV & radial profile)
  6. Pred_2C_Ea / Ed : frozen Stage 2C 16-col native CloudHeads (at val-locked beta & TV-matched beta)
  7. Pred_2A1_Ea / Ed: frozen Stage 2A-1 CloudHeads (which passed both directional & diffuse gates)

Plus an anti-false-negative Frozen-Feature Linear-Head Probe (zero backbone update) on Panel B
comparing Oracle vs Rot90 vs Flat pooling when the final linear head is adapted to strong TV.

All strength scalars (beta) are locked strictly on master_val (32 acqs) before one-shot evaluation
on master_test (48 acqs). Hard assertion: total_target_reads == 0 throughout.
"""

import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

OUT_DIR = Path(__file__).resolve().parent
STAGE2_DIR = OUT_DIR.parent
STAGE2A1_DIR = STAGE2_DIR / "stage2a1_20261127_confirmed"
STAGE2C_DIR = STAGE2_DIR / "stage2c_native_bridge_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")

sys.path.insert(0, str(STAGE2C_DIR))
sys.path.insert(0, str(STAGE2_DIR))
sys.path.insert(0, str(SARATRX_ROOT))

import stage2a1_data as d  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402

SEED = 20261127
N_BOOT = 2000
VALID_FULL = np.ones((128, 128), dtype=bool)
YY, XX = np.mgrid[0:128, 0:128].astype(np.float32)

BETA_GRID = [0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0]


# =============================================================================
# CONCENTRIC RING DERANGEMENT & EXACT +-90 DEG ROTATION CONTROLS
# =============================================================================
def build_chebyshev_rings():
    """Exact concentric Chebyshev rings on 8x8 cell grid (sizes: 4, 12, 20, 28)."""
    rings = {}
    for r in range(8):
        for c in range(8):
            rad = max(abs(r - 3.5), abs(c - 3.5))
            rings.setdefault(rad, []).append(r * 8 + c)
    return [np.array(rings[k], dtype=np.int64) for k in sorted(rings.keys())]


RINGS_8x8 = build_chebyshev_rings()
assert [len(rg) for rg in RINGS_8x8] == [4, 12, 20, 28]


def make_displaced_controls(f_rev: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Given f_rev of shape (N, 64), produce:
      1. rot90: exact +90 or -90 deg rotation per chip (preserves multiset, radial profile, AND ridge geometry)
      2. ring_perm: exact concentric-ring derangement per chip (zero fixed points, exact radial profile & multiset)
    """
    rng = np.random.default_rng(seed)
    N = f_rev.shape[0]
    rot = np.empty_like(f_rev)
    rperm = np.empty_like(f_rev)

    for i in range(N):
        g = f_rev[i].reshape(8, 8)
        k_rot = 1 if (rng.random() < 0.5) else 3
        gr = np.rot90(g, k=k_rot).reshape(64)
        rot[i] = gr

        rp = np.empty(64, dtype=f_rev.dtype)
        for rg in RINGS_8x8:
            # Guaranteed derangement within ring: shift by random offset in [1, len-1] on shuffled ring order
            # Even cleaner: cyclic shift of ring indices ordered by perimeter angle -> zero fixed points!
            L = len(rg)
            shift = int(rng.integers(1, L))
            rp[rg] = f_rev[i, np.roll(rg, shift)]
        rperm[i] = rp

        # Mathematical conservation assertions on first 32 chips
        if i < 32:
            np.testing.assert_array_equal(np.sort(f_rev[i]), np.sort(rot[i]))
            np.testing.assert_array_equal(np.sort(f_rev[i]), np.sort(rperm[i]))
            for rg in RINGS_8x8:
                assert abs(float(f_rev[i, rg].mean() - rot[i, rg].mean())) < 1e-6
                assert abs(float(f_rev[i, rg].mean() - rperm[i, rg].mean())) < 1e-6
    return rot, rperm


# =============================================================================
# PANEL B: HARD LOCALIZED DIRECTIONAL CLUTTER STRESS GENERATOR (PURE SOURCE)
# =============================================================================
def native_hard_localized_directional(
    y0_u8: np.ndarray,
    rng: np.random.Generator,
    use_agc: bool,
    gamma_inv: float = 0.88,
) -> np.ndarray:
    """
    Pure-source hard localized directional interference (strong off-center ridges + sidelobe bands)
    targeting Flat Top-1 accuracy ~45%-65% (matching real Factory/Urban clutter severity)
    with strong spatial non-uniformity of true local brightness-order reversals f_rev.
    """
    A = np.power(np.maximum(y0_u8.astype(np.float64) / 255.0, 0.0), 1.0 / gamma_inv)
    phi_s = rng.uniform(0.0, 2.0 * math.pi, size=(128, 128))
    S = A * np.exp(1j * phi_s)
    scale = max(float(np.percentile(A, 95)), 0.05)

    # Mild diffuse floor
    sig = float(np.exp(rng.uniform(math.log(0.05), math.log(0.22)))) * scale
    N = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) * (sig / math.sqrt(2.0))

    # 1 or 2 dominant side-entering strong directional clutter bands / sidelobe walls
    # Concentrated on ONE side / half-plane so true f_rev is strongly localized (not uniform!)
    main_side = int(rng.integers(4))
    n_ridges = int(rng.integers(2, 5))
    for j in range(n_ridges):
        side = main_side if (j < n_ridges - 1 or rng.random() < 0.75) else (main_side ^ 1)
        u, v = (XX, YY) if side < 2 else (YY, XX)
        u0 = float(rng.uniform(1.0, 14.0)) if side % 2 == 0 else float(rng.uniform(114.0, 127.0))
        v0 = float(rng.uniform(16.0, 112.0))
        w = float(rng.uniform(5.0, 13.0))
        decay = float(rng.uniform(22.0, 58.0))
        freq = float(rng.uniform(0.25, 1.15))
        amp_src = float(np.exp(rng.uniform(math.log(1.60), math.log(4.80)))) * scale
        # Strong localized clutter envelope (sinc sidelobe + Gaussian ridge)
        env_v = (0.65 * np.exp(-0.5 * ((v - v0) / w) ** 2) + 0.35 * np.abs(np.sinc((v - v0) / (0.8 * w)))) * np.exp(
            -0.5 * ((v - v0) / (2.5 * w)) ** 2
        )
        # Spatial texture inside ridge so it induces dense local brightness-order reversals
        tex = 0.6 + 0.4 * (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) / math.sqrt(2.0)
        phase = float(rng.uniform(0.0, 2.0 * math.pi)) + freq * (u - u0)
        N = N + amp_src * env_v * tex * np.exp(1j * phase) / np.sqrt(1.0 + np.abs(u - u0) / decay)

    # Optional localized bright corner/edge building-wall blob covering ~25-40% of chip
    if rng.random() < 0.70:
        ang = rng.uniform(0.0, 2.0 * math.pi)
        dist = rng.uniform(26.0, 48.0)
        cy = 63.5 + dist * math.sin(ang)
        cx = 63.5 + dist * math.cos(ang)
        sy = rng.uniform(14.0, 28.0)
        sx = rng.uniform(14.0, 28.0)
        blob = np.exp(-0.5 * (((YY - cy) / sy) ** 2 + ((XX - cx) / sx) ** 2))
        amp_b = float(np.exp(rng.uniform(math.log(1.40), math.log(4.20)))) * scale
        N = N + amp_b * blob * (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) / math.sqrt(2.0)

    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    I_amp = np.abs(S + np.exp(1j * theta) * N)

    if use_agc:
        q_pct = float(rng.uniform(98.5, 99.95))
        g_enc = float(rng.uniform(0.75, 1.05))
        den = max(float(np.percentile(I_amp, q_pct)), 1e-6)
        y1 = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), g_enc)), 0, 255).astype(np.uint8)
    else:
        y1 = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), gamma_inv)), 0, 255).astype(np.uint8)
    return y1


def build_panel_with_oracle(
    pack: dict,
    panel_type: str,
    bank_2c: s2a2.FrozenCloudBank,
    bank_2a1: s2a2.FrozenCloudBank,
    seed_off: int,
    max_keys: int = 0,
):
    """
    Build pure-source counterfactual panel with:
      - Exact ground-truth cellwise f_rev_oracle & f_tie_oracle from (y0, y1)
      - Displaced controls Rot90 & RingPerm of f_rev_oracle
      - Frozen Stage 2C (16-col) & Stage 2A-1 CloudHead predictions (Ea, Ed, LG)
    """
    rng = np.random.default_rng(SEED + seed_off)
    n_k_all = len(pack["keys"])
    if max_keys > 0 and max_keys < n_k_all:
        sel_k = np.sort(rng.choice(n_k_all, size=max_keys, replace=False))
    else:
        sel_k = np.arange(n_k_all)
    n_k = len(sel_k)
    N = n_k * 4

    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    acqs = []
    fams_out = np.empty(N, dtype=np.int64)
    f_rev_oracle = np.empty((N, 64), dtype=np.float32)
    f_tie_oracle = np.empty((N, 64), dtype=np.float32)

    usable_d = [i for i in range(n_k_all) if pack["usable_donor"][i]]
    all_acqs = [k[1:] for k in pack["keys"]]
    fams_k = np.resize(np.arange(3), n_k)
    rng.shuffle(fams_k)

    lg_all = ea_all = ed_all = gt_all = None
    pos = 0
    for idx_pos, ki in enumerate(sel_k):
        k = pack["keys"][ki]
        acq_str = "|".join(map(str, k[1:]))
        f_id = int(fams_k[idx_pos]) if panel_type == "panel_a_std" else 1  # directional
        fam = d.FAMILIES[f_id]
        use_agc = bool(rng.random() < 0.50)
        d_ki = -1
        if panel_type == "panel_a_std" and fam == "real_bg":
            while True:
                cand = usable_d[int(rng.integers(len(usable_d)))]
                if all_acqs[cand] != all_acqs[ki]:
                    d_ki = cand
                    break

        for pi in range(4):
            y0 = pack["tifs"][ki, pi]
            if panel_type == "panel_a_std":
                y1 = s2c.native_coherent_perturb(
                    y0,
                    fam,
                    rng,
                    pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
                    pack["boxes"][d_ki] if d_ki >= 0 else None,
                    False,  # 100% perturbed so every chip tests interference
                    use_agc,
                )
            else:
                y1 = native_hard_localized_directional(y0, rng, use_agc)

            imgs[pos] = y1
            lbls[pos] = pack["lbls"][ki]
            acqs.append(acq_str)
            fams_out[pos] = f_id

            # Exact ground-truth cellwise 3-state outcome from (y0, y1) + obs-only features
            lg, ea, ed, gt, labels_3s, _ = d.features(y0, y1, VALID_FULL)
            f_rev_oracle[pos] = labels_3s[:, 1].astype(np.float32)
            f_tie_oracle[pos] = labels_3s[:, 2].astype(np.float32)

            if lg_all is None:
                lg_all = np.empty((N, *lg.shape), dtype=np.float32)
                ea_all = np.empty((N, *ea.shape), dtype=np.float32)
                ed_all = np.empty((N, *ed.shape), dtype=np.float32)
                gt_all = np.empty((N, *gt.shape), dtype=np.float32)
            lg_all[pos] = lg
            ea_all[pos] = ea
            ed_all[pos] = ed
            gt_all[pos] = gt
            pos += 1

    cl_2c = bank_2c.infer_batch_chips(lg_all, ea_all, ed_all, gt_all)
    cl_2a1 = bank_2a1.infer_batch_chips(lg_all, ea_all, ed_all, gt_all)
    rot90_rev, rperm_rev = make_displaced_controls(f_rev_oracle, SEED + seed_off + 999)

    return {
        "imgs": imgs,
        "lbls": lbls,
        "acqs": np.array(acqs),
        "fams": fams_out,
        "f_rev_oracle": f_rev_oracle,
        "f_tie_oracle": f_tie_oracle,
        "rot90_rev": rot90_rev,
        "rperm_rev": rperm_rev,
        "cl_2c": cl_2c,
        "cl_2a1": cl_2a1,
        "shared_p_tie": cl_2c["Ea"][:, :, 1].astype(np.float32),
    }


# =============================================================================
# FLEXIBLE FORWARD ENGINE: EXACT SHARED p_tie, ARBITRARY beta_rev, ATTN+POOL vs POOL-ONLY
# =============================================================================
@torch.no_grad()
def forward_with_rev_map(
    model: s2c.SIPCHiViT_v2C,
    imgs: np.ndarray,
    rev_map: np.ndarray,
    shared_tie: np.ndarray,
    beta_rev: float,
    use_attn_bias: bool,
    use_tie: bool,
    device: torch.device,
    bp_mask_224=None,
):
    """
    Run frozen SIPCHiViT_v2C with:
      - rev_map: (N, 64) float32 (scaled by beta_rev)
      - shared_tie: (N, 64) float32 (fixed at 1.0x trained a_tie if use_tie else 0)
      - use_attn_bias: if False, injects bias ONLY at final pooling (blocks[24..29] untouched!)
    Returns: logits (N, 40) float32, mean_tv_pool float, mean_entropy_pool float
    """
    model.eval()
    bb = model.backbone
    main_start = len(bb.blocks) - bb.num_main_blocks
    a_ra = float(F.softplus(model.u_rev_attn).item()) * beta_rev if use_attn_bias else 0.0
    a_ta = float(F.softplus(model.u_tie_attn).item()) if (use_attn_bias and use_tie) else 0.0
    a_rp = float(F.softplus(model.u_rev_pool).item()) * beta_rev
    a_tp = float(F.softplus(model.u_tie_pool).item()) if use_tie else 0.0

    N = len(imgs)
    logits_all = np.empty((N, 40), dtype=np.float32)
    tv_sum = 0.0
    ent_sum = 0.0

    for s in range(0, N, 128):
        e = min(N, s + 128)
        x_224 = s2c.prep_batch_x224(imgs[s:e], device, bp_mask_224)
        rv = torch.from_numpy(rev_map[s:e]).to(device, non_blocking=True).float()
        tv = torch.from_numpy(shared_tie[s:e]).to(device, non_blocking=True).float()
        cp = torch.stack([rv, tv], dim=-1)  # (B, 64, 2)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            dp_rev, dp_tie = model._centered_cloud(cp)
            x = bb.patch_embed(x_224)
            for blk in bb.blocks[: -bb.num_main_blocks]:
                x = blk(x)
            x = x[..., 0, 0, :]
            if bb.ape:
                x = x + bb.absolute_pos_embed
            x = bb.pos_drop(x)

            key_bias = (-a_ra * dp_rev - a_ta * dp_tie).unsqueeze(1).unsqueeze(2)
            for bi in range(main_start, len(bb.blocks)):
                blk = bb.blocks[bi]
                if use_attn_bias and bi >= model.attn_start_block:
                    x = model._forward_block_with_key_bias(blk, x, key_bias)
                else:
                    x = blk(x, None, None)

            log_w = -a_rp * dp_rev - a_tp * dp_tie
            w = torch.softmax(log_w, dim=1)
            h = torch.sum(x * w.to(x.dtype).unsqueeze(-1), dim=1)
            lg = bb.head(bb.fc_norm(h))

        logits_all[s:e] = lg.float().cpu().numpy()
        # Exact TV vs flat 1/196 & Shannon entropy
        w_f = w.float()
        tv_sum += float((0.5 * (w_f - 1.0 / 196.0).abs().sum(dim=1)).sum().item())
        ent_sum += float((-(w_f * torch.log(w_f.clamp_min(1e-12))).sum(dim=1)).sum().item())

    return logits_all, tv_sum / N, ent_sum / N


@torch.no_grad()
def extract_pre24_and_final_tokens(model: s2c.SIPCHiViT_v2C, imgs: np.ndarray, device: torch.device, bp_mask_224=None):
    """
    Extract BOTH:
      - x_pre24: tokens immediately before blocks[24] (100% invariant to cloud/beta -> 4x faster exact attn_and_pool!)
      - x_final: tokens after blocks[29] with flat attention (exact pool_only!)
    """
    model.eval()
    bb = model.backbone
    main_start = len(bb.blocks) - bb.num_main_blocks
    dim = int(bb.fc_norm.normalized_shape[0])
    N = len(imgs)
    pre24 = np.empty((N, 196, dim), dtype=np.float16)
    final = np.empty((N, 196, dim), dtype=np.float16)
    for s in range(0, N, 128):
        e = min(N, s + 128)
        x_224 = s2c.prep_batch_x224(imgs[s:e], device, bp_mask_224)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            x = bb.patch_embed(x_224)
            for blk in bb.blocks[: -bb.num_main_blocks]:
                x = blk(x)
            x = x[..., 0, 0, :]
            if bb.ape:
                x = x + bb.absolute_pos_embed
            x = bb.pos_drop(x)
            for bi in range(main_start, model.attn_start_block):
                x = bb.blocks[bi](x, None, None)
            pre24[s:e] = x.half().cpu().numpy()
            for bi in range(model.attn_start_block, len(bb.blocks)):
                x = bb.blocks[bi](x, None, None)
            final[s:e] = x.half().cpu().numpy()
    return pre24, final


@torch.no_grad()
def forward_from_pre24_attn_and_pool(
    model: s2c.SIPCHiViT_v2C,
    pre24_fp16: np.ndarray,
    rev_map: np.ndarray,
    shared_tie: np.ndarray,
    beta_rev: float,
    use_tie: bool,
    device: torch.device,
):
    """Exact blocks[24..29] Key-Attention + Final Pooling starting from cached pre-24 tokens."""
    model.eval()
    bb = model.backbone
    a_ra = float(F.softplus(model.u_rev_attn).item()) * beta_rev
    a_ta = float(F.softplus(model.u_tie_attn).item()) if use_tie else 0.0
    a_rp = float(F.softplus(model.u_rev_pool).item()) * beta_rev
    a_tp = float(F.softplus(model.u_tie_pool).item()) if use_tie else 0.0
    N = len(pre24_fp16)
    logits_all = np.empty((N, 40), dtype=np.float32)
    tv_sum = 0.0
    tv_rev_sum = 0.0
    ent_sum = 0.0
    for s in range(0, N, 256):
        e = min(N, s + 256)
        x = torch.from_numpy(pre24_fp16[s:e]).to(device, non_blocking=True)
        rv = torch.from_numpy(rev_map[s:e]).to(device, non_blocking=True).float()
        tv = torch.from_numpy(shared_tie[s:e]).to(device, non_blocking=True).float()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            dp_rev, dp_tie = model._centered_cloud(torch.stack([rv, tv], dim=-1))
            key_bias = (-a_ra * dp_rev - a_ta * dp_tie).unsqueeze(1).unsqueeze(2)
            x_cur = x.to(torch.bfloat16)
            for bi in range(model.attn_start_block, len(bb.blocks)):
                x_cur = model._forward_block_with_key_bias(bb.blocks[bi], x_cur, key_bias)
            log_w = -a_rp * dp_rev - a_tp * dp_tie
            w = torch.softmax(log_w, dim=1)
            h = torch.sum(x_cur * w.to(x_cur.dtype).unsqueeze(-1), dim=1)
            lg = bb.head(bb.fc_norm(h))
        logits_all[s:e] = lg.float().cpu().numpy()
        w_f = w.float()
        w_r = torch.softmax(-a_rp * dp_rev, dim=1).float()
        tv_sum += float((0.5 * (w_f - 1.0 / 196.0).abs().sum(dim=1)).sum().item())
        tv_rev_sum += float((0.5 * (w_r - 1.0 / 196.0).abs().sum(dim=1)).sum().item())
        ent_sum += float((-(w_f * torch.log(w_f.clamp_min(1e-12))).sum(dim=1)).sum().item())
    return logits_all, tv_sum / N, tv_rev_sum / N, ent_sum / N


def pool_tokens_with_rev(
    model: s2c.SIPCHiViT_v2C,
    toks_fp16: np.ndarray,
    rev_map: np.ndarray,
    shared_tie: np.ndarray,
    beta_rev: float,
    use_tie: bool,
    device: torch.device,
):
    """Exact fast pool-only forward from pre-extracted final tokens."""
    bb = model.backbone
    dim = int(bb.fc_norm.normalized_shape[0])
    a_rp = float(F.softplus(model.u_rev_pool).item()) * beta_rev
    a_tp = float(F.softplus(model.u_tie_pool).item()) if use_tie else 0.0
    N = len(toks_fp16)
    logits_all = np.empty((N, 40), dtype=np.float32)
    pooled_all = np.empty((N, dim), dtype=np.float32)
    tv_sum = 0.0
    tv_rev_sum = 0.0
    ent_sum = 0.0
    with torch.no_grad():
        for s in range(0, N, 256):
            e = min(N, s + 256)
            x = torch.from_numpy(toks_fp16[s:e]).to(device).float()
            rv = torch.from_numpy(rev_map[s:e]).to(device).float()
            tv = torch.from_numpy(shared_tie[s:e]).to(device).float()
            dp_rev, dp_tie = model._centered_cloud(torch.stack([rv, tv], dim=-1))
            log_w = -a_rp * dp_rev - a_tp * dp_tie
            w = torch.softmax(log_w, dim=1)
            w_r = torch.softmax(-a_rp * dp_rev, dim=1)
            h = torch.sum(x * w.unsqueeze(-1), dim=1)
            h_n = bb.fc_norm(h)
            pooled_all[s:e] = h_n.cpu().numpy()
            logits_all[s:e] = bb.head(h_n).cpu().numpy()
            tv_sum += float((0.5 * (w - 1.0 / 196.0).abs().sum(dim=1)).sum().item())
            tv_rev_sum += float((0.5 * (w_r - 1.0 / 196.0).abs().sum(dim=1)).sum().item())
            ent_sum += float((-(w * torch.log(w.clamp_min(1e-12))).sum(dim=1)).sum().item())
    return logits_all, pooled_all, tv_sum / N, tv_rev_sum / N, ent_sum / N


def compute_tv_only(model: s2c.SIPCHiViT_v2C, rev_map: np.ndarray, shared_tie: np.ndarray, beta_rev: float, device: torch.device) -> float:
    a_rp = float(F.softplus(model.u_rev_pool).item()) * beta_rev
    a_tp = float(F.softplus(model.u_tie_pool).item())
    with torch.no_grad():
        rv = torch.from_numpy(rev_map).to(device).float()
        tv = torch.from_numpy(shared_tie).to(device).float()
        dp_rev, dp_tie = model._centered_cloud(torch.stack([rv, tv], dim=-1))
        w = torch.softmax(-a_rp * dp_rev - a_tp * dp_tie, dim=1)
        return float((0.5 * (w - 1.0 / 196.0).abs().sum(dim=1)).mean().item())


def find_tv_matched_beta(model, rev_map, shared_tie, target_tv: float, device: torch.device) -> float:
    """Binary search beta_rev on master_val to match mean TV(w_pred, Flat) == target_tv."""
    lo, hi = 0.0, 200.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        tv = compute_tv_only(model, rev_map, shared_tie, mid, device)
        if tv < target_tv:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


# =============================================================================
# METRICS: TOP-1, MARGIN (logit_y - max_{c!=y} logit_c), ACQ-GROUPED BOOTSTRAP
# =============================================================================
def score_logits(logits: np.ndarray, lbls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    preds = logits.argmax(axis=1)
    correct = (preds == lbls).astype(np.float64)
    idx = np.arange(len(lbls))
    true_l = logits[idx, lbls]
    masked = logits.copy()
    masked[idx, lbls] = -1e9
    max_other = masked.max(axis=1)
    margin = (true_l - max_other).astype(np.float64)
    return correct, margin


def paired_acq_bootstrap(vals_a: np.ndarray, vals_b: np.ndarray, acqs: np.ndarray, seed: int = SEED) -> dict:
    diff = vals_a - vals_b
    uniq = np.unique(acqs)
    g_sum = np.array([diff[acqs == u].sum() for u in uniq], dtype=np.float64)
    g_cnt = np.array([(acqs == u).sum() for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
    b_vals = g_sum[draws].sum(axis=1) / np.maximum(g_cnt[draws].sum(axis=1), 1.0)
    lo, hi = np.percentile(b_vals, [2.5, 97.5])
    return {
        "diff": round(float(diff.mean()), 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "n_acq_groups": int(len(uniq)),
    }


def paired_contrast_full(logits_a: np.ndarray, logits_b: np.ndarray, lbls: np.ndarray, acqs: np.ndarray, seed: int = SEED) -> dict:
    ca, ma = score_logits(logits_a, lbls)
    cb, mb = score_logits(logits_b, lbls)
    acc_bt = paired_acq_bootstrap(ca, cb, acqs, seed)
    mar_bt = paired_acq_bootstrap(ma, mb, acqs, seed + 1)
    n10 = int(((ca == 1) & (cb == 0)).sum())
    n01 = int(((ca == 0) & (cb == 1)).sum())
    pval = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {
        "top1_a": round(float(ca.mean()), 6),
        "top1_b": round(float(cb.mean()), 6),
        "acc_diff": acc_bt,
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p": pval,
        "margin_a": round(float(ma.mean()), 6),
        "margin_b": round(float(mb.mean()), 6),
        "margin_diff": mar_bt,
    }


# =============================================================================
# ANTI-FALSE-NEGATIVE FROZEN-FEATURE LINEAR PROBE (ZERO BACKBONE RETRAINING)
# =============================================================================
def fit_linear_head_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, device: torch.device, seed: int = SEED) -> np.ndarray:
    """Fit a fast L2-regularized linear classifier on frozen pooled features (zero backbone update)."""
    torch.manual_seed(seed)
    head = nn.Linear(X_tr.shape[1], 40).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
    X_t = torch.from_numpy(X_tr).to(device)
    y_t = torch.from_numpy(y_tr).to(device)
    N = len(y_tr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(30):
        perm = torch.randperm(N, generator=gen)
        for s in range(0, N, 256):
            ix = perm[s : s + 256]
            loss = F.cross_entropy(head(X_t[ix]), y_t[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        return head(torch.from_numpy(X_te).to(device)).cpu().numpy()


# =============================================================================
# PUBLICATION FIGURE
# =============================================================================
def make_stage2d_figure(report: dict, out_path: Path):
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5), dpi=180)
    fig.subplots_adjust(wspace=0.28, top=0.83, bottom=0.22, left=0.05, right=0.985)
    fig.suptitle(
        "Stage 2D Pure-Source Oracle-Reversal Causal Gate (4,896 Held-Out Chips, 48 Acqs, target_reads = 0)",
        fontsize=12.0,
        fontweight="bold",
        y=0.95,
    )

    # Panel A: Panel B (Hard Localized Clutter) Top-1 across Arms for C3 & S1 (Attn+Pool & Pool-Only)
    ax = axes[0]
    arm_keys = ["Flat_rev", "Oracle_rev", "Rot90_Oracle", "RingPerm_Oracle", "Pred_2C_Ea_val", "Pred_2A1_Ea_val"]
    arm_lbls = ["Flat\n(dp_rev=0)", "Oracle\nTrue f_rev", "Rot90\nDisplaced", "RingPerm\nDisplaced", "Pred 2C\nEa (val)", "Pred 2A-1\nEa (val)"]
    x = np.arange(len(arm_keys))
    w = 0.20
    configs = [
        ("C3_native_sipc_ea", "attn_and_pool", "C3 Attn+Pool", "#1d3557"),
        ("C3_native_sipc_ea", "pool_only", "C3 Pool-Only", "#457b9d"),
        ("S1_strong_sipc_ea", "attn_and_pool", "S1 Attn+Pool", "#e76f51"),
        ("S1_strong_sipc_ea", "pool_only", "S1 Pool-Only", "#f4a261"),
    ]
    for ci, (mname, mode, lbl, col) in enumerate(configs):
        vals = [report["results"]["panel_b_hard_dir"][mname][mode]["arms"][ak]["top1"] * 100 for ak in arm_keys]
        ax.bar(x + (ci - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_lbls, fontsize=7.6)
    ax.set_ylabel("Held-Out Top-1 Accuracy (%)")
    ax.set_title("A. Panel B (Hard Localized Clutter): Top-1 by Reversal Map")
    ax.legend(loc="lower right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Paired Oracle - Rot90 Top-1 Diff (pp) with 95% Acq-Bootstrap CI across Panel A & B
    ax = axes[1]
    rows = []
    for pname, plbl in [("panel_a_std", "Panel A (Std)"), ("panel_b_hard_dir", "Panel B (Hard)")]:
        for mname, mlbl in [("C3_native_sipc_ea", "C3"), ("S1_strong_sipc_ea", "S1")]:
            for mode, mdl in [("attn_and_pool", "Attn+Pool"), ("pool_only", "Pool-Only")]:
                c = report["results"][pname][mname][mode]["contrasts"]["Oracle_minus_Rot90"]["acc_diff"]
                rows.append((f"{plbl}\n{mlbl} {mdl}", c["diff"] * 100, c["ci95_lo"] * 100, c["ci95_hi"] * 100))
    # Add linear probe rows
    for mname, mlbl in [("C3_native_sipc_ea", "C3"), ("S1_strong_sipc_ea", "S1")]:
        c = report["linear_head_probe_panel_b"][mname]["Oracle_minus_Rot90"]["acc_diff"]
        rows.append((f"Panel B Probe\n{mlbl} LinHead", c["diff"] * 100, c["ci95_lo"] * 100, c["ci95_hi"] * 100))

    y_pos = np.arange(len(rows))
    diffs = [r[1] for r in rows]
    err_lo = [r[1] - r[2] for r in rows]
    err_hi = [r[3] - r[1] for r in rows]
    cols = ["#2a9d8f" if r[2] > 0 else ("#e63946" if r[3] < 0 else "#457b9d") for r in rows]
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    ax.errorbar(diffs, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#111111", ecolor="#333333", elinewidth=1.5, capsize=3.5, zorder=5)
    ax.scatter(diffs, y_pos, c=cols, s=48, zorder=6)
    for yi, (lbl, df, lo, hi) in enumerate(rows):
        ax.text(hi + 0.12, yi, f"{df:+.2f}pp", va="center", fontsize=7.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlabel("Paired ΔTop-1: Oracle − Rot90 (pp, 95% Acq CI)")
    ax.set_title("B. Primary Causal Contrast: Oracle − Rot90 (Top-1)")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Paired Margin Diff (logit_y - max_{c!=y} logit_c) for Oracle - Rot90 & Pred_Ea - Flat_rev
    ax = axes[2]
    m_rows = []
    for pname, plbl in [("panel_a_std", "Panel A"), ("panel_b_hard_dir", "Panel B")]:
        for mname, mlbl in [("C3_native_sipc_ea", "C3"), ("S1_strong_sipc_ea", "S1")]:
            for mode, mdl in [("attn_and_pool", "A+P"), ("pool_only", "Pool")]:
                c1 = report["results"][pname][mname][mode]["contrasts"]["Oracle_minus_Rot90"]["margin_diff"]
                c2 = report["results"][pname][mname][mode]["contrasts"]["Pred2C_Ea_val_minus_Flat"]["margin_diff"]
                m_rows.append((f"{plbl} {mlbl} {mdl}", c1, c2))
    y_m = np.arange(len(m_rows))
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    d1 = [r[1]["diff"] for r in m_rows]
    e1 = [[r[1]["diff"] - r[1]["ci95_lo"] for r in m_rows], [r[1]["ci95_hi"] - r[1]["diff"] for r in m_rows]]
    d2 = [r[2]["diff"] for r in m_rows]
    e2 = [[r[2]["diff"] - r[2]["ci95_lo"] for r in m_rows], [r[2]["ci95_hi"] - r[2]["diff"] for r in m_rows]]
    ax.errorbar(d1, y_m - 0.16, xerr=e1, fmt="o", color="#2a9d8f", label="Oracle − Rot90", capsize=3, elinewidth=1.4)
    ax.errorbar(d2, y_m + 0.16, xerr=e2, fmt="s", color="#e76f51", label="Pred 2C Ea − Flat", capsize=3, elinewidth=1.4)
    ax.set_yticks(y_m)
    ax.set_yticklabels([r[0] for r in m_rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Paired ΔMargin: logit_y − max_{c≠y} logit_c (95% CI)")
    ax.set_title("C. Continuous Score Margin Gain (Oracle vs Predicted)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 2D figure -> {out_path}", flush=True)


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    script_sha = d.sha(Path(__file__).resolve())
    print("=" * 78)
    print("STAGE 2D: PURE-SOURCE ORACLE-REVERSAL CAUSAL GATE (target_reads == 0)")
    print(f"Device: {torch.cuda.get_device_name(0)} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # 1. Load pure-source master split & preload native TIFFs
    ms = d.base.build_master_split(np.random.default_rng(SEED))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    tif_splits = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    # 2. Load frozen CloudHead banks (Stage 2C native 16-col & Stage 2A-1 confirmed)
    bank_2c = s2a2.FrozenCloudBank(STAGE2C_DIR / "native_cloud_heads", device)
    bank_2a1 = s2a2.FrozenCloudBank(STAGE2A1_DIR, device)

    # 3. Build Panel A (Standard Stage 2C D_mix) & Panel B (Hard Localized Directional Stress)
    print("\n--- Building Pure-Source Panels with Exact Ground-Truth Oracle f_rev ---", flush=True)
    panels = {}
    for pname, s_val, s_tst in [("panel_a_std", 91000, 92000), ("panel_b_hard_dir", 93000, 94000)]:
        tp = time.time()
        val_p = build_panel_with_oracle(tif_splits["val"], pname, bank_2c, bank_2a1, s_val)
        tst_p = build_panel_with_oracle(tif_splits["test"], pname, bank_2c, bank_2a1, s_tst)
        panels[pname] = {"val": val_p, "test": tst_p}
        print(
            f"  {pname:18s}: val N={len(val_p['lbls'])} (mean_f_rev={val_p['f_rev_oracle'].mean():.4f}, chip_std={val_p['f_rev_oracle'].std(1).mean():.4f}) | "
            f"test N={len(tst_p['lbls'])} (mean_f_rev={tst_p['f_rev_oracle'].mean():.4f}, chip_std={tst_p['f_rev_oracle'].std(1).mean():.4f}) ({time.time()-tp:.1f}s)",
            flush=True,
        )
    assert d.base.AUDIT.target_reads == 0

    # 4. Load frozen Stage 2C models (C3 raw 8-bit & S1 FreqPrep)
    W_proj = s2a2.build_cell_to_token_projection()
    base_bb = s2a2.build_base_saratrx_hivit()
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)

    models_loaded = {}
    ckpt_hashes = {}
    for mname in ("C3_native_sipc_ea", "S1_strong_sipc_ea"):
        ck_p = STAGE2C_DIR / f"{mname}.pt"
        ckpt_hashes[mname] = d.sha(ck_p)
        ck = torch.load(ck_p, map_location=device, weights_only=False)
        m = s2c.SIPCHiViT_v2C(base_bb, use_cloud=True, W_proj=W_proj).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models_loaded[mname] = (m, bp_mask_224 if ck["freq_prep"] else None, ck["alphas"])
        print(f"  Loaded frozen {mname:18s} | alphas={ck['alphas']} | sha={ckpt_hashes[mname][:12]}...", flush=True)

    # 5. Evaluate BOTH Panels × BOTH Models × BOTH Modes (Attn+Pool & Pool-Only)
    all_results = {}
    for pname in ("panel_a_std", "panel_b_hard_dir"):
        val_p = panels[pname]["val"]
        tst_p = panels[pname]["test"]
        z_val = np.zeros_like(val_p["f_rev_oracle"])
        z_tst = np.zeros_like(tst_p["f_rev_oracle"])
        all_results[pname] = {}

        print("\n" + "=" * 78)
        print(f"EVALUATING {pname.upper()} (Locking beta strictly on master_val -> Evaluating on master_test)")
        print("=" * 78, flush=True)

        for mname, (m, bp, _) in models_loaded.items():
            all_results[pname][mname] = {}
            # Pre-extract pre-24 & final tokens ONCE per (panel, model) -> 4x faster exact eval!
            val_pre24, val_toks = extract_pre24_and_final_tokens(m, val_p["imgs"], device, bp)
            tst_pre24, tst_toks = extract_pre24_and_final_tokens(m, tst_p["imgs"], device, bp)

            for mode in ("attn_and_pool", "pool_only"):
                use_attn = (mode == "attn_and_pool")
                t_m = time.time()

                # Helper for val/test forward
                def run_fwd(pack, pre24, toks, rmap, beta, use_tie=True):
                    if use_attn:
                        return forward_from_pre24_attn_and_pool(m, pre24, rmap, pack["shared_p_tie"], beta, use_tie, device)
                    else:
                        lg, _, tv, tvr, ent = pool_tokens_with_rev(m, toks, rmap, pack["shared_p_tie"], beta, use_tie, device)
                        return lg, tv, tvr, ent

                # A. Lock beta_oracle* on master_val ONLY (maximize Top-1, tie-break by mean margin)
                val_curve_oracle = []
                best_o = (-1.0, -1e9, 1.0, 0.0)
                for b in BETA_GRID:
                    lg_v, tv_v, _, _ = run_fwd(val_p, val_pre24, val_toks, val_p["f_rev_oracle"], b, True)
                    c_v, m_v = score_logits(lg_v, val_p["lbls"])
                    acc_v, mar_v = float(c_v.mean()), float(m_v.mean())
                    val_curve_oracle.append({"beta": b, "val_top1": round(acc_v, 6), "val_margin": round(mar_v, 6), "val_tv": round(tv_v, 5)})
                    if (acc_v > best_o[0] + 1e-9) or (abs(acc_v - best_o[0]) <= 1e-9 and mar_v > best_o[1]):
                        best_o = (acc_v, mar_v, b, tv_v)
                beta_oracle_star = best_o[2]
                tv_oracle_val = best_o[3]

                # B. Lock beta_pred_2c* and beta_pred_2a1* on master_val ONLY
                def select_beta_pred(rmap_val):
                    best_p = (-1.0, -1e9, 1.0, 0.0)
                    for b in BETA_GRID:
                        lg_v, tv_v, _, _ = run_fwd(val_p, val_pre24, val_toks, rmap_val, b, True)
                        c_v, m_v = score_logits(lg_v, val_p["lbls"])
                        acc_v, mar_v = float(c_v.mean()), float(m_v.mean())
                        if (acc_v > best_p[0] + 1e-9) or (abs(acc_v - best_p[0]) <= 1e-9 and mar_v > best_p[1]):
                            best_p = (acc_v, mar_v, b, tv_v)
                    return best_p[2], best_p[3]

                beta_2c_val, _ = select_beta_pred(val_p["cl_2c"]["Ea"][:, :, 0].astype(np.float32))
                beta_2a1_val, _ = select_beta_pred(val_p["cl_2a1"]["Ea"][:, :, 0].astype(np.float32))
                # Also compute TV-matched beta on master_val so Pred matches Oracle's exact mean TV!
                beta_2c_tvm = find_tv_matched_beta(m, val_p["cl_2c"]["Ea"][:, :, 0].astype(np.float32), val_p["shared_p_tie"], tv_oracle_val, device)
                beta_2a1_tvm = find_tv_matched_beta(m, val_p["cl_2a1"]["Ea"][:, :, 0].astype(np.float32), val_p["shared_p_tie"], tv_oracle_val, device)

                # C. One-Shot Evaluation on master_test (4,896 chips, 48 acqs)
                arm_defs = [
                    ("Pure_GAP", z_tst, 0.0, False),
                    ("Flat_rev", z_tst, 0.0, True),
                    ("Oracle_rev", tst_p["f_rev_oracle"], beta_oracle_star, True),
                    ("Rot90_Oracle", tst_p["rot90_rev"], beta_oracle_star, True),
                    ("RingPerm_Oracle", tst_p["rperm_rev"], beta_oracle_star, True),
                    ("Pred_2C_Ea_val", tst_p["cl_2c"]["Ea"][:, :, 0].astype(np.float32), beta_2c_val, True),
                    ("Pred_2C_Ed_val", tst_p["cl_2c"]["Ed"][:, :, 0].astype(np.float32), beta_2c_val, True),
                    ("Pred_2C_Ea_tvm", tst_p["cl_2c"]["Ea"][:, :, 0].astype(np.float32), beta_2c_tvm, True),
                    ("Pred_2A1_Ea_val", tst_p["cl_2a1"]["Ea"][:, :, 0].astype(np.float32), beta_2a1_val, True),
                    ("Pred_2A1_Ed_val", tst_p["cl_2a1"]["Ed"][:, :, 0].astype(np.float32), beta_2a1_val, True),
                    ("Pred_2A1_Ea_tvm", tst_p["cl_2a1"]["Ea"][:, :, 0].astype(np.float32), beta_2a1_tvm, True),
                ]
                arm_logits = {}
                arm_stats = {}
                for aname, rmap, b_use, u_tie in arm_defs:
                    lg_t, tv_t, tvr_t, ent_t = run_fwd(tst_p, tst_pre24, tst_toks, rmap, b_use, u_tie)
                    arm_logits[aname] = lg_t
                    ct, mt = score_logits(lg_t, tst_p["lbls"])
                    arm_stats[aname] = {
                        "beta_used": float(b_use),
                        "top1": round(float(ct.mean()), 6),
                        "mean_margin": round(float(mt.mean()), 6),
                        "mean_tv_pool": round(tv_t, 5),
                        "mean_tv_rev_only": round(tvr_t, 5),
                        "mean_entropy_pool": round(ent_t, 5),
                    }

                # Assert exact pure-rev TV parity for Rot90 (rotational symmetry of W_proj!)
                assert abs(arm_stats["Oracle_rev"]["mean_tv_rev_only"] - arm_stats["Rot90_Oracle"]["mean_tv_rev_only"]) < 1e-4
                assert abs(arm_stats["Oracle_rev"]["mean_tv_pool"] - arm_stats["Rot90_Oracle"]["mean_tv_pool"]) < 0.015

                # Paired contrasts on all master_test chips
                c_map = {
                    "Oracle_minus_Rot90": paired_contrast_full(arm_logits["Oracle_rev"], arm_logits["Rot90_Oracle"], tst_p["lbls"], tst_p["acqs"], SEED + 11),
                    "Oracle_minus_RingPerm": paired_contrast_full(arm_logits["Oracle_rev"], arm_logits["RingPerm_Oracle"], tst_p["lbls"], tst_p["acqs"], SEED + 12),
                    "Oracle_minus_Flat": paired_contrast_full(arm_logits["Oracle_rev"], arm_logits["Flat_rev"], tst_p["lbls"], tst_p["acqs"], SEED + 13),
                    "Pred2C_Ea_val_minus_Flat": paired_contrast_full(arm_logits["Pred_2C_Ea_val"], arm_logits["Flat_rev"], tst_p["lbls"], tst_p["acqs"], SEED + 14),
                    "Pred2C_Ea_val_minus_Ed_val": paired_contrast_full(arm_logits["Pred_2C_Ea_val"], arm_logits["Pred_2C_Ed_val"], tst_p["lbls"], tst_p["acqs"], SEED + 15),
                    "Pred2C_Ea_tvm_minus_Flat": paired_contrast_full(arm_logits["Pred_2C_Ea_tvm"], arm_logits["Flat_rev"], tst_p["lbls"], tst_p["acqs"], SEED + 16),
                    "Pred2A1_Ea_val_minus_Flat": paired_contrast_full(arm_logits["Pred_2A1_Ea_val"], arm_logits["Flat_rev"], tst_p["lbls"], tst_p["acqs"], SEED + 17),
                    "Pred2A1_Ea_val_minus_Ed_val": paired_contrast_full(arm_logits["Pred_2A1_Ea_val"], arm_logits["Pred_2A1_Ed_val"], tst_p["lbls"], tst_p["acqs"], SEED + 18),
                    "Pred2A1_Ea_tvm_minus_Flat": paired_contrast_full(arm_logits["Pred_2A1_Ea_tvm"], arm_logits["Flat_rev"], tst_p["lbls"], tst_p["acqs"], SEED + 19),
                }

                # Per-family breakdown on Panel A
                by_fam = {}
                if pname == "panel_a_std":
                    for fid, fname in enumerate(d.FAMILIES):
                        mf = tst_p["fams"] == fid
                        by_fam[fname] = {
                            "n": int(mf.sum()),
                            "Oracle_minus_Rot90": paired_contrast_full(arm_logits["Oracle_rev"][mf], arm_logits["Rot90_Oracle"][mf], tst_p["lbls"][mf], tst_p["acqs"][mf], SEED + 20 + fid),
                            "Oracle_minus_Flat": paired_contrast_full(arm_logits["Oracle_rev"][mf], arm_logits["Flat_rev"][mf], tst_p["lbls"][mf], tst_p["acqs"][mf], SEED + 30 + fid),
                            "Pred2A1_Ea_minus_Ed": paired_contrast_full(arm_logits["Pred_2A1_Ea_val"][mf], arm_logits["Pred_2A1_Ed_val"][mf], tst_p["lbls"][mf], tst_p["acqs"][mf], SEED + 40 + fid),
                        }

                all_results[pname][mname][mode] = {
                    "locked_betas": {
                        "beta_oracle_val": beta_oracle_star,
                        "beta_2c_val": beta_2c_val,
                        "beta_2c_tv_matched": beta_2c_tvm,
                        "beta_2a1_val": beta_2a1_val,
                        "beta_2a1_tv_matched": beta_2a1_tvm,
                    },
                    "val_beta_curve_oracle": val_curve_oracle,
                    "arms": arm_stats,
                    "contrasts": c_map,
                    "by_family": by_fam,
                }

                co = c_map["Oracle_minus_Rot90"]
                cf = c_map["Oracle_minus_Flat"]
                cp2c = c_map["Pred2C_Ea_val_minus_Flat"]
                cp2a1 = c_map["Pred2A1_Ea_val_minus_Flat"]
                print(
                    f"  [{mname[:2]} {mode:13s} ({time.time()-t_m:4.1f}s)] β*={beta_oracle_star:4.1f} (TV={arm_stats['Oracle_rev']['mean_tv_pool']:.3f}) | "
                    f"Flat={arm_stats['Flat_rev']['top1']*100:5.2f}% Oracle={arm_stats['Oracle_rev']['top1']*100:5.2f}% Rot90={arm_stats['Rot90_Oracle']['top1']*100:5.2f}% Ring={arm_stats['RingPerm_Oracle']['top1']*100:5.2f}%\n"
                    f"      Oracle-Rot90: {co['acc_diff']['diff']*100:+5.2f}pp [{co['acc_diff']['ci95_lo']*100:+5.2f},{co['acc_diff']['ci95_hi']*100:+5.2f}] | ΔMar={co['margin_diff']['diff']:+.4f} [{co['margin_diff']['ci95_lo']:+.4f},{co['margin_diff']['ci95_hi']:+.4f}]\n"
                    f"      Oracle-Flat : {cf['acc_diff']['diff']*100:+5.2f}pp [{cf['acc_diff']['ci95_lo']*100:+5.2f},{cf['acc_diff']['ci95_hi']*100:+5.2f}] | ΔMar={cf['margin_diff']['diff']:+.4f} | "
                    f"Pred2C-Flat={cp2c['acc_diff']['diff']*100:+5.2f}pp (ΔMar={cp2c['margin_diff']['diff']:+.4f}) | Pred2A1-Flat={cp2a1['acc_diff']['diff']*100:+5.2f}pp (ΔMar={cp2a1['margin_diff']['diff']:+.4f})",
                    flush=True,
                )

    # 6. Anti-False-Negative Sanity Check: Frozen-Feature Linear Head Probe on Panel B (ZERO Backbone Update!)
    print("\n" + "=" * 78)
    print("ANTI-FALSE-NEGATIVE SANITY CHECK: Frozen-Feature Linear Head Probe (Panel B, Zero Backbone Update)")
    print("=" * 78, flush=True)
    tr_b = build_panel_with_oracle(tif_splits["train"], "panel_b_hard_dir", bank_2c, bank_2a1, 95000, max_keys=1200)
    tst_b = panels["panel_b_hard_dir"]["test"]
    probe_res = {}
    for mname, (m, bp, _) in models_loaded.items():
        b_use = all_results["panel_b_hard_dir"][mname]["pool_only"]["locked_betas"]["beta_oracle_val"]
        # Ensure meaningful TV >= 0.15 for the adapted head probe so we genuinely test strong reweighting!
        b_probe = max(b_use, 5.0)
        _, toks_tr = extract_pre24_and_final_tokens(m, tr_b["imgs"], device, bp)
        _, toks_te = extract_pre24_and_final_tokens(m, tst_b["imgs"], device, bp)

        probe_logits = {}
        probe_tvs = {}
        for aname, r_tr, r_te, b_cur in [
            ("Flat_rev", np.zeros_like(tr_b["f_rev_oracle"]), np.zeros_like(tst_b["f_rev_oracle"]), 0.0),
            ("Oracle_rev", tr_b["f_rev_oracle"], tst_b["f_rev_oracle"], b_probe),
            ("Rot90_Oracle", tr_b["rot90_rev"], tst_b["rot90_rev"], b_probe),
            ("Pred_2C_Ea", tr_b["cl_2c"]["Ea"][:, :, 0].astype(np.float32), tst_b["cl_2c"]["Ea"][:, :, 0].astype(np.float32), b_probe),
        ]:
            _, X_tr, _, _, _ = pool_tokens_with_rev(m, toks_tr, r_tr, tr_b["shared_p_tie"], b_cur, True, device)
            _, X_te, tv_te, _, _ = pool_tokens_with_rev(m, toks_te, r_te, tst_b["shared_p_tie"], b_cur, True, device)
            probe_logits[aname] = fit_linear_head_probe(X_tr, tr_b["lbls"], X_te, device, SEED)
            probe_tvs[aname] = round(tv_te, 5)

        c_or = paired_contrast_full(probe_logits["Oracle_rev"], probe_logits["Rot90_Oracle"], tst_b["lbls"], tst_b["acqs"], SEED + 61)
        c_of = paired_contrast_full(probe_logits["Oracle_rev"], probe_logits["Flat_rev"], tst_b["lbls"], tst_b["acqs"], SEED + 62)
        c_pf = paired_contrast_full(probe_logits["Pred_2C_Ea"], probe_logits["Flat_rev"], tst_b["lbls"], tst_b["acqs"], SEED + 63)
        probe_res[mname] = {
            "beta_probe": float(b_probe),
            "tv_by_arm": probe_tvs,
            "Oracle_minus_Rot90": c_or,
            "Oracle_minus_Flat": c_of,
            "Pred2C_Ea_minus_Flat": c_pf,
        }
        print(
            f"  [LinProbe {mname[:2]} β={b_probe:.1f} TV_O={probe_tvs['Oracle_rev']:.3f}] "
            f"Flat={c_of['top1_b']*100:5.2f}% Oracle={c_or['top1_a']*100:5.2f}% Rot90={c_or['top1_b']*100:5.2f}% Pred2C={c_pf['top1_a']*100:5.2f}% | "
            f"Oracle-Rot90={c_or['acc_diff']['diff']*100:+5.2f}pp [{c_or['acc_diff']['ci95_lo']*100:+5.2f},{c_or['acc_diff']['ci95_hi']*100:+5.2f}] "
            f"(ΔMar={c_or['margin_diff']['diff']:+.4f} [{c_or['margin_diff']['ci95_lo']:+.4f},{c_or['margin_diff']['ci95_hi']:+.4f}])",
            flush=True,
        )

    assert d.base.AUDIT.target_reads == 0, "Target read leaked!"

    report = {
        "meta": {
            "stage": "Stage 2D — Pure-Source Oracle-Reversal Causal Gate",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "seed": SEED,
            "beta_grid": BETA_GRID,
            "frozen_ckpt_hashes": ckpt_hashes,
            "stage2a1_head_hashes": bank_2a1.verified_hashes,
            "stage2c_head_hashes": bank_2c.verified_hashes,
            "source_access_audit": d.base.AUDIT.summary(),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "panel_diagnostics": {
            pname: {
                "val_n": int(len(panels[pname]["val"]["lbls"])),
                "test_n": int(len(panels[pname]["test"]["lbls"])),
                "test_mean_f_rev_oracle": round(float(panels[pname]["test"]["f_rev_oracle"].mean()), 5),
                "test_within_chip_std_f_rev_oracle": round(float(panels[pname]["test"]["f_rev_oracle"].std(1).mean()), 5),
                "test_mean_pred2c_ea_rev": round(float(panels[pname]["test"]["cl_2c"]["Ea"][:, :, 0].mean()), 5),
                "test_within_chip_std_pred2c_ea_rev": round(float(panels[pname]["test"]["cl_2c"]["Ea"][:, :, 0].std(1).mean()), 5),
                "test_corr_oracle_vs_pred2c_ea": round(
                    float(
                        np.corrcoef(
                            panels[pname]["test"]["f_rev_oracle"].ravel(),
                            panels[pname]["test"]["cl_2c"]["Ea"][:, :, 0].astype(np.float64).ravel(),
                        )[0, 1]
                    ),
                    5,
                ),
                "test_corr_oracle_vs_pred2a1_ea": round(
                    float(
                        np.corrcoef(
                            panels[pname]["test"]["f_rev_oracle"].ravel(),
                            panels[pname]["test"]["cl_2a1"]["Ea"][:, :, 0].astype(np.float64).ravel(),
                        )[0, 1]
                    ),
                    5,
                ),
            }
            for pname in ("panel_a_std", "panel_b_hard_dir")
        },
        "results": all_results,
        "linear_head_probe_panel_b": probe_res,
    }

    json_p = OUT_DIR / "stage2d_oracle_gate_report.json"
    d.save_json(json_p, report)
    make_stage2d_figure(report, OUT_DIR / "fig_stage2d_oracle_gate.png")

    print("\n" + "=" * 78)
    print(f"STAGE 2D ORACLE GATE COMPLETE in {(time.time()-t0)/60:.1f} min! (target_reads={d.base.AUDIT.target_reads})")
    print(f"Report -> {json_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
