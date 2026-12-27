#!/usr/bin/env python3
"""
Stage 4A: Connecting the Full Original Architecture (Head -> Middle):
          Frozen Lean R4 Emergent-Attention Localization + Same-Size Dynamic-Window M1_MLP_v2.

Directly answers the core scientific question (R4_SIPC_RESEARCH_DIRECTION.md & 2026-11-28 review):
  On the EXACT same single 8-bit chip, the EXACT same frozen Lean R4 backbone
  (`bridge_old98_s327632934_last.pth`, encoder.* ONLY — zero ASC, zero CFARMaskHead, zero old98),
  and the EXACT same frozen M1_MLP_v2 cloud head (SHA-256 verified):
    When M1's 96x96 interior + 16px exterior window moves from the fixed chip center (63.5, 63.5)
    to the vehicle peak located by R4's own blk24 emergent self-attention (and R4's down-weighted
    14x14 token projection W_proj(dy, dx) moves identically with it!), does Dynamic-Window M1
    simultaneously beat:
      1. Lean R4 itself (pure FreqPrep(0.02-0.30) + HiViT-B + GAP, ~41%)
      2. Fixed-Window M1_Ea (centered at chip center (63.5, 63.5))
      3. Equal-Strength Displaced Risk-Map Control inside the SAME dynamic window (Dyn_M1_Rot90)
         AND Random-Shifted Exterior Border Control inside the SAME dynamic window (Dyn_M1_Ed_rand)?

Strict Protocol Discipline:
  - Phase 0 (Pre-flight Geometry Unit Tests): Verifies bit-exact zero-shift parity with s2a2 W_proj,
    exact co-moving impulse tracking (M1 shifted cell AND R4 projected token land on original impulse
    pixel across 12 random (dy, dx) shifts!), exact constant-invariance / zero-mean centering for
    arbitrary (dy, dx), and exact multiset/ring conservation of Dyn_Rot90!
  - Phase 1 (100% Pure Source, HARD ASSERT: total_target_reads == 0):
    * Locks ONE shared (attn_start*, a_rev_attn*, a_rev_pool*) strictly on pure-source master_val
      equal-weight (Clean + Panel A + Panel B + Off-Center ±16px Panel B), with a_tie = 0 so Lean R4
      is the exact a_rev = 0 anchor. Panel C remains 100% SEALED OUT of scale selection!
    * Evaluates all arms on pure-source master_test Panels Clean / A / B (0px, ±12px, ±20px shifts!)
      and 100% unseen Panel C (0px, ±16px shifts!) to pre-verify eccentricity dependence BEFORE
      touching any target file.
  - Phase 2 (Frozen Re-Evaluation on Previously Evaluated EOC_scene Benchmark — ZERO training/tuning):
    * Evaluates ALL arms on ALL 77,791 real target chips (Factory 31,843 / Urban 41,901 / Woodland 4,047)
      AND the exact 12,047-chip R4/Stage 2C parity subset (4,000 F / 4,000 U / 4,047 W).
    * Pre-declared mechanistic stratification (reviewer's exact prediction):
      (a) By true GT eccentricity d_gt (<6, 6-14, >=14 px; XML used ONLY for post-hoc stratification!)
      (b) By box-free R4-predicted shift d_r4 (<6, 6-14, >=14 px)
      (c) Joint Eccentricity x Exterior Anisotropy (Off-Center + High Structured Clutter vs Centered + Low)
      (d) Real-target ±20 px off-center shift stress test (3,600 chips: 1,200/scene)
      (e) Per-layer Attention TV vs Pool TV + Anti-Shortcut Background-Graying (3,600 chips)

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage4a_lean_r4_dynamic_m1_20261128\
"""

import glob
import hashlib
import json
import math
import os
import sys
import time
import types
import warnings
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

OUT_DIR = Path(__file__).resolve().parent
STAGE2_DIR = OUT_DIR.parent
STAGE2C_DIR = STAGE2_DIR / "stage2c_native_bridge_20261127"
STAGE2D_DIR = STAGE2_DIR / "stage2d_oracle_reversal_gate_20261127"
STAGE2E_DIR = STAGE2_DIR / "stage2e_cloudhead_v2_20261127"
STAGE2F_DIR = STAGE2_DIR / "stage2f_universal_beta_and_target_20261127"
STAGE3A_DIR = STAGE2_DIR / "stage3a_cotrain_3seed_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")
R4_CKPT = Path(r"F:\sar_working\NEW_WORK_EVIDENCE_20261102\bridge_old98_s327632934_last.pth")
R4_EXPECTED_SHA = "9184a3a37a91b06e87f1111243c822be647a4e07a79756f93363bfb640842f53"

for _p in (STAGE3A_DIR, STAGE2F_DIR, STAGE2E_DIR, STAGE2D_DIR, STAGE2C_DIR, STAGE2_DIR, SARATRX_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stage2a1_data as d  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2d_oracle_reversal_gate as s2d  # noqa: E402
import stage2e_cloudhead_v2 as s2e  # noqa: E402
import stage2f_universal_beta_and_target as s2f  # noqa: E402
import stage3a_cotrain_3seed as s3a  # noqa: E402

SEED = 20261128
MAX_SHIFT = 22  # Guarantees >= 6 valid rows/cols in every 12x12 cell even at extreme +-22px shift!
RAND_SHIFTS = np.array([2, 3, 4, 5, 6], dtype=np.int64)
VALID_FULL = np.ones((128, 128), dtype=bool)
N_BOOT = 2000

# Pure-source Phase-1 lock grid (swept strictly on master_val Clean / A / B / B_offcenter)
GRID_ATTN_START = [10, 24]
GRID_A_REV_ATTN = [0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0]
GRID_A_REV_POOL = [0.0, 2.0, 4.0, 6.0, 8.0, 11.2, 15.0]

ARMS_ORDER = [
    "Lean_R4",
    "R4_Fixed_M1_LG",
    "R4_Fixed_M1_Ea",
    "R4_Dyn_M1_LG",
    "R4_Dyn_M1_Ed_rand",
    "R4_Dyn_M1_Rot90",
    "R4_Dyn_M1_Ea",
]


# =============================================================================
# TIMM SHIM + EXACT FROZEN LEAN R4 LOADER (ZERO ASC / CFAR / old98)
# =============================================================================
def ensure_timm():
    try:
        import timm.models.layers  # noqa: F401
        return
    except Exception:
        pass
    timm = types.ModuleType("timm")
    models = types.ModuleType("timm.models")
    layers = types.ModuleType("timm.models.layers")

    class DropPath(nn.Module):
        def __init__(self, drop_prob=0.0):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            return x

    class Mlp(nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
            super().__init__()
            out_features = out_features or in_features
            hidden_features = hidden_features or in_features
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

    layers.DropPath = DropPath
    layers.Mlp = Mlp
    layers.to_2tuple = lambda x: tuple(x) if isinstance(x, (tuple, list)) else (x, x)
    layers.trunc_normal_ = lambda tensor, mean=0.0, std=1.0, a=-2.0, b=2.0: tensor.normal_(mean, std)
    models.layers = layers
    timm.models = models
    timm.models.layers = layers
    sys.modules["timm"] = timm
    sys.modules["timm.models"] = models
    sys.modules["timm.models.layers"] = layers


def build_sorted_to_tid(ms: dict, cls_names: list) -> np.ndarray:
    """Exact bijection sorted_class_idx -> XML (target_id - 1) using source train XMLs ONLY (target_reads=0!)."""
    by_cls = {}
    for r in ms["tif_records"]:
        if r["cls"] not in by_cls:
            by_cls[r["cls"]] = r["xml_path"]
    sorted_to_tid = np.full(len(cls_names), -1, dtype=np.int64)
    for si, cn in enumerate(cls_names):
        xp = by_cls[cn]
        tid = int(ET.parse(xp).getroot().find("object").find("target_id").text) - 1
        sorted_to_tid[si] = tid
    assert (sorted_to_tid >= 0).all() and len(set(sorted_to_tid.tolist())) == len(cls_names)
    return sorted_to_tid


def load_frozen_lean_r4(device: torch.device) -> tuple[nn.Module, str]:
    """Load ONLY encoder.* weights (strict=True) from frozen R4 B2 checkpoint (no ASC, no CFAR, no old98)."""
    ensure_timm()
    r4_sha = d.sha(R4_CKPT)
    assert r4_sha == R4_EXPECTED_SHA, f"R4 checkpoint hash mismatch: {r4_sha}"
    from model.HiVit import HiViT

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
    m.head = nn.Sequential(nn.BatchNorm1d(m.head.in_features, affine=False, eps=1e-6), m.head)
    sd = torch.load(R4_CKPT, map_location="cpu", weights_only=False)
    enc_sd = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
    missing, unexpected = m.load_state_dict(enc_sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"R4 key mismatch: {missing}, {unexpected}"
    return m.eval().to(device), r4_sha


# =============================================================================
# EXACT CO-MOVING DYNAMIC-WINDOW PROJECTION W_proj(dy, dx) & VECTORIZED CENTERING
# =============================================================================
_WPROJ_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def build_shifted_cell_to_token_projection(dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact fractional area-overlap matrix W_proj(dy, dx) of shape (196, 64) mapping M1's 8x8 cells
    (each 12x12 px inside dynamic window [16+dy:112+dy, 16+dx:112+dx]) directly onto Lean R4's
    original unshifted 14x14 token grid covering [0, 128) x [0, 128).

    Returns:
      W      : (196, 64) float32, where W[t, c] = area(token_t ∩ cell_c) / area(token_t)
      M_int  : (196,) float32, where M_int[t] = sum_c W[t, c] in [0, 1]
    """
    key = (int(dy), int(dx))
    if key in _WPROJ_CACHE:
        return _WPROJ_CACHE[key]

    cell_id = np.full((128, 128), -1, dtype=np.int32)
    for r in range(8):
        y0 = 16 + dy + r * 12
        y1 = y0 + 12
        cy0, cy1 = max(0, y0), min(128, y1)
        if cy0 >= cy1:
            continue
        for c in range(8):
            x0 = 16 + dx + c * 12
            x1 = x0 + 12
            cx0, cx1 = max(0, x0), min(128, x1)
            if cx0 >= cx1:
                continue
            cell_id[cy0:cy1, cx0:cx1] = r * 8 + c

    # Upsample to 224x224 via exact nearest-neighbor parity with s2a2.build_cell_to_token_projection()
    ys = np.minimum(127, (np.arange(224) * 128) // 224)
    xs = np.minimum(127, (np.arange(224) * 128) // 224)
    cid_224 = cell_id[ys[:, None], xs[None, :]]  # (224, 224)

    W = np.zeros((196, 64), dtype=np.float32)
    for tr in range(14):
        for tc in range(14):
            blk = cid_224[tr * 16 : (tr + 1) * 16, tc * 16 : (tc + 1) * 16].ravel()
            valid_c = blk[blk >= 0]
            if valid_c.size > 0:
                cnt = np.bincount(valid_c, minlength=64)
                W[tr * 14 + tc] = cnt.astype(np.float32) / 256.0
    m_int = W.sum(axis=1).astype(np.float32)
    _WPROJ_CACHE[key] = (W, m_int)
    return W, m_int


def project_and_center_rev_maps(rev_64: np.ndarray, dy_arr: np.ndarray, dx_arr: np.ndarray) -> np.ndarray:
    """
    Projects per-chip 8x8 risk map rev_64 (N, 64) through each chip's exact co-moving W_proj(dy, dx)
    onto R4's 14x14 token grid, using exact interior-normalized zero-mean centering:
      p_norm(t) = (W @ rev_64)[t] / max(M_int(t), eps)   for M_int(t) > 0
      mu_rev    = sum_t (M_int(t) * p_norm(t)) / sum_t M_int(t)
      dp_rev(t) = M_int(t) * (p_norm(t) - mu_rev)
    Guarantees:
      1. Constant rev_64 -> dp_rev(t) == 0.0 identically everywhere (zero boundary artifact!)
      2. sum_t dp_rev(t) == 0.0 identically for ANY shift (dy, dx)!
      3. Strictly outside dynamic window (M_int(t) == 0) -> dp_rev(t) == 0.0 identically!
    """
    N = len(rev_64)
    dp_out = np.empty((N, 196), dtype=np.float32)
    for i in range(N):
        W, m_int = build_shifted_cell_to_token_projection(int(dy_arr[i]), int(dx_arr[i]))
        raw_tok = W @ rev_64[i].astype(np.float32)  # (196,) = M_int * p_norm
        m_sum = float(m_int.sum())
        if m_sum <= 1e-6:
            dp_out[i] = 0.0
            continue
        # Notice: M_int * p_norm == raw_tok identically!
        # So sum_t(M_int * p_norm) / sum_t(M_int) = raw_tok.sum() / m_sum,
        # and M_int * (p_norm - mu) = raw_tok - m_int * mu !!
        mu = float(raw_tok.sum()) / m_sum
        dp_out[i] = raw_tok - m_int * mu
    return dp_out


def shift_chip_for_dynamic_window(img_u8: np.ndarray, dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Shifts img_u8 so that original point (63.5 + dy, 63.5 + dx) lands at canonical center (63.5, 63.5),
    returning (shifted_u8, valid_bool_mask). Note: moving target by (-dy, -dx) aligns it to center!
    """
    y_sh = s2a2.shift_u8_zero_fill(img_u8, -int(dy), -int(dx))
    v_sh = s2a2.shift_u8_zero_fill(np.ones((128, 128), dtype=np.uint8), -int(dy), -int(dx)).astype(bool)
    return y_sh, v_sh


def run_dynamic_window_unit_tests():
    """
    Mandatory Reviewer Verification BEFORE any data/target reads:
      1. Zero-shift W_proj(0,0) matches Stage 2A-2 W_proj bit-for-bit (< 1e-6).
      2. Co-moving impulse tracking: synthetic bright impulse at (y_imp, x_imp) under 12 random
         (dy, dx) shifts -> M1's active cell AND R4's projected token argmax(dp_rev) BOTH track the
         EXACT original physical coordinate (y_imp, x_imp) within < 1 token (< 9.1 px)!
      3. Constant-invariance & exact zero-mean centering for arbitrary (dy, dx) in [-22, +22]^2.
      4. Rot90 equal-strength control exact multiset & ring conservation.
    """
    print("\n" + "=" * 78)
    print("PHASE 0: MANDATORY DYNAMIC-WINDOW GEOMETRY & CO-MOVEMENT UNIT TESTS")
    print("=" * 78, flush=True)

    # Test 1: Zero-shift parity with s2a2.build_cell_to_token_projection()
    w0, m0 = build_shifted_cell_to_token_projection(0, 0)
    w_ref = s2a2.build_cell_to_token_projection()
    max_diff_0 = float(np.abs(w0 - w_ref).max())
    assert max_diff_0 < 1e-6, f"Zero-shift parity failed: {max_diff_0}"
    print(f"  [PASS 1] Zero-shift W_proj(0,0) parity vs Stage 2A-2: max_abs_diff = {max_diff_0:.2e}", flush=True)

    # Test 2: Co-moving impulse tracking across 12 random (dy, dx) shifts!
    rng = np.random.default_rng(SEED)
    max_cell_err_px = 0.0
    max_tok_err_px = 0.0
    for trial in range(12):
        dy = int(rng.integers(-20, 21))
        dx = int(rng.integers(-20, 21))
        # Place a clean synthetic 10x10 bright impulse strictly inside the dynamic window & inside [6, 122]
        y_lo, y_hi = max(8, 16 + dy + 6), min(120, 112 + dy - 6)
        x_lo, x_hi = max(8, 16 + dx + 6), min(120, 112 + dx - 6)
        y_imp = int(rng.integers(y_lo, y_hi))
        x_imp = int(rng.integers(x_lo, x_hi))

        syn = np.full((128, 128), 40, dtype=np.uint8)
        syn[y_imp - 4 : y_imp + 5, x_imp - 4 : x_imp + 5] = 250

        # Step A: Shift into M1 canonical frame centered at (63.5+dy, 63.5+dx)
        y_sh, v_sh = shift_chip_for_dynamic_window(syn, dy, dx)
        # Compute cell-level signal in M1's 8x8 interior grid
        c_arr = d.cell_array(y_sh).astype(np.float32)
        c_val = d.cell_array(v_sh).astype(np.float32)
        c_mean = (c_arr * c_val).sum(axis=1) / np.maximum(c_val.sum(axis=1), 1.0)
        c_arg = int(np.argmax(c_mean))
        rc, cc = divmod(c_arg, 8)
        # Expected original coordinate of cell (rc, cc)
        y_cell_orig = 16 + dy + rc * 12 + 5.5
        x_cell_orig = 16 + dx + cc * 12 + 5.5
        cell_err = math.hypot(y_cell_orig - y_imp, x_cell_orig - x_imp)
        max_cell_err_px = max(max_cell_err_px, cell_err)
        assert cell_err <= 9.0, f"M1 cell mismatch: err={cell_err:.2f}px at shift=({dy},{dx})"

        # Step B: Project M1's 8x8 signal back into R4's unshifted 14x14 token grid via W_proj(dy, dx)
        dp_tok = project_and_center_rev_maps(c_mean[None, :] / 255.0, np.array([dy]), np.array([dx]))[0]
        t_arg = int(np.argmax(dp_tok))
        rt, ct = divmod(t_arg, 14)
        y_tok_orig = (rt + 0.5) * (128.0 / 14.0)
        x_tok_orig = (ct + 0.5) * (128.0 / 14.0)
        tok_err = math.hypot(y_tok_orig - y_imp, x_tok_orig - x_imp)
        max_tok_err_px = max(max_tok_err_px, tok_err)
        assert tok_err <= 9.5, f"R4 token mismatch: err={tok_err:.2f}px at shift=({dy},{dx})"

    print(
        f"  [PASS 2] Co-moving impulse test (12 shifts in [-20,+20]): "
        f"max M1 cell error = {max_cell_err_px:.2f} px | max R4 token error = {max_tok_err_px:.2f} px (< 1 token!)",
        flush=True,
    )

    # Test 3: Exact constant invariance, zero-mean centering, and strict exterior zeroing
    max_const_err = 0.0
    max_sum_err = 0.0
    max_ext_err = 0.0
    for dy, dx in [(-22, -22), (-16, 12), (0, 0), (14, -19), (22, 22)]:
        _, mi = build_shifted_cell_to_token_projection(dy, dx)
        dp_c = project_and_center_rev_maps(np.full((1, 64), 0.37, dtype=np.float32), np.array([dy]), np.array([dx]))[0]
        max_const_err = max(max_const_err, float(np.abs(dp_c).max()))
        rnd_r = rng.uniform(0.0, 0.8, size=(1, 64)).astype(np.float32)
        dp_r = project_and_center_rev_maps(rnd_r, np.array([dy]), np.array([dx]))[0]
        max_sum_err = max(max_sum_err, abs(float(dp_r.sum())))
        if (mi == 0).any():
            max_ext_err = max(max_ext_err, float(np.abs(dp_r[mi == 0]).max()))
    assert max_const_err < 1e-6 and max_sum_err < 1e-5 and max_ext_err == 0.0
    print(
        f"  [PASS 3] Centering & invariance (shifts up to +-22px): "
        f"const_err={max_const_err:.2e}, sum_err={max_sum_err:.2e}, ext_err={max_ext_err:.2e}",
        flush=True,
    )

    # Test 4: Rot90 conservation
    rnd_batch = rng.uniform(0.0, 0.8, size=(16, 64)).astype(np.float32)
    rot_batch, _ = s2d.make_displaced_controls(rnd_batch, SEED + 55)
    for i in range(16):
        np.testing.assert_array_equal(np.sort(rnd_batch[i]), np.sort(rot_batch[i]))
    print("  [PASS 4] Dynamic Rot90 equal-strength control multiset & ring conservation verified.", flush=True)
    return {
        "zero_shift_parity_max_diff": max_diff_0,
        "comoving_max_m1_cell_err_px": round(max_cell_err_px, 3),
        "comoving_max_r4_token_err_px": round(max_tok_err_px, 3),
        "const_invariance_max_err": max_const_err,
        "zero_mean_sum_max_err": max_sum_err,
    }


# =============================================================================
# FROZEN LEAN R4 PASS 1 (EMERGENT blk24 ATTENTION + PRE-BLOCK CACHE + GAP LOGITS)
# =============================================================================
def attn_to_peak_shift(A24: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact analysis_f ZeroBox_Blk24 peak extractor:
      Bicubic upsample 14x14 -> 128x128, argmax -> (px, py),
      clamped integer shift (dy, dx) in [-MAX_SHIFT, +MAX_SHIFT].
    """
    N = len(A24)
    px_arr = np.empty(N, dtype=np.float32)
    py_arr = np.empty(N, dtype=np.float32)
    dy_arr = np.empty(N, dtype=np.int64)
    dx_arr = np.empty(N, dtype=np.int64)
    for i in range(N):
        a128 = cv2.resize(A24[i].astype(np.float32), (128, 128), interpolation=cv2.INTER_CUBIC)
        a128 = np.maximum(a128, 0.0)
        idx = int(np.argmax(a128))
        py, px = divmod(idx, 128)
        px_arr[i] = float(px)
        py_arr[i] = float(py)
        dy_arr[i] = int(max(-MAX_SHIFT, min(MAX_SHIFT, int(round(py - 63.5)))))
        dx_arr[i] = int(max(-MAX_SHIFT, min(MAX_SHIFT, int(round(px - 63.5)))))
    return px_arr, py_arr, dy_arr, dx_arr


@torch.no_grad()
def run_lean_r4_pass1(
    r4_enc: nn.Module,
    imgs_u8: np.ndarray,
    bp_mask_224: torch.Tensor,
    sorted_to_tid: np.ndarray,
    device: torch.device,
    cache_block: int = 10,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single clean pass of frozen Lean R4 (zero key-bias):
      Returns:
        - A24       : (N, 14, 14) float32 blk24 received attention map
        - L_lean_r4 : (N, 40) float32 logits aligned to sorted class indices
        - pre_cache : (N, 196, 512) float16 tokens right BEFORE block `cache_block` (10 or 24)
    """
    r4_enc.eval()
    N = len(imgs_u8)
    A24 = np.empty((N, 14, 14), dtype=np.float32)
    L_gap = np.empty((N, 40), dtype=np.float32)
    pre_cache = np.empty((N, 196, 512), dtype=np.float16)

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        x = s2c.prep_batch_x224(imgs_u8[s:e], device, bp_mask_224)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            x = r4_enc.patch_embed(x)
            for blk in r4_enc.blocks[: -r4_enc.num_main_blocks]:
                x = blk(x)
            x = x[..., 0, 0, :]
            if r4_enc.ape:
                x = x + r4_enc.absolute_pos_embed
            x = r4_enc.pos_drop(x)
            for bi in range(10, 30):
                if bi == cache_block:
                    pre_cache[s:e] = x.half().cpu().numpy()
                blk = r4_enc.blocks[bi]
                if bi == 24:
                    h = blk.norm1(x)
                    B, Nt, C = h.shape
                    nh = blk.attn.num_heads
                    qkv = blk.attn.qkv(h).reshape(B, Nt, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
                    q, k = qkv[0], qkv[1]
                    attn = ((q.float() @ k.float().transpose(-2, -1)) * blk.attn.scale).softmax(dim=-1)
                    A24[s:e] = attn.mean(dim=(1, 2)).cpu().numpy().reshape(B, 14, 14)
                x = blk(x, None, None)
            lg = r4_enc.head(r4_enc.fc_norm(x.mean(dim=1))).float().cpu().numpy()
            L_gap[s:e] = lg[:, sorted_to_tid]
    return A24, L_gap, pre_cache


@torch.no_grad()
def forward_lean_r4_from_cache(
    r4_enc: nn.Module,
    pre_cache: np.ndarray,
    cache_block: int,
    dp_rev_196: np.ndarray,
    attn_start: int,
    a_rev_attn: float,
    a_rev_pool: float,
    sorted_to_tid: np.ndarray,
    device: torch.device,
    batch_size: int = 192,
) -> tuple[np.ndarray, float]:
    """
    Runs blocks[cache_block..29] + reliability-weighted pooling on frozen Lean R4,
    injecting exact co-moving key_bias = -a_rev_attn * dp_rev_196 for bi >= attn_start
    and log_w = -a_rev_pool * dp_rev_196 at final pooling! (a_tie = 0 identically.)
    """
    assert cache_block <= attn_start
    r4_enc.eval()
    N = len(pre_cache)
    logits = np.empty((N, 40), dtype=np.float32)
    tv_sum = 0.0
    unif = 1.0 / 196.0

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        x = torch.from_numpy(pre_cache[s:e]).to(device, non_blocking=True)
        dp = torch.from_numpy(dp_rev_196[s:e]).to(device, non_blocking=True).float()  # (B, 196)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            kb = (-float(a_rev_attn) * dp).unsqueeze(1).unsqueeze(2)
            for bi in range(cache_block, 30):
                blk = r4_enc.blocks[bi]
                if bi >= attn_start and a_rev_attn > 0.0:
                    x = s3a.SIPCHiViT_v3A._forward_block_sdpa(blk, x, kb)
                else:
                    x = blk(x, None, None)
            if a_rev_pool > 0.0:
                w = torch.softmax(-float(a_rev_pool) * dp, dim=1)
                tv_sum += float((0.5 * (w - unif).abs().sum(dim=1)).sum().item())
                h = torch.sum(x * w.to(x.dtype).unsqueeze(-1), dim=1)
            else:
                h = x.mean(dim=1)
            lg = r4_enc.head(r4_enc.fc_norm(h)).float().cpu().numpy()
            logits[s:e] = lg[:, sorted_to_tid]
    return logits, tv_sum / N


@torch.no_grad()
def measure_r4_layerwise_attn_tv(
    r4_enc: nn.Module,
    imgs_u8: np.ndarray,
    dp_rev_196: np.ndarray,
    attn_start: int,
    a_rev_attn: float,
    a_rev_pool: float,
    bp_mask_224: torch.Tensor,
    device: torch.device,
    max_n: int = 600,
) -> dict:
    r4_enc.eval()
    N = min(len(imgs_u8), max_n)
    idx = np.linspace(0, len(imgs_u8) - 1, N, dtype=np.int64) if len(imgs_u8) > N else np.arange(N)
    n_blocks = 30 - attn_start
    ltv = np.zeros(n_blocks, dtype=np.float64)
    ptv = 0.0
    unif = 1.0 / 196.0

    for s in range(0, N, 64):
        e = min(N, s + 64)
        sl = idx[s:e]
        x = s2c.prep_batch_x224(imgs_u8[sl], device, bp_mask_224)
        dp = torch.from_numpy(dp_rev_196[sl]).to(device, non_blocking=True).float()
        kb = (-float(a_rev_attn) * dp).unsqueeze(1).unsqueeze(2)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            x = r4_enc.patch_embed(x)
            for blk in r4_enc.blocks[: -r4_enc.num_main_blocks]:
                x = blk(x)
            x = x[..., 0, 0, :]
            if r4_enc.ape:
                x = x + r4_enc.absolute_pos_embed
            x = r4_enc.pos_drop(x)
            for bi in range(10, 30):
                blk = r4_enc.blocks[bi]
                if bi >= attn_start and a_rev_attn > 0.0:
                    h = blk.norm1(x)
                    B, T, C = h.shape
                    nh = blk.attn.num_heads
                    qkv = blk.attn.qkv(h).reshape(B, T, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv[0], qkv[1], qkv[2]
                    sc_mat = (q.float() * blk.attn.scale) @ k.float().transpose(-2, -1)
                    af = torch.softmax(sc_mat + kb.float(), dim=-1)
                    ab = torch.softmax(sc_mat, dim=-1)
                    ltv[bi - attn_start] += float((0.5 * (af - ab).abs().sum(dim=-1).mean(dim=(1, 2))).sum().item())
                    out = (af.to(v.dtype) @ v).transpose(1, 2).reshape(B, T, C)
                    x = x + blk.attn.proj(out)
                    x = x + blk.mlp(blk.norm2(x))
                else:
                    x = blk(x, None, None)
            if a_rev_pool > 0.0:
                w = torch.softmax(-float(a_rev_pool) * dp, dim=1)
                ptv += float((0.5 * (w - unif).abs().sum(dim=1)).sum().item())
    per_blk = [round(float(v / N), 5) for v in ltv]
    return {
        "n_measured": int(N),
        "attn_start": int(attn_start),
        "pool_tv": round(float(ptv / N), 5),
        "attn_tv_mean": round(float(np.mean(per_blk)), 5) if per_blk else 0.0,
        "attn_tv_by_block": per_blk,
    }


# =============================================================================
# M1 CLOUD COMPUTATION FOR BOTH FIXED (0,0) AND DYNAMIC (dy, dx) WINDOWS
# =============================================================================
@torch.no_grad()
def compute_m1_window_maps(
    imgs_u8: np.ndarray,
    dy_arr: np.ndarray,
    dx_arr: np.ndarray,
    m1_bank: dict,
    device: torch.device,
    seed: int,
) -> dict:
    """
    Extracts M1_MLP_v2 risk maps inside each chip's shifted window centered at (63.5+dy, 63.5+dx):
      Returns:
        - 'LG'          : (N, 64) float32 p_rev
        - 'Ed_rand'     : (N, 64) float32 p_rev
        - 'Ea'          : (N, 64) float32 p_rev
        - 'Rot90'       : (N, 64) float32 exact +-90 deg rotated Ea p_rev inside same window!
        - 'aniso_score' : (N,) float32 exterior anisotropy score (for structured-clutter stratification!)
    """
    N = len(imgs_u8)
    rng = np.random.default_rng(seed)
    rsh = rng.choice(RAND_SHIFTS, size=(N, 2))
    lg_a = ea_a = edr_a = gt_a = None
    aniso = np.empty(N, dtype=np.float32)

    for i in range(N):
        dy, dx = int(dy_arr[i]), int(dx_arr[i])
        if dy == 0 and dx == 0:
            y_w, v_w = imgs_u8[i], VALID_FULL
        else:
            y_w, v_w = shift_chip_for_dynamic_window(imgs_u8[i], dy, dx)
        lg, ea, edr, gt = s3a.extract_m1_obs_fast(y_w, v_w, int(rsh[i, 0]), int(rsh[i, 1]))
        if lg_a is None:
            lg_a = np.empty((N, *lg.shape), dtype=np.float32)
            ea_a = np.empty((N, *ea.shape), dtype=np.float32)
            edr_a = np.empty((N, *edr.shape), dtype=np.float32)
            gt_a = np.empty((N, *gt.shape), dtype=np.float32)
        lg_a[i], ea_a[i], edr_a[i], gt_a[i] = lg, ea, edr, gt
        # Shift-invariant exterior anisotropy summary: mean of row/col (max - median) strip contrast
        aniso[i] = float(0.5 * (gt[0, 1] + gt[0, 4]))

    norm = m1_bank["norm"]
    x = torch.from_numpy(((lg_a.reshape(-1, lg_a.shape[-1]) - norm["lg"][0]) / norm["lg"][1]).astype(np.float32)).to(device)
    ea_t = torch.from_numpy(((ea_a.reshape(-1, ea_a.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    edr_t = torch.from_numpy(((edr_a.reshape(-1, edr_a.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    a_t = torch.from_numpy(((gt_a.reshape(-1, gt_a.shape[-1]) - norm["gate"][0]) / norm["gate"][1]).astype(np.float32)).to(device)
    z_e, z_a = torch.zeros_like(ea_t), torch.zeros_like(a_t)

    def run_one(m_k: str, e_in: torch.Tensor, g_in: torch.Tensor) -> np.ndarray:
        m = m1_bank["models"][m_k]
        T = m1_bank["meta"][m_k]["temperature"]
        ps = []
        for s in range(0, len(x), 16384):
            e = min(len(x), s + 16384)
            ps.append(torch.softmax(m(x[s:e], e_in[s:e], g_in[s:e]) / T, dim=1)[:, 1].cpu().numpy())
        return np.concatenate(ps, axis=0).reshape(N, 64).astype(np.float32)

    p_lg = run_one("LG", z_e, z_a)
    p_edr = run_one("Ed_rand", edr_t, a_t)
    p_ea = run_one("Ea", ea_t, a_t)
    p_rot, _ = s2d.make_displaced_controls(p_ea, seed + 333)
    return {"LG": p_lg, "Ed_rand": p_edr, "Ea": p_ea, "Rot90": p_rot, "aniso_score": aniso}


# =============================================================================
# PURE-SOURCE PANEL GENERATOR (CENTERED & CONTROLLED OFF-CENTER SHIFTS)
# =============================================================================
def build_source_panel_with_shift(pack: dict, panel_type: str, shift_mag: int, seed_off: int) -> dict:
    """
    Builds pure-source panel (clean / panel_a_std / panel_b_hard_dir / panel_c_unseen).
    When shift_mag > 0, shifts every chip by a deterministic random (+-shift_mag, +-shift_mag)
    using reflect-padded background/clutter OR zero-fill?
    WAIT: use exact circular roll of the perturbed chip (matching analysis_f Part 3 & keeping realistic
    clutter at chip center while the vehicle moves off-center by (+-shift_mag, +-shift_mag) px!!),
    recording exact shifted vehicle GT box center!
    """
    rng = np.random.default_rng(SEED + seed_off)
    n_k = len(pack["keys"])
    N = n_k * 4
    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    gt_centers = np.empty((N, 2), dtype=np.float32)  # (cx, cy)
    acqs = []
    usable_d = [i for i in range(n_k) if pack["usable_donor"][i]]
    all_acqs = [k[1:] for k in pack["keys"]]
    fams_k = np.resize(np.arange(3), n_k)
    rng.shuffle(fams_k)

    pos = 0
    for ki in range(n_k):
        k = pack["keys"][ki]
        acq_s = "|".join(map(str, k[1:]))
        fam = d.FAMILIES[int(fams_k[ki])]
        use_agc = bool(rng.random() < 0.50)
        x1, y1, x2, y2 = pack["boxes"][ki]
        cx0, cy0 = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        d_ki = -1
        if (panel_type == "panel_a_std" and fam == "real_bg") or (panel_type == "panel_c_unseen"):
            while True:
                cand = usable_d[int(rng.integers(len(usable_d)))]
                if all_acqs[cand] != all_acqs[ki]:
                    d_ki = cand
                    break
        for pi in range(4):
            y0 = pack["tifs"][ki, pi]
            if panel_type == "clean":
                y1_img = y0.copy()
            elif panel_type == "panel_a_std":
                y1_img = s2c.native_coherent_perturb(
                    y0, fam, rng,
                    pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
                    pack["boxes"][d_ki] if d_ki >= 0 else None,
                    False, use_agc,
                )
            elif panel_type == "panel_b_hard_dir":
                y1_img = s2d.native_hard_localized_directional(y0, rng, use_agc)
            elif panel_type == "panel_c_unseen":
                y1_img = s2e.native_unseen_panel_c(
                    y0, pack["tifs"][d_ki, pi], pack["boxes"][d_ki], rng, use_agc
                )
            else:
                raise ValueError(panel_type)

            if shift_mag > 0:
                sdy = shift_mag if (rng.random() < 0.5) else -shift_mag
                sdx = shift_mag if (rng.random() < 0.5) else -shift_mag
                # Circular roll puts exterior clutter right into chip center & moves vehicle to (cx0+sdx, cy0+sdy)!
                y1_img = np.roll(np.roll(y1_img, sdy, axis=0), sdx, axis=1)
                cx_s = float((cx0 + sdx) % 128.0)
                cy_s = float((cy0 + sdy) % 128.0)
            else:
                cx_s, cy_s = cx0, cy0

            imgs[pos] = y1_img
            lbls[pos] = pack["lbls"][ki]
            gt_centers[pos] = (cx_s, cy_s)
            acqs.append(acq_s)
            pos += 1
    return {"imgs": imgs, "lbls": lbls, "acqs": np.array(acqs), "gt_centers": gt_centers}


def paired_masked_bootstrap(
    pred_a: dict,
    pred_b: dict,
    scene_packs: dict,
    masks_by_scene: dict,
    seed: int,
    n_boot: int = N_BOOT,
) -> dict:
    """Paired within-scene acquisition-grouped bootstrap on a pre-declared boolean stratum mask."""
    rng = np.random.default_rng(seed)
    by_scene = {}
    draws_list = []
    for sc in ("factory", "urban", "woodland"):
        m = masks_by_scene[sc]
        n_m = int(m.sum())
        if n_m == 0:
            by_scene[sc] = {"n": 0, "acc_a": None, "acc_b": None, "diff": None, "ci95_lo": None, "ci95_hi": None}
            continue
        lb = scene_packs[sc]["lbls"][m]
        ac = scene_packs[sc]["acqs"][m]
        ca = (pred_a[sc][m] == lb).astype(np.float64)
        cb = (pred_b[sc][m] == lb).astype(np.float64)
        diff_arr = ca - cb
        uniq, inv = np.unique(ac, return_inverse=True)
        G = len(uniq)
        gs = np.bincount(inv, weights=diff_arr, minlength=G)
        gc = np.bincount(inv, minlength=G).astype(np.float64)
        obs = float(gs.sum() / gc.sum())
        idx_b = rng.integers(0, G, size=(n_boot, G))
        dr = gs[idx_b].sum(axis=1) / gc[idx_b].sum(axis=1)
        draws_list.append(dr)
        by_scene[sc] = {
            "n": n_m,
            "n_acqs": int(G),
            "acc_a": round(float(ca.mean()), 6),
            "acc_b": round(float(cb.mean()), 6),
            "diff": round(obs, 6),
            "ci95_lo": round(float(np.percentile(dr, 2.5)), 6),
            "ci95_hi": round(float(np.percentile(dr, 97.5)), 6),
        }
    if len(draws_list) == 3:
        mdr = (draws_list[0] + draws_list[1] + draws_list[2]) / 3.0
        m_diff = float(np.mean([by_scene[s]["diff"] for s in ("factory", "urban", "woodland")]))
        m_a = float(np.mean([by_scene[s]["acc_a"] for s in ("factory", "urban", "woodland")]))
        m_b = float(np.mean([by_scene[s]["acc_b"] for s in ("factory", "urban", "woodland")]))
        return {
            "n_total": int(sum(by_scene[s]["n"] for s in ("factory", "urban", "woodland"))),
            "mean3_acc_a": round(m_a, 6),
            "mean3_acc_b": round(m_b, 6),
            "mean3_diff": round(m_diff, 6),
            "mean3_ci95_lo": round(float(np.percentile(mdr, 2.5)), 6),
            "mean3_ci95_hi": round(float(np.percentile(mdr, 97.5)), 6),
            "by_scene": by_scene,
        }
    return {"by_scene": by_scene}


# =============================================================================
# PUBLICATION FIGURE (4 PANELS)
# =============================================================================
def make_stage4a_figure(report: dict, out_path: Path):
    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.4), dpi=180)
    fig.subplots_adjust(wspace=0.26, hspace=0.35, top=0.91, bottom=0.08, left=0.12, right=0.98)
    lk = report["phase1_locked_config"]["locked_params"]
    fig.suptitle(
        f"Stage 4A: Frozen Lean R4 + Dynamic-Window M1_MLP_v2 Direct 4-Arm Bridge "
        f"(blk>={lk['attn_start']}, a_attn={lk['a_rev_attn']}, a_pool={lk['a_rev_pool']})",
        fontsize=11.6,
        fontweight="bold",
        y=0.965,
    )

    # Panel A: Pure-Source Off-Center Eccentricity Stress (Panel B 0 -> 12 -> 20px, Panel C 0 -> 16px)
    ax = axes[0, 0]
    sr = report["phase1_pure_source_master_test"]
    pkeys = ["panel_b_sh0", "panel_b_sh12", "panel_b_sh20", "panel_c_sh0", "panel_c_sh16"]
    plbls = ["Panel B\n0 px", "Panel B\n±12 px", "Panel B\n±20 px", "Panel C\n0 px", "Panel C\n±16 px"]
    x = np.arange(len(pkeys))
    w = 0.20
    for j, (ak, lbl, col) in enumerate([
        ("Lean_R4", "Lean R4", "#6c757d"),
        ("R4_Fixed_M1_Ea", "R4 + Fixed M1", "#457b9d"),
        ("R4_Dyn_M1_Rot90", "R4 + Dyn Rot90", "#e9c46a"),
        ("R4_Dyn_M1_Ea", "R4 + Dyn M1_Ea", "#1d3557"),
    ]):
        vals = [sr[p]["top1"][ak] * 100 for p in pkeys]
        ax.bar(x + (j - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax.axvline(2.5, color="#555555", ls="--", lw=0.9, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Pure-Source master_test Top-1 (%)")
    ax.set_title("A. Pure-Source Controlled Off-Center Stress (target_reads=0)")
    ax.legend(loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Full 77,791 Real Target Contrasts (Acq-Grouped 95% CI)
    ax = axes[0, 1]
    tc = report["phase2_target_full_77791"]["contrasts"]
    cl = [
        ("DynEa_minus_LeanR4", "Dyn M1_Ea − Lean R4"),
        ("FixedEa_minus_LeanR4", "Fixed M1_Ea − Lean R4"),
        ("DynEa_minus_FixedEa", "Dyn M1_Ea − Fixed M1_Ea"),
        ("DynEa_minus_DynRot90", "Dyn M1_Ea − Dyn Rot90"),
        ("DynEa_minus_DynEdRand", "Dyn M1_Ea − Dyn Ed_rand"),
        ("DynEa_minus_DynLG", "Dyn M1_Ea − Dyn LG"),
        ("FixedEa_minus_FixedLG", "Fixed M1_Ea − Fixed LG"),
    ]
    yc = np.arange(len(cl))
    diffs = [tc[k]["mean_3scene_diff"] * 100 for k, _ in cl]
    el = [(tc[k]["mean_3scene_diff"] - tc[k]["mean_3scene_ci95_lo"]) * 100 for k, _ in cl]
    eh = [(tc[k]["mean_3scene_ci95_hi"] - tc[k]["mean_3scene_diff"]) * 100 for k, _ in cl]
    cols = ["#2a9d8f" if tc[k]["mean_3scene_ci95_lo"] > 0 else ("#e63946" if tc[k]["mean_3scene_ci95_hi"] < 0 else "#457b9d") for k, _ in cl]
    ax.axvline(0.0, color="#222222", ls="--", lw=1.0)
    ax.errorbar(diffs, yc, xerr=[el, eh], fmt="o", color="#111111", ecolor="#444444", elinewidth=1.3, capsize=2.8, zorder=5)
    ax.scatter(diffs, yc, c=cols, s=38, zorder=6)
    for yi, (k, _) in enumerate(cl):
        dv = diffs[yi]
        if dv < 0:
            ax.text(tc[k]["mean_3scene_ci95_lo"] * 100 - 0.05, yi, f"{dv:+.2f}pp", va="center", ha="right", fontsize=7.3, fontweight="bold")
        else:
            ax.text(tc[k]["mean_3scene_ci95_hi"] * 100 + 0.05, yi, f"{dv:+.2f}pp", va="center", ha="left", fontsize=7.3, fontweight="bold")
    pad = max(0.6, max(abs(x) for x in diffs) * 1.45)
    ax.set_xlim(-pad, pad)
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in cl], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("3-Scene Equal-Weight ΔTop-1 (pp, Acq-Grouped 95% CI)")
    ax.set_title("B. Full 77,791 Real Target Paired Contrasts (Frozen R4)")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Pre-Declared Eccentricity Stratification on 77,791 Real Target Chips
    ax = axes[1, 0]
    es = report["phase2_eccentricity_stratification"]["by_gt_eccentricity"]
    sks = ["centered_lt6", "moderate_6_14", "offcenter_ge14"]
    slbls = ["Centered\n(d_gt < 6px)", "Moderate\n(6–14 px)", "Strong Off-Ctr\n(d_gt >= 14px)"]
    xs = np.arange(len(sks))
    w = 0.25
    for j, (ck, lbl, col) in enumerate([
        ("DynEa_minus_LeanR4", "Dyn M1 − Lean R4", "#1d3557"),
        ("DynEa_minus_FixedEa", "Dyn M1 − Fixed M1", "#2a9d8f"),
        ("DynEa_minus_DynRot90", "Dyn M1 − Dyn Rot90", "#e76f51"),
    ]):
        vs = [es[sk][ck]["mean3_diff"] * 100 for sk in sks]
        lo = [(es[sk][ck]["mean3_diff"] - es[sk][ck]["mean3_ci95_lo"]) * 100 for sk in sks]
        hi = [(es[sk][ck]["mean3_ci95_hi"] - es[sk][ck]["mean3_diff"]) * 100 for sk in sks]
        ax.bar(xs + (j - 1) * w, vs, width=w, yerr=[lo, hi], capsize=2.5, color=col, label=lbl)
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(slbls)
    ax.set_ylabel("3-Scene Mean ΔTop-1 (pp, 95% CI)")
    ax.set_title("C. Real Target Gains by True Vehicle Eccentricity (77,791 Chips)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Real-Target ±20px Off-Center Stress Test (3,600 Chips: 1,200/Scene)
    ax = axes[1, 1]
    st = report["phase2_real_target_shift20_stress_3600"]
    scenes = ["factory", "urban", "woodland"]
    sl_d = ["Factory\n(±20px)", "Urban\n(±20px)", "Woodland\n(±20px)", "3-Scene\nMean"]
    xd = np.arange(4)
    w = 0.20
    for j, (ak, lbl, col) in enumerate([
        ("Lean_R4", "Lean R4", "#6c757d"),
        ("R4_Fixed_M1_Ea", "R4 + Fixed M1", "#457b9d"),
        ("R4_Dyn_M1_Rot90", "R4 + Dyn Rot90", "#e9c46a"),
        ("R4_Dyn_M1_Ea", "R4 + Dyn M1_Ea", "#1d3557"),
    ]):
        vs = [st["arms"][ak][s]["top1"] * 100 for s in scenes] + [st["arms"][ak]["mean_3scene_top1"] * 100]
        ax.bar(xd + (j - 1.5) * w, vs, width=w, color=col, label=lbl)
    ax.set_xticks(xd)
    ax.set_xticklabels(sl_d)
    ax.set_ylabel("Top-1 Accuracy Under ±20 px Shift (%)")
    ax.set_title("D. Real-Target ±20 px Off-Center Stress (3,600 Chips)")
    ax.legend(loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 4A figure -> {out_path}", flush=True)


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
    print("STAGE 4A: FROZEN LEAN R4 + DYNAMIC-WINDOW M1_MLP_v2 DIRECT 4-ARM BRIDGE")
    print(f"Device: {torch.cuda.get_device_name(0)} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # PHASE 0: Mandatory co-moving geometry unit tests (BEFORE any data reads!)
    unit_test_res = run_dynamic_window_unit_tests()

    # Load pure-source master split, frozen Lean R4, and frozen M1_MLP_v2
    ms = d.base.build_master_split(np.random.default_rng(20261127))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    sorted_to_tid = build_sorted_to_tid(ms, cls_names)
    tif_splits = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    r4_enc, r4_sha = load_frozen_lean_r4(device)
    m1_bank = s2f.load_frozen_m1_bank(STAGE2E_DIR / "M1_MLP_v2", device)
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)

    # =========================================================================
    # PHASE 1A: PURE-SOURCE SCALE LOCK ON master_val (Clean/A/B/B_sh16, target_reads=0!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 1A: Pure-Source Lock of (attn_start*, a_rev_attn*, a_rev_pool*) on master_val")
    print("  Panels: Clean, Panel A, Panel B (0px), Panel B (±16px) — Panel C 100% SEALED OUT!")
    print("=" * 78, flush=True)
    t_p1 = time.time()

    val_specs = [
        ("val_clean", "clean", 0, 211000),
        ("val_panel_a", "panel_a_std", 0, 212000),
        ("val_panel_b_sh0", "panel_b_hard_dir", 0, 213000),
        ("val_panel_b_sh16", "panel_b_hard_dir", 16, 214000),
    ]
    val_cache = {}
    for pname, ptype, sh, soff in val_specs:
        pk = build_source_panel_with_shift(tif_splits["val"], ptype, sh, soff)
        A24, L_r4, pre10 = run_lean_r4_pass1(r4_enc, pk["imgs"], bp_mask_224, sorted_to_tid, device, cache_block=10)
        px, py, dy, dx = attn_to_peak_shift(A24)
        # Measure R4 blk24 localization error vs blind center (63.5, 63.5)
        err_r4 = np.hypot(px - pk["gt_centers"][:, 0], py - pk["gt_centers"][:, 1])
        err_bl = np.hypot(63.5 - pk["gt_centers"][:, 0], 63.5 - pk["gt_centers"][:, 1])
        cm_dyn = compute_m1_window_maps(pk["imgs"], dy, dx, m1_bank, device, SEED + soff + 500)
        dp_dyn_ea = project_and_center_rev_maps(cm_dyn["Ea"], dy, dx)
        base_acc = float((L_r4.argmax(1) == pk["lbls"]).mean())
        val_cache[pname] = {
            "lbls": pk["lbls"],
            "pre10": pre10,
            "dp_dyn_ea": dp_dyn_ea,
            "base_acc": base_acc,
            "err_r4_px": round(float(err_r4.mean()), 2),
            "err_blind_px": round(float(err_bl.mean()), 2),
        }
        print(
            f"  [{pname:17s}] Lean_R4={base_acc*100:5.2f}% | "
            f"CenterErr: blk24={err_r4.mean():5.2f}px vs Blind={err_bl.mean():5.2f}px | mean |shift|={np.hypot(dy, dx).mean():.1f}px",
            flush=True,
        )

    # Also pre-extract pre24 for fast attn_start=24 sweep!
    val_pre24 = {}
    for pname in val_cache:
        N = len(val_cache[pname]["lbls"])
        p24 = np.empty((N, 196, 512), dtype=np.float16)
        p10 = val_cache[pname]["pre10"]
        with torch.no_grad():
            for s in range(0, N, 192):
                e = min(N, s + 192)
                x = torch.from_numpy(p10[s:e]).to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for bi in range(10, 24):
                        x = r4_enc.blocks[bi](x, None, None)
                p24[s:e] = x.half().cpu().numpy()
        val_pre24[pname] = p24

    sweep_rows = []
    base_mean4 = float(np.mean([val_cache[p]["base_acc"] for p in val_cache]))
    best = (-1.0, -1e9, 24, 0.0, 0.0)

    for a_start in GRID_ATTN_START:
        for a_ra in GRID_A_REV_ATTN:
            # Skip duplicate (a_start=10, a_ra=0.0) since identical to (a_start=24, a_ra=0.0)
            if a_start == 10 and a_ra == 0.0:
                continue
            for a_rp in GRID_A_REV_POOL:
                if a_ra == 0.0 and a_rp == 0.0:
                    continue
                accs, mars, tvs = {}, {}, {}
                for pname, vc in val_cache.items():
                    pc = vc["pre10"] if a_start == 10 else val_pre24[pname]
                    lg_v, tv_v = forward_lean_r4_from_cache(
                        r4_enc, pc, a_start, vc["dp_dyn_ea"], a_start, a_ra, a_rp, sorted_to_tid, device
                    )
                    cv, mv = s2d.score_logits(lg_v, vc["lbls"])
                    accs[pname], mars[pname], tvs[pname] = float(cv.mean()), float(mv.mean()), float(tv_v)
                m_acc = float(np.mean(list(accs.values())))
                m_mar = float(np.mean(list(mars.values())))
                m_tv = float(np.mean(list(tvs.values())))
                sweep_rows.append({
                    "attn_start": a_start,
                    "a_rev_attn": a_ra,
                    "a_rev_pool": a_rp,
                    "mean4_val_top1": round(m_acc, 6),
                    "mean4_val_margin": round(m_mar, 6),
                    "mean4_pool_tv": round(m_tv, 5),
                    "by_panel": {k: round(v, 6) for k, v in accs.items()},
                })
                if m_tv <= 0.45 and ((m_acc > best[0] + 1e-9) or (abs(m_acc - best[0]) <= 1e-9 and m_mar > best[1])):
                    best = (m_acc, m_mar, a_start, a_ra, a_rp)

    attn_start_star = int(best[2])
    a_rev_attn_star = float(best[3])
    a_rev_pool_star = float(best[4])
    del val_cache, val_pre24
    torch.cuda.empty_cache()

    assert d.base.AUDIT.target_reads == 0
    locked_cfg = {
        "locked_params": {
            "attn_start": attn_start_star,
            "a_rev_attn": a_rev_attn_star,
            "a_rev_pool": a_rev_pool_star,
            "a_tie_attn": 0.0,
            "a_tie_pool": 0.0,
            "max_dynamic_shift_px": MAX_SHIFT,
        },
        "val_lean_r4_mean4_top1": round(base_mean4, 6),
        "val_best_dyn_m1_mean4_top1": round(best[0], 6),
        "val_gain_pp": round((best[0] - base_mean4) * 100, 3),
        "sweep_rows": sweep_rows,
        "source_access_audit": d.base.AUDIT.summary(),
        "elapsed_sec": round(time.time() - t_p1, 1),
    }
    cfg_p = OUT_DIR / "phase1_r4_m1_locked_config.json"
    d.save_json(cfg_p, locked_cfg)
    print(
        f"\n  [LOCKED PURE-SOURCE PARAMS ({time.time()-t_p1:.1f}s)] "
        f"attn_start*={attn_start_star}, a_rev_attn*={a_rev_attn_star:.2f}, a_rev_pool*={a_rev_pool_star:.2f} | "
        f"Val Mean4={best[0]*100:.2f}% vs Lean_R4={base_mean4*100:.2f}% ({(best[0]-base_mean4)*100:+.2f}pp) | "
        f"sha={d.sha(cfg_p)[:16]}..., target_reads=0",
        flush=True,
    )

    # =========================================================================
    # PHASE 1B: PURE-SOURCE master_test OFF-CENTER STRESS AUDIT (target_reads=0!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 1B: Pure-Source master_test Controlled Off-Center Audit (4,896 chips/panel, target_reads=0)")
    print("=" * 78, flush=True)
    test_specs = [
        ("clean_sh0", "clean", 0, 221000),
        ("panel_a_sh0", "panel_a_std", 0, 222000),
        ("panel_b_sh0", "panel_b_hard_dir", 0, 223000),
        ("panel_b_sh12", "panel_b_hard_dir", 12, 224000),
        ("panel_b_sh20", "panel_b_hard_dir", 20, 225000),
        ("panel_c_sh0", "panel_c_unseen", 0, 226000),
        ("panel_c_sh16", "panel_c_unseen", 16, 227000),
    ]
    src_test_res = {}
    for pname, ptype, sh, soff in test_specs:
        pk = build_source_panel_with_shift(tif_splits["test"], ptype, sh, soff)
        N = len(pk["lbls"])
        A24, L_r4, pre_c = run_lean_r4_pass1(r4_enc, pk["imgs"], bp_mask_224, sorted_to_tid, device, cache_block=attn_start_star)
        px, py, dy, dx = attn_to_peak_shift(A24)
        z0 = np.zeros(N, dtype=np.int64)
        err_r4 = float(np.hypot(px - pk["gt_centers"][:, 0], py - pk["gt_centers"][:, 1]).mean())
        err_bl = float(np.hypot(63.5 - pk["gt_centers"][:, 0], 63.5 - pk["gt_centers"][:, 1]).mean())

        cm_fix = compute_m1_window_maps(pk["imgs"], z0, z0, m1_bank, device, SEED + soff + 101)
        cm_dyn = compute_m1_window_maps(pk["imgs"], dy, dx, m1_bank, device, SEED + soff + 202)

        dp_map = {
            "R4_Fixed_M1_LG": project_and_center_rev_maps(cm_fix["LG"], z0, z0),
            "R4_Fixed_M1_Ea": project_and_center_rev_maps(cm_fix["Ea"], z0, z0),
            "R4_Dyn_M1_LG": project_and_center_rev_maps(cm_dyn["LG"], dy, dx),
            "R4_Dyn_M1_Ed_rand": project_and_center_rev_maps(cm_dyn["Ed_rand"], dy, dx),
            "R4_Dyn_M1_Rot90": project_and_center_rev_maps(cm_dyn["Rot90"], dy, dx),
            "R4_Dyn_M1_Ea": project_and_center_rev_maps(cm_dyn["Ea"], dy, dx),
        }
        lgs = {"Lean_R4": L_r4}
        tvs = {}
        for ak, dpm in dp_map.items():
            lgs[ak], tvs[ak] = forward_lean_r4_from_cache(
                r4_enc, pre_c, attn_start_star, dpm, attn_start_star, a_rev_attn_star, a_rev_pool_star, sorted_to_tid, device
            )
        top1s = {ak: round(float((lgs[ak].argmax(1) == pk["lbls"]).mean()), 6) for ak in ARMS_ORDER}
        c_dr4 = s2d.paired_contrast_full(lgs["R4_Dyn_M1_Ea"], lgs["Lean_R4"], pk["lbls"], pk["acqs"], SEED + 11)
        c_dfx = s2d.paired_contrast_full(lgs["R4_Dyn_M1_Ea"], lgs["R4_Fixed_M1_Ea"], pk["lbls"], pk["acqs"], SEED + 12)
        c_drt = s2d.paired_contrast_full(lgs["R4_Dyn_M1_Ea"], lgs["R4_Dyn_M1_Rot90"], pk["lbls"], pk["acqs"], SEED + 13)
        c_ded = s2d.paired_contrast_full(lgs["R4_Dyn_M1_Ea"], lgs["R4_Dyn_M1_Ed_rand"], pk["lbls"], pk["acqs"], SEED + 14)

        src_test_res[pname] = {
            "shift_mag_px": sh,
            "mean_center_err_r4_px": round(err_r4, 2),
            "mean_center_err_blind_px": round(err_bl, 2),
            "top1": top1s,
            "pool_tv_dyn_ea": round(float(tvs["R4_Dyn_M1_Ea"]), 5),
            "DynEa_minus_LeanR4": c_dr4,
            "DynEa_minus_FixedEa": c_dfx,
            "DynEa_minus_DynRot90": c_drt,
            "DynEa_minus_DynEdRand": c_ded,
        }
        print(
            f"  [{pname:13s} err={err_r4:4.1f}/{err_bl:4.1f}px] R4={top1s['Lean_R4']*100:5.2f}% "
            f"Fix={top1s['R4_Fixed_M1_Ea']*100:5.2f}% Rot={top1s['R4_Dyn_M1_Rot90']*100:5.2f}% "
            f"Dyn={top1s['R4_Dyn_M1_Ea']*100:5.2f}% | "
            f"Dyn-R4={c_dr4['acc_diff']['diff']*100:+5.2f}pp "
            f"Dyn-Fix={c_dfx['acc_diff']['diff']*100:+5.2f}pp [{c_dfx['acc_diff']['ci95_lo']*100:+5.2f},{c_dfx['acc_diff']['ci95_hi']*100:+5.2f}] "
            f"Dyn-Rot={c_drt['acc_diff']['diff']*100:+5.2f}pp",
            flush=True,
        )
        del pre_c, lgs, dp_map
        torch.cuda.empty_cache()

    source_access_pre_target = d.base.AUDIT.summary()
    assert source_access_pre_target["total_target_reads"] == 0, "TARGET LEAK BEFORE PHASE 2!"
    p1_src_p = OUT_DIR / "phase1_pure_source_results.json"
    d.save_json(p1_src_p, {
        "unit_tests": unit_test_res,
        "locked_config": locked_cfg,
        "master_test_results": src_test_res,
        "source_access_pre_target": source_access_pre_target,
    })
    print(f"\n  [PHASE 1 FROZEN BEFORE TARGET READS] {p1_src_p} (target_reads=0)", flush=True)

    del tif_splits
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: FROZEN DIRECT 4-ARM COMPARISON ON FULL 77,791 EOC_scene TARGET BENCHMARK
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 2: FROZEN RE-EVALUATION ON PREVIOUSLY EVALUATED EOC_scene (77,791 CHIPS)")
    print("  ZERO training, ZERO target tuning; Lean R4 + Fixed/Dynamic M1 at pure-source lock.")
    print("=" * 78, flush=True)

    full_scenes = {
        "factory": s2b.load_full_scene(EOC_ROOT / "test_factory", cls_to_idx, "factory"),
        "urban": s2b.load_full_scene(EOC_ROOT / "test_urban", cls_to_idx, "urban"),
        "woodland": s2b.load_full_scene(EOC_ROOT / "test_woodland", cls_to_idx, "woodland"),
    }

    # Exact 12,047 R4 / Stage 2C parity subset mask
    subset_12k_idx = {}
    for sc, per_cls in [("factory", 100), ("urban", 100), ("woodland", 0)]:
        rng_l = np.random.default_rng(20261124)
        by_c = {}
        for i, cn in enumerate(full_scenes[sc]["cnames"]):
            by_c.setdefault(str(cn), []).append(i)
        chosen = []
        for cn in sorted(by_c.keys()):
            idxs = by_c[cn]
            if per_cls > 0 and len(idxs) > per_cls:
                sel = np.sort(rng_l.choice(len(idxs), size=per_cls, replace=False))
                idxs = [idxs[j] for j in sel]
            chosen.extend(idxs)
        subset_12k_idx[sc] = np.array(chosen, dtype=np.int64)

    preds_full = {ak: {} for ak in ARMS_ORDER}
    meta_geom = {}  # per-scene arrays: d_gt, d_r4, err_r4, err_blind, aniso_dyn

    CHUNK = 4096
    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        t_sc = time.time()
        pack = full_scenes[sc]
        N = len(pack["lbls"])
        for ak in ARMS_ORDER:
            preds_full[ak][sc] = np.empty(N, dtype=np.int64)

        d_gt = np.hypot(0.5 * (pack["boxes"][:, 0] + pack["boxes"][:, 2]) - 63.5, 0.5 * (pack["boxes"][:, 1] + pack["boxes"][:, 3]) - 63.5).astype(np.float32)
        d_r4_all = np.empty(N, dtype=np.float32)
        err_r4_all = np.empty(N, dtype=np.float32)
        aniso_all = np.empty(N, dtype=np.float32)

        for s in range(0, N, CHUNK):
            e = min(N, s + CHUNK)
            imgs_c = pack["imgs"][s:e]
            nc = e - s
            A24, L_r4, pre_c = run_lean_r4_pass1(r4_enc, imgs_c, bp_mask_224, sorted_to_tid, device, cache_block=attn_start_star)
            preds_full["Lean_R4"][sc][s:e] = L_r4.argmax(1)

            px, py, dy, dx = attn_to_peak_shift(A24)
            cx_gt = 0.5 * (pack["boxes"][s:e, 0] + pack["boxes"][s:e, 2])
            cy_gt = 0.5 * (pack["boxes"][s:e, 1] + pack["boxes"][s:e, 3])
            d_r4_all[s:e] = np.hypot(dy, dx).astype(np.float32)
            err_r4_all[s:e] = np.hypot(px - cx_gt, py - cy_gt).astype(np.float32)

            z0 = np.zeros(nc, dtype=np.int64)
            cm_fix = compute_m1_window_maps(imgs_c, z0, z0, m1_bank, device, SEED + 50000 + sc_i * 100 + (s // CHUNK))
            cm_dyn = compute_m1_window_maps(imgs_c, dy, dx, m1_bank, device, SEED + 60000 + sc_i * 100 + (s // CHUNK))
            aniso_all[s:e] = cm_dyn["aniso_score"]

            dp_map = {
                "R4_Fixed_M1_LG": project_and_center_rev_maps(cm_fix["LG"], z0, z0),
                "R4_Fixed_M1_Ea": project_and_center_rev_maps(cm_fix["Ea"], z0, z0),
                "R4_Dyn_M1_LG": project_and_center_rev_maps(cm_dyn["LG"], dy, dx),
                "R4_Dyn_M1_Ed_rand": project_and_center_rev_maps(cm_dyn["Ed_rand"], dy, dx),
                "R4_Dyn_M1_Rot90": project_and_center_rev_maps(cm_dyn["Rot90"], dy, dx),
                "R4_Dyn_M1_Ea": project_and_center_rev_maps(cm_dyn["Ea"], dy, dx),
            }
            for ak, dpm in dp_map.items():
                lg_v, _ = forward_lean_r4_from_cache(
                    r4_enc, pre_c, attn_start_star, dpm, attn_start_star, a_rev_attn_star, a_rev_pool_star, sorted_to_tid, device
                )
                preds_full[ak][sc][s:e] = lg_v.argmax(1)
            del pre_c, dp_map
            torch.cuda.empty_cache()

        meta_geom[sc] = {
            "d_gt": d_gt,
            "d_r4": d_r4_all,
            "err_r4": err_r4_all,
            "aniso": aniso_all,
            "summary": {
                "mean_gt_eccentricity_px": round(float(d_gt.mean()), 2),
                "frac_gt_ge14px": round(float((d_gt >= 14.0).mean()), 4),
                "mean_r4_shift_px": round(float(d_r4_all.mean()), 2),
                "mean_center_err_r4_px": round(float(err_r4_all.mean()), 2),
                "mean_center_err_blind_px": round(float(d_gt.mean()), 2),
            },
        }
        print(
            f"  Evaluated FULL {sc:8s} ({N:5d} chips, {time.time()-t_sc:.1f}s) | "
            f"d_gt={d_gt.mean():.1f}px err_r4={err_r4_all.mean():.1f}px | "
            f"R4={(preds_full['Lean_R4'][sc]==pack['lbls']).mean()*100:.2f}% "
            f"Fix={(preds_full['R4_Fixed_M1_Ea'][sc]==pack['lbls']).mean()*100:.2f}% "
            f"Rot={(preds_full['R4_Dyn_M1_Rot90'][sc]==pack['lbls']).mean()*100:.2f}% "
            f"Ed={(preds_full['R4_Dyn_M1_Ed_rand'][sc]==pack['lbls']).mean()*100:.2f}% "
            f"Dyn={(preds_full['R4_Dyn_M1_Ea'][sc]==pack['lbls']).mean()*100:.2f}%",
            flush=True,
        )

    # Score Full 77,791 AND Exact 12,047 R4 parity subset
    def score_suite(scene_packs: dict, pred_dict: dict, label: str):
        print(f"\n--- {label} ---", flush=True)
        arms_sc = {}
        for ak in ARMS_ORDER:
            row = {sc: s2b.score_predictions(pred_dict[ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
            row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
            row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
            row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(pred_dict[ak], scene_packs, cls_to_idx)
            arms_sc[ak] = row
            print(
                f"  {ak:20s} | F={row['factory']['top1']*100:5.2f}% U={row['urban']['top1']*100:5.2f}% "
                f"W={row['woodland']['top1']*100:5.2f}% | Mean3={row['mean_3scene_top1']*100:5.2f}% "
                f"SmCar={row['smallcar_sink']['mean_3scene_smallcar_recall']*100:4.2f}% U_X3={row['smallcar_sink']['urban']['pred_x3000_frac']*100:4.1f}%",
                flush=True,
            )

        c_pairs = [
            ("DynEa_minus_LeanR4", "R4_Dyn_M1_Ea", "Lean_R4"),
            ("FixedEa_minus_LeanR4", "R4_Fixed_M1_Ea", "Lean_R4"),
            ("DynEa_minus_FixedEa", "R4_Dyn_M1_Ea", "R4_Fixed_M1_Ea"),
            ("DynEa_minus_DynRot90", "R4_Dyn_M1_Ea", "R4_Dyn_M1_Rot90"),
            ("DynEa_minus_DynEdRand", "R4_Dyn_M1_Ea", "R4_Dyn_M1_Ed_rand"),
            ("DynEa_minus_DynLG", "R4_Dyn_M1_Ea", "R4_Dyn_M1_LG"),
            ("FixedEa_minus_FixedLG", "R4_Fixed_M1_Ea", "R4_Fixed_M1_LG"),
        ]
        ctrs = {}
        print(f"\n  Paired Contrasts ({label}, Acq-Grouped 95% CI):", flush=True)
        for ci, (cn, ka, kb) in enumerate(c_pairs):
            cr = s2b.paired_scene_and_mean_contrast(pred_dict[ka], pred_dict[kb], scene_packs, SEED + 700 + ci)
            ctrs[cn] = cr
            print(
                f"    {cn:24s}: {cr['mean_3scene_diff']*100:+6.2f}pp [{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] | "
                f"F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
                flush=True,
            )
        return {"arms": arms_sc, "contrasts": ctrs}

    res_full_77k = score_suite(full_scenes, preds_full, "FULL 77,791 REAL TARGET CHIPS (Frozen Lean R4 + M1)")
    sub12_scenes = {sc: {k: full_scenes[sc][k][subset_12k_idx[sc]] for k in ("lbls", "acqs", "pols", "deps", "cnames")} for sc in ("factory", "urban", "woodland")}
    preds_12k = {ak: {sc: preds_full[ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in ARMS_ORDER}
    res_sub_12k = score_suite(sub12_scenes, preds_12k, "EXACT 12,047 R4/STAGE 2C PARITY SUBSET (Frozen Lean R4 + M1)")

    # Sanity verify Lean R4 parity on 12,047 subset against historical 40.92%
    r4_12k_m3 = res_sub_12k["arms"]["Lean_R4"]["mean_3scene_top1"] * 100
    print(f"\n  [PARITY CHECK] Lean_R4 on 12,047 subset = {r4_12k_m3:.2f}% (historical R4_B2_surgical_GAP ref = 40.92%)", flush=True)

    # =========================================================================
    # PHASE 2B: PRE-DECLARED ECCENTRICITY x STRUCTURED-CLUTTER STRATIFICATION (77,791 CHIPS!)
    # =========================================================================
    print("\n--- Pre-Declared Eccentricity & Structured-Clutter Stratification (77,791 Chips) ---", flush=True)
    ecc_res = {"by_gt_eccentricity": {}, "by_r4_shift": {}, "by_joint_ecc_x_aniso": {}}

    gt_strata = [
        ("centered_lt6", lambda sc: meta_geom[sc]["d_gt"] < 6.0),
        ("moderate_6_14", lambda sc: (meta_geom[sc]["d_gt"] >= 6.0) & (meta_geom[sc]["d_gt"] < 14.0)),
        ("offcenter_ge14", lambda sc: meta_geom[sc]["d_gt"] >= 14.0),
    ]
    r4_strata = [
        ("r4_shift_lt6", lambda sc: meta_geom[sc]["d_r4"] < 6.0),
        ("r4_shift_6_14", lambda sc: (meta_geom[sc]["d_r4"] >= 6.0) & (meta_geom[sc]["d_r4"] < 14.0)),
        ("r4_shift_ge14", lambda sc: meta_geom[sc]["d_r4"] >= 14.0),
    ]
    # Joint: Off-Center (d_gt >= 10px) x High Exterior Anisotropy (above scene median) vs Centered (< 10px) x Low Aniso
    aniso_med = {sc: float(np.median(meta_geom[sc]["aniso"])) for sc in ("factory", "urban", "woodland")}
    joint_strata = [
        ("centered_low_aniso", lambda sc: (meta_geom[sc]["d_gt"] < 10.0) & (meta_geom[sc]["aniso"] < aniso_med[sc])),
        ("centered_high_aniso", lambda sc: (meta_geom[sc]["d_gt"] < 10.0) & (meta_geom[sc]["aniso"] >= aniso_med[sc])),
        ("offcenter_low_aniso", lambda sc: (meta_geom[sc]["d_gt"] >= 10.0) & (meta_geom[sc]["aniso"] < aniso_med[sc])),
        ("offcenter_high_aniso", lambda sc: (meta_geom[sc]["d_gt"] >= 10.0) & (meta_geom[sc]["aniso"] >= aniso_med[sc])),
    ]

    for grp_key, strata_list in [
        ("by_gt_eccentricity", gt_strata),
        ("by_r4_shift", r4_strata),
        ("by_joint_ecc_x_aniso", joint_strata),
    ]:
        for s_i, (sname, fn) in enumerate(strata_list):
            masks = {sc: fn(sc) for sc in ("factory", "urban", "woodland")}
            row = {}
            for ci, (cn, ka, kb) in enumerate([
                ("DynEa_minus_LeanR4", "R4_Dyn_M1_Ea", "Lean_R4"),
                ("DynEa_minus_FixedEa", "R4_Dyn_M1_Ea", "R4_Fixed_M1_Ea"),
                ("DynEa_minus_DynRot90", "R4_Dyn_M1_Ea", "R4_Dyn_M1_Rot90"),
                ("DynEa_minus_DynEdRand", "R4_Dyn_M1_Ea", "R4_Dyn_M1_Ed_rand"),
            ]):
                row[cn] = paired_masked_bootstrap(preds_full[ka], preds_full[kb], full_scenes, masks, SEED + 900 + s_i * 10 + ci)
            ecc_res[grp_key][sname] = row
            dr4 = row["DynEa_minus_LeanR4"]
            dfx = row["DynEa_minus_FixedEa"]
            drt = row["DynEa_minus_DynRot90"]
            if "mean3_diff" in dr4:
                print(
                    f"  [{sname:22s} N={dr4['n_total']:5d}] "
                    f"Dyn-R4={dr4['mean3_diff']*100:+5.2f}pp [{dr4['mean3_ci95_lo']*100:+5.2f},{dr4['mean3_ci95_hi']*100:+5.2f}] | "
                    f"Dyn-Fix={dfx['mean3_diff']*100:+5.2f}pp [{dfx['mean3_ci95_lo']*100:+5.2f},{dfx['mean3_ci95_hi']*100:+5.2f}] | "
                    f"Dyn-Rot={drt['mean3_diff']*100:+5.2f}pp [{drt['mean3_ci95_lo']*100:+5.2f},{drt['mean3_ci95_hi']*100:+5.2f}]",
                    flush=True,
                )

    # =========================================================================
    # PHASE 2C: REAL-TARGET +-20px OFF-CENTER STRESS, LAYERWISE TV & BG-GRAYING (3,600 CHIPS)
    # =========================================================================
    print("\n--- Real-Target ±20 px Off-Center Stress, Layerwise TV & Bg-Graying (3,600 Chips) ---", flush=True)
    sub36 = {sc: s2b.stratified_subset_indices(full_scenes[sc], 1200, SEED + 1200 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}

    sh20_scenes = {}
    sh20_preds = {ak: {} for ak in ARMS_ORDER}
    ltv_target = {}
    bg_gray = {ak: {"full": [], "box": [], "bg": []} for ak in ("Lean_R4", "R4_Fixed_M1_Ea", "R4_Dyn_M1_Ea")}

    rng_sh = np.random.default_rng(SEED + 1500)
    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        idx = sub36[sc]
        imgs_s = full_scenes[sc]["imgs"][idx]
        boxes_s = full_scenes[sc]["boxes"][idx]
        lbls_s = full_scenes[sc]["lbls"][idx]
        N = len(idx)

        # 1. Layerwise Attention TV & Pool TV on nominal 1,200 chips (Dyn M1_Ea)
        A24_n, _, _ = run_lean_r4_pass1(r4_enc, imgs_s, bp_mask_224, sorted_to_tid, device, cache_block=attn_start_star)
        _, _, dy_n, dx_n = attn_to_peak_shift(A24_n)
        cm_n = compute_m1_window_maps(imgs_s, dy_n, dx_n, m1_bank, device, SEED + 1600 + sc_i)
        dp_n = project_and_center_rev_maps(cm_n["Ea"], dy_n, dx_n)
        ltv_target[sc] = measure_r4_layerwise_attn_tv(
            r4_enc, imgs_s, dp_n, attn_start_star, a_rev_attn_star, a_rev_pool_star, bp_mask_224, device, max_n=600
        )

        # 2. ±20 px circular roll stress test (moves real clutter to center & real vehicle off-center!)
        imgs_20 = np.empty_like(imgs_s)
        for i in range(N):
            sy = 20 if (rng_sh.random() < 0.5) else -20
            sx = 20 if (rng_sh.random() < 0.5) else -20
            imgs_20[i] = np.roll(np.roll(imgs_s[i], sy, axis=0), sx, axis=1)
        sh20_scenes[sc] = {k: full_scenes[sc][k][idx] for k in ("lbls", "acqs", "pols", "deps", "cnames")}
        A24_20, L_r4_20, pre_20 = run_lean_r4_pass1(r4_enc, imgs_20, bp_mask_224, sorted_to_tid, device, cache_block=attn_start_star)
        sh20_preds["Lean_R4"][sc] = L_r4_20.argmax(1)
        _, _, dy_20, dx_20 = attn_to_peak_shift(A24_20)
        z0 = np.zeros(N, dtype=np.int64)
        cm_f20 = compute_m1_window_maps(imgs_20, z0, z0, m1_bank, device, SEED + 1700 + sc_i)
        cm_d20 = compute_m1_window_maps(imgs_20, dy_20, dx_20, m1_bank, device, SEED + 1800 + sc_i)
        for ak, dpm in [
            ("R4_Fixed_M1_LG", project_and_center_rev_maps(cm_f20["LG"], z0, z0)),
            ("R4_Fixed_M1_Ea", project_and_center_rev_maps(cm_f20["Ea"], z0, z0)),
            ("R4_Dyn_M1_LG", project_and_center_rev_maps(cm_d20["LG"], dy_20, dx_20)),
            ("R4_Dyn_M1_Ed_rand", project_and_center_rev_maps(cm_d20["Ed_rand"], dy_20, dx_20)),
            ("R4_Dyn_M1_Rot90", project_and_center_rev_maps(cm_d20["Rot90"], dy_20, dx_20)),
            ("R4_Dyn_M1_Ea", project_and_center_rev_maps(cm_d20["Ea"], dy_20, dx_20)),
        ]:
            lg_v, _ = forward_lean_r4_from_cache(
                r4_enc, pre_20, attn_start_star, dpm, attn_start_star, a_rev_attn_star, a_rev_pool_star, sorted_to_tid, device
            )
            sh20_preds[ak][sc] = lg_v.argmax(1)
        del pre_20

        # 3. Anti-Shortcut Background-Graying (Full / Box-Only / Bg-Only)
        bo = np.empty_like(imgs_s)
        bg = np.empty_like(imgs_s)
        for i in range(N):
            med = int(round(float(np.median(imgs_s[i]))))
            x1, y1, x2, y2 = boxes_s[i]
            b1 = np.full((128, 128), med, dtype=np.uint8)
            b1[y1:y2, x1:x2] = imgs_s[i, y1:y2, x1:x2]
            bo[i] = b1
            b2 = imgs_s[i].copy()
            b2[y1:y2, x1:x2] = med
            bg[i] = b2

        for ak in ("Lean_R4", "R4_Fixed_M1_Ea", "R4_Dyn_M1_Ea"):
            bg_gray[ak]["full"].append(float((preds_full[ak][sc][idx] == lbls_s).mean()))
        for mode_k, arr_m in [("box", bo), ("bg", bg)]:
            A24_m, L_m, pre_m = run_lean_r4_pass1(r4_enc, arr_m, bp_mask_224, sorted_to_tid, device, cache_block=attn_start_star)
            bg_gray["Lean_R4"][mode_k].append(float((L_m.argmax(1) == lbls_s).mean()))
            _, _, dy_m, dx_m = attn_to_peak_shift(A24_m)
            cm_fm = compute_m1_window_maps(arr_m, z0, z0, m1_bank, device, SEED + 1900 + sc_i)
            cm_dm = compute_m1_window_maps(arr_m, dy_m, dx_m, m1_bank, device, SEED + 1950 + sc_i)
            lg_fm, _ = forward_lean_r4_from_cache(
                r4_enc, pre_m, attn_start_star, project_and_center_rev_maps(cm_fm["Ea"], z0, z0),
                attn_start_star, a_rev_attn_star, a_rev_pool_star, sorted_to_tid, device
            )
            lg_dm, _ = forward_lean_r4_from_cache(
                r4_enc, pre_m, attn_start_star, project_and_center_rev_maps(cm_dm["Ea"], dy_m, dx_m),
                attn_start_star, a_rev_attn_star, a_rev_pool_star, sorted_to_tid, device
            )
            bg_gray["R4_Fixed_M1_Ea"][mode_k].append(float((lg_fm.argmax(1) == lbls_s).mean()))
            bg_gray["R4_Dyn_M1_Ea"][mode_k].append(float((lg_dm.argmax(1) == lbls_s).mean()))
            del pre_m
        torch.cuda.empty_cache()

        print(
            f"  [{sc:8s}] AttnTV={ltv_target[sc]['attn_tv_mean']*100:.2f}% PoolTV={ltv_target[sc]['pool_tv']*100:.2f}% | "
            f"±20px Stress: R4={(sh20_preds['Lean_R4'][sc]==lbls_s).mean()*100:.2f}% "
            f"Fix={(sh20_preds['R4_Fixed_M1_Ea'][sc]==lbls_s).mean()*100:.2f}% "
            f"Rot={(sh20_preds['R4_Dyn_M1_Rot90'][sc]==lbls_s).mean()*100:.2f}% "
            f"Dyn={(sh20_preds['R4_Dyn_M1_Ea'][sc]==lbls_s).mean()*100:.2f}%",
            flush=True,
        )

    res_sh20 = score_suite(sh20_scenes, sh20_preds, "REAL-TARGET ±20 px OFF-CENTER STRESS (3,600 CHIPS)")
    bg_gray_summary = {
        ak: {
            "full_mean_3scene": round(float(np.mean(d_g["full"])), 6),
            "box_only_mean_3scene": round(float(np.mean(d_g["box"])), 6),
            "bg_only_mean_3scene": round(float(np.mean(d_g["bg"])), 6),
        }
        for ak, d_g in bg_gray.items()
    }
    for ak, d_g in bg_gray_summary.items():
        print(f"  [Bg-Gray] {ak:16s}: Full={d_g['full_mean_3scene']*100:.2f}% | Box-Only={d_g['box_only_mean_3scene']*100:.2f}% | Bg-Only={d_g['bg_only_mean_3scene']*100:.2f}%", flush=True)

    # Save complete final report + publication figure
    report = {
        "meta": {
            "stage": "Stage 4A — Frozen Lean R4 + Dynamic-Window M1_MLP_v2 Direct 4-Arm Bridge",
            "evaluation_status_label": "Frozen Re-Evaluation on Previously Evaluated EOC_scene Target Benchmark (zero training, zero target tuning; single frozen Lean R4 + frozen M1_MLP_v2)",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "r4_checkpoint_path": str(R4_CKPT),
            "r4_checkpoint_sha256": r4_sha,
            "phase1_locked_config_sha256": d.sha(cfg_p),
            "phase1_pure_source_results_sha256": d.sha(p1_src_p),
            "seed": SEED,
            "source_access_pre_target": source_access_pre_target,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "phase0_unit_tests": unit_test_res,
        "phase1_locked_config": locked_cfg,
        "phase1_pure_source_master_test": src_test_res,
        "phase2_target_geometry_summary": {sc: meta_geom[sc]["summary"] for sc in ("factory", "urban", "woodland")},
        "phase2_target_full_77791": res_full_77k,
        "phase2_target_subset_12047": res_sub_12k,
        "phase2_eccentricity_stratification": ecc_res,
        "phase2_real_target_shift20_stress_3600": res_sh20,
        "phase2_layerwise_attn_tv_target": ltv_target,
        "phase2_anti_shortcut_bg_graying_3600": bg_gray_summary,
    }

    rep_p = OUT_DIR / "stage4a_lean_r4_dynamic_m1_report.json"
    d.save_json(rep_p, report)
    fig_p = OUT_DIR / "fig_stage4a_lean_r4_dynamic_m1.png"
    make_stage4a_figure(report, fig_p)

    print("\n" + "=" * 78)
    print(f"STAGE 4A COMPLETE in {(time.time()-t0)/60:.1f} min! Report -> {rep_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
