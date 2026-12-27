#!/usr/bin/env python3
"""
Stage 3A: Full 3-Seed Controlled Co-Training of Frozen M1_MLP_v2 with Full-Depth
          20-Block Attention + Pooling SIPC-HiViT-B (Pure Source -> Unified Frozen Target Re-Eval).

Strictly incorporates ALL reviewer decisions (2026-11-27 16:43):
  1. Full 3 paired seeds (SEEDS = [20261127, 20261128, 20261129]) x 3 arms = 9 models,
     ALL trained & frozen strictly on pure source (HARD ASSERT: total_target_reads == 0)
     BEFORE opening a single target file! (Zero target-conditioned continuation.)
  2. Architecture: Full-depth Key-Attention Bias across ALL 20 global blocks (blocks[10..29])
     + final token pooling. Block-10 Token-Energy Gate is REMOVED (deferred to separate ablation
     because blk.norm1 LayerNorm largely cancels positive scalar token scaling).
  3. Critical Fairness Fix: Freeze ONE shared set of injection strengths
     (a_rev_attn*, a_rev_pool*, a_tie_attn, a_tie_pool) strictly on pure-source master_val
     BEFORE Stage 3A training, and keep them NON-TRAINABLE identically across ALL 3 arms
     (Flat, M1_Ed_rand, M1_Ea) during both training and inference. This guarantees that
     (Ea_train + Ea_infer) vs (Flat_train + Ea_infer) isolates pure backbone co-adaptation!
  4. Shared Strong-Clutter Pure-Source Training Stream (bit-identical across all 3 arms per seed):
     15% clean / 20% ext-diffuse / 20% dir-std / 25% hard localized directional (Panel B family;
     Panel C oblique walls remain 100% SEALED unseen!) / 20% ext-real_bg, +-8 px shift,
     FreqPrep(0.02-0.30) + MixUp(0.6, p=0.70) + EMA(0.996), 10 epochs.
     Self-contained single cloud bank M1_MLP_v2: shared p_tie = M1_Ea[:, :, 2] across all arms.
  5. Phase 0 Bonus (target_reads == 0): Pure-Source SmallCar -> LargeTruck / X3000 Bright-Wall
     Amplitude-Sweep Falsification Probe (testing whether an entering bright wall shifts small-car
     logits toward X3000/LargeTruck, on both frozen S1 and Stage 3A co-trained models!).
  6. Separate Logging of Per-Layer Attention-Weight TV (blocks[10..29]) vs Final-Pooling TV,
     PLUS Pool-Only vs 20-Block Attn+Pool diagnostic on source & target!
  7. Phase 2 (Unified Post-Freeze Real Target Re-Evaluation on ALL 77,791 EOC_scene chips +
     12,047 parity subset + 3,600 Bg-Graying anti-shortcut + SmallCar/Sink counts), explicitly
     labeled as Frozen Re-Evaluation on Previously Evaluated EOC_scene Benchmark.
  8. Automatic per-seed & per-epoch checkpoint resume safety for uninterrupted local GPU runs.

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage3a_cotrain_3seed_20261127\
"""

import copy
import hashlib
import json
import math
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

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
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

for _p in (STAGE2F_DIR, STAGE2E_DIR, STAGE2D_DIR, STAGE2C_DIR, STAGE2_DIR, SARATRX_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stage2a1_data as d  # noqa: E402
import stage2a1_run as r2a1  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2d_oracle_reversal_gate as s2d  # noqa: E402
import stage2e_cloudhead_v2 as s2e  # noqa: E402
import stage2f_universal_beta_and_target as s2f  # noqa: E402

BASE_SEED = 20261127
SEEDS = [20261127, 20261128, 20261129]
ARM_SPECS = [
    ("Flat", "zero"),
    ("M1_Ed_rand", "Ed_rand"),
    ("M1_Ea", "Ea"),
]

EPOCHS = 10
BATCH_SIZE = 64
LR_BACKBONE = 1e-4
WD_BACKBONE = 0.05
EMA_DECAY = 0.996
MIXUP_ALPHA = 0.60
MIXUP_PROB = 0.70
SHIFT_RANGE = 8
N_BOOT = 2000

# Stage 2C frozen tie weights (kept tiny & identical across ALL arms!)
FIXED_A_TIE_ATTN = 0.0485
FIXED_A_TIE_POOL = 0.3336

# Pure-source Phase-0 20-block sweep grid (28 points, evaluated strictly on master_val Clean+A+B)
GRID_A_REV_ATTN = [0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.5]
GRID_A_REV_POOL = [4.0, 8.0, 11.2, 15.0]

RAND_SHIFTS = np.array([2, 3, 4, 5, 6], dtype=np.int64)
VALID_FULL = np.ones((128, 128), dtype=bool)
YY, XX = np.mgrid[0:128, 0:128].astype(np.float32)


# =============================================================================
# FAST M1-ONLY OBSERVATION FEATURE EXTRACTOR & INFERENCE (NO M2/ED4 OVERHEAD)
# =============================================================================
def strip_features_ea_edr(y_obs: np.ndarray, valid: np.ndarray, sr: int, sc: int):
    """Exact Stage 2E M1 border strip summaries for Ea and Ed_rand only (identical math to s2e)."""
    row_data, row_mask = y_obs[16:112], valid[16:112]
    col_data, col_mask = y_obs[:, 16:112].T, valid[:, 16:112].T

    def sides(a, m):
        items = []
        for band in (slice(0, 16), slice(112, 128), slice(4, 16), slice(112, 124)):
            v = a[:, band].reshape(8, -1)
            good = m[:, band].reshape(8, -1)
            items.append(d.summary(v, good, (0.75, 0.9)))
        return items

    rs, cs = sides(row_data, row_mask), sides(col_data, col_mask)
    gates = []
    for dim in (rs, cs):
        s = np.maximum(dim[0], dim[1])[:, -1]
        gates.extend([s.std(), s.max() - np.median(s), s.max() / (np.median(s) + 0.02)])
    gate = np.tile(np.array(gates, dtype=np.float32), (64, 1))

    rr, cc = np.indices((8, 8))
    rr, cc = rr.ravel(), cc.ravel()

    def ext(br, bc):
        def blend(v, b, position):
            w = position[:, None] / 7.0
            return np.hstack([(1.0 - w) * v[0][b] + w * v[1][b], (1.0 - w) * v[2][b] + w * v[3][b], np.maximum(v[0][b], v[1][b])])

        return np.hstack([blend(rs, br, cc), blend(cs, bc, rr)]).astype(np.float32)

    return ext(rr, cc), ext((rr + sr) % 8, (cc + sc) % 8), gate


def extract_m1_obs_fast(y1_u8: np.ndarray, valid: np.ndarray, sr: int, sc: int):
    """Exact M1 handcrafted features (lg, ea, edr, gate) for a single chip."""
    obs = y1_u8.astype(np.float64) / 255.0
    b, m = d.cell_array(y1_u8).astype(int), d.cell_array(valid)
    d1 = b[:, d.PAIR_I] - b[:, d.PAIR_J]
    good = m[:, d.PAIR_I] & m[:, d.PAIR_J]
    w = good.sum(axis=1)
    if w.min() <= 0:
        raise ValueError("Empty cell in valid mask")
    tie = ((d1 == 0) & good).sum(axis=1) / w
    rr, cc = np.indices((8, 8))
    local = np.column_stack(
        [
            d.summary(b / 255.0, m),
            d.summary(np.abs(d1) / 255.0, good),
            tie,
            ((b == 255) & m).sum(axis=1) / np.maximum(m.sum(axis=1), 1),
            ((b <= 1) & m).sum(axis=1) / np.maximum(m.sum(axis=1), 1),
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
            vals = obs[valid]
        glob.extend(
            [
                vals.mean(),
                vals.std(),
                *np.percentile(vals, [10, 25, 50, 75, 90, 95, 99]),
                np.mean(vals == 1.0),
                np.mean(vals <= 1.0 / 255.0),
            ]
        )
    g_vec = np.array(glob, dtype=np.float32)
    lg = np.column_stack([local, np.tile(g_vec, (64, 1))]).astype(np.float32)
    ea, edr, gate = strip_features_ea_edr(obs, valid, sr, sc)
    return lg, ea, edr, gate


@torch.no_grad()
def infer_m1_ea_edr(m1_bank: dict, lg: np.ndarray, ea: np.ndarray, edr: np.ndarray, gate: np.ndarray, device: torch.device):
    """
    Run frozen M1_MLP_v2 returning dict of (N, 64, 2) float16 cloud inputs [p_rev, shared_p_tie] for:
      - 'zero'    : [0,           M1_Ea_p_tie]
      - 'Ed_rand' : [M1_Ed_rand,  M1_Ea_p_tie]
      - 'Ea'      : [M1_Ea_p_rev, M1_Ea_p_tie]
    All 3 arms share the EXACT SAME p_tie = M1_Ea[:, :, 2]!
    """
    N = lg.shape[0]
    norm = m1_bank["norm"]
    x = torch.from_numpy(((lg.reshape(-1, lg.shape[-1]) - norm["lg"][0]) / norm["lg"][1]).astype(np.float32)).to(device)
    ea_t = torch.from_numpy(((ea.reshape(-1, ea.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    edr_t = torch.from_numpy(((edr.reshape(-1, edr.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    a_t = torch.from_numpy(((gate.reshape(-1, gate.shape[-1]) - norm["gate"][0]) / norm["gate"][1]).astype(np.float32)).to(device)

    def run_one(m_k: str, e_in: torch.Tensor):
        m = m1_bank["models"][m_k]
        T = m1_bank["meta"][m_k]["temperature"]
        ps = []
        for s in range(0, len(x), 16384):
            e = min(len(x), s + 16384)
            ps.append(torch.softmax(m(x[s:e], e_in[s:e], a_t[s:e]) / T, dim=1).cpu().numpy())
        return np.concatenate(ps, axis=0).reshape(N, 64, 3).astype(np.float32)

    p_ea = run_one("Ea", ea_t)
    p_edr = run_one("Ed_rand", edr_t)
    shared_tie = p_ea[:, :, 2]
    z = np.zeros_like(shared_tie)
    return {
        "zero": np.stack([z, shared_tie], axis=-1).astype(np.float16),
        "Ed_rand": np.stack([p_edr[:, :, 1], shared_tie], axis=-1).astype(np.float16),
        "Ea": np.stack([p_ea[:, :, 1], shared_tie], axis=-1).astype(np.float16),
    }


def compute_m1_clouds_for_u8(imgs_u8: np.ndarray, m1_bank: dict, device: torch.device, seed: int, valids: np.ndarray = None):
    """Compute M1 cloud pack {'zero', 'Ed_rand', 'Ea'} for an array of 128x128 uint8 chips."""
    N = len(imgs_u8)
    rng = np.random.default_rng(seed)
    rsh = rng.choice(RAND_SHIFTS, size=(N, 2))
    lg_a = ea_a = edr_a = gt_a = None
    for i in range(N):
        v = VALID_FULL if valids is None else valids[i]
        lg, ea, edr, gt = extract_m1_obs_fast(imgs_u8[i], v, int(rsh[i, 0]), int(rsh[i, 1]))
        if lg_a is None:
            lg_a = np.empty((N, *lg.shape), dtype=np.float32)
            ea_a = np.empty((N, *ea.shape), dtype=np.float32)
            edr_a = np.empty((N, *edr.shape), dtype=np.float32)
            gt_a = np.empty((N, *gt.shape), dtype=np.float32)
        lg_a[i], ea_a[i], edr_a[i], gt_a[i] = lg, ea, edr, gt
    return infer_m1_ea_edr(m1_bank, lg_a, ea_a, edr_a, gt_a, device)


# =============================================================================
# STAGE 3A MODEL: FULL-DEPTH 20-BLOCK SDPA KEY-BIAS + FIXED SHARED SCALARS
# =============================================================================
class SIPCHiViT_v3A(nn.Module):
    """
    Full-Depth 20-Block (blocks[10..29]) Interior-Centered Reliability Bias + Final Pooling.
    - NO Block-10 Token-Energy Gate (removed per LayerNorm analysis).
    - Fixed, NON-TRAINABLE shared scalars (a_rev_attn, a_tie_attn, a_rev_pool, a_tie_pool)
      pre-locked strictly on pure-source master_val, identical across Flat / Ed_rand / Ea!
    - Uses PyTorch 2.x F.scaled_dot_product_attention identically across all 3 arms (3x faster).
    """

    def __init__(
        self,
        base_backbone: nn.Module,
        W_proj: np.ndarray,
        a_rev_attn: float,
        a_tie_attn: float,
        a_rev_pool: float,
        a_tie_pool: float,
        attn_start_block: int = 10,
    ):
        super().__init__()
        self.backbone = copy.deepcopy(base_backbone)
        self.attn_start_block = int(attn_start_block)
        self.register_buffer("W_proj", torch.from_numpy(W_proj.astype(np.float32)))  # (196, 64)
        m_int = W_proj.sum(axis=1).astype(np.float32)
        self.register_buffer("M_int", torch.from_numpy(m_int))
        self.register_buffer("M_int_sum", torch.tensor(float(m_int.sum()), dtype=torch.float32))
        self.register_buffer("a_rev_attn", torch.tensor(float(a_rev_attn), dtype=torch.float32))
        self.register_buffer("a_tie_attn", torch.tensor(float(a_tie_attn), dtype=torch.float32))
        self.register_buffer("a_rev_pool", torch.tensor(float(a_rev_pool), dtype=torch.float32))
        self.register_buffer("a_tie_pool", torch.tensor(float(a_tie_pool), dtype=torch.float32))

    def _centered_cloud(self, cloud_p: torch.Tensor):
        p_rev_tok = torch.matmul(cloud_p[:, :, 0].float(), self.W_proj.T)
        p_tie_tok = torch.matmul(cloud_p[:, :, 1].float(), self.W_proj.T)
        mu_rev = (p_rev_tok * self.M_int).sum(dim=1, keepdim=True) / self.M_int_sum
        mu_tie = (p_tie_tok * self.M_int).sum(dim=1, keepdim=True) / self.M_int_sum
        dp_rev = self.M_int * (p_rev_tok - mu_rev)
        dp_tie = self.M_int * (p_tie_tok - mu_tie)
        return dp_rev, dp_tie

    @staticmethod
    def _forward_block_sdpa(blk, x: torch.Tensor, key_bias: torch.Tensor):
        h = blk.norm1(x)
        B, N, C = h.shape
        nh = blk.attn.num_heads
        hd = C // nh
        qkv = blk.attn.qkv(h).reshape(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dp = blk.attn.attn_drop.p if blk.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_bias.to(q.dtype), dropout_p=dp, scale=blk.attn.scale)
        out = out.transpose(1, 2).reshape(B, N, C)
        out = blk.attn.proj_drop(blk.attn.proj(out))
        x = x + blk.drop_path(out)
        x = x + blk.drop_path(blk.mlp(blk.norm2(x)))
        return x

    def forward(self, x_224: torch.Tensor, cloud_p: torch.Tensor, pool_only: bool = False):
        bb = self.backbone
        x = bb.patch_embed(x_224)
        for blk in bb.blocks[: -bb.num_main_blocks]:
            x = blk(x)
        x = x[..., 0, 0, :]
        if bb.ape:
            x = x + bb.absolute_pos_embed
        x = bb.pos_drop(x)

        dp_rev, dp_tie = self._centered_cloud(cloud_p)
        if pool_only:
            key_bias = (-self.a_tie_attn * dp_tie).unsqueeze(1).unsqueeze(2)
        else:
            key_bias = (-self.a_rev_attn * dp_rev - self.a_tie_attn * dp_tie).unsqueeze(1).unsqueeze(2)

        main_start = len(bb.blocks) - bb.num_main_blocks  # 10
        for bi in range(main_start, len(bb.blocks)):
            blk = bb.blocks[bi]
            if bi >= self.attn_start_block:
                x = self._forward_block_sdpa(blk, x, key_bias)
            else:
                x = blk(x, None, None)

        log_w = -self.a_rev_pool * dp_rev - self.a_tie_pool * dp_tie
        w = torch.softmax(log_w, dim=1).to(x.dtype)
        h = torch.sum(x * w.unsqueeze(-1), dim=1)
        return bb.head(bb.fc_norm(h))


@torch.no_grad()
def eval_v3a_logits(
    model: SIPCHiViT_v3A,
    imgs: np.ndarray,
    cp: np.ndarray,
    device: torch.device,
    bp_mask_224: torch.Tensor,
    pool_only: bool = False,
) -> np.ndarray:
    model.eval()
    N = len(imgs)
    out = np.empty((N, 40), dtype=np.float32)
    for s in range(0, N, 128):
        e = min(N, s + 128)
        x = s2c.prep_batch_x224(imgs[s:e], device, bp_mask_224)
        cp_b = torch.from_numpy(cp[s:e]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg = model(x, cp_b, pool_only=pool_only)
        out[s:e] = lg.float().cpu().numpy()
    return out


@torch.no_grad()
def measure_layerwise_attn_and_pool_tv(
    model: SIPCHiViT_v3A,
    imgs: np.ndarray,
    cp: np.ndarray,
    device: torch.device,
    bp_mask_224: torch.Tensor,
    max_n: int = 1024,
) -> dict:
    """
    Separately measures:
      1. Per-layer mean attention-weight TV(attn_with_rev_bias, attn_flat_tie_only) across blocks[10..29]
      2. Final-pooling TV(w_with_rev_bias, w_flat_tie_only)
    Directly verifies whether 20-layer attention bias genuinely redirects attention!
    """
    model.eval()
    bb = model.backbone
    N = min(len(imgs), max_n)
    idx = np.linspace(0, len(imgs) - 1, N, dtype=np.int64) if len(imgs) > N else np.arange(N)
    main_start = len(bb.blocks) - bb.num_main_blocks
    n_main = len(bb.blocks) - main_start
    layer_tv_sum = np.zeros(n_main, dtype=np.float64)
    pool_tv_sum = 0.0

    for s in range(0, N, 64):
        e = min(N, s + 64)
        sl = idx[s:e]
        x = s2c.prep_batch_x224(imgs[sl], device, bp_mask_224)
        cp_b = torch.from_numpy(cp[sl]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            dp_rev, dp_tie = model._centered_cloud(cp_b)
            kb_full = (-model.a_rev_attn * dp_rev - model.a_tie_attn * dp_tie).unsqueeze(1).unsqueeze(2)
            kb_flat = (-model.a_tie_attn * dp_tie).unsqueeze(1).unsqueeze(2)

            x = bb.patch_embed(x)
            for blk in bb.blocks[: -bb.num_main_blocks]:
                x = blk(x)
            x = x[..., 0, 0, :]
            if bb.ape:
                x = x + bb.absolute_pos_embed
            x = bb.pos_drop(x)

            for li, bi in enumerate(range(main_start, len(bb.blocks))):
                blk = bb.blocks[bi]
                h = blk.norm1(x)
                B, T, C = h.shape
                nh = blk.attn.num_heads
                qkv = blk.attn.qkv(h).reshape(B, T, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                scores = (q.float() * blk.attn.scale) @ k.float().transpose(-2, -1)
                a_full = torch.softmax(scores + kb_full.float(), dim=-1)
                a_flat = torch.softmax(scores + kb_flat.float(), dim=-1)
                tv_b = 0.5 * (a_full - a_flat).abs().sum(dim=-1).mean(dim=(1, 2))  # (B,)
                layer_tv_sum[li] += float(tv_b.sum().item())

                out = (a_full.to(v.dtype) @ v).transpose(1, 2).reshape(B, T, C)
                out = blk.attn.proj(out)
                x = x + out
                x = x + blk.mlp(blk.norm2(x))

            w_full = torch.softmax(-model.a_rev_pool * dp_rev - model.a_tie_pool * dp_tie, dim=1)
            w_flat = torch.softmax(-model.a_tie_pool * dp_tie, dim=1)
            pool_tv_sum += float((0.5 * (w_full - w_flat).abs().sum(dim=1)).sum().item())

    per_layer = [round(float(v / N), 5) for v in layer_tv_sum]
    return {
        "n_measured": int(N),
        "pool_tv": round(float(pool_tv_sum / N), 5),
        "attn_tv_mean_all20": round(float(np.mean(per_layer)), 5),
        "attn_tv_mean_early_10_16": round(float(np.mean(per_layer[0:7])), 5),
        "attn_tv_mean_mid_17_23": round(float(np.mean(per_layer[7:14])), 5),
        "attn_tv_mean_deep_24_29": round(float(np.mean(per_layer[14:20])), 5),
        "attn_tv_by_block_10_to_29": per_layer,
    }


# =============================================================================
# PHASE 0A: PURE-SOURCE SmallCar -> X3000 BRIGHT-WALL FALSIFICATION SWEEP
# =============================================================================
def build_smallcar_wall_sweep_pack(test_pack: dict, cls_names: list, m1_bank: dict, device: torch.device):
    """
    Pure-source falsifiable test of the reviewer's hypothesis:
    On clean master_test SmallCar chips (7 classes in SMALL_CAR_ZERO_GROUP), fix speckle phase,
    wall geometry, and 8-bit AGC encoding, and sweep ONLY side-entering bright-wall amplitude
    A_wall in [0.0, 0.5, 1.0, 2.0, 3.0, 4.5] * scale.
    """
    sm_set = set(s2b.SMALL_CAR_ZERO_GROUP)
    sel_k = [ki for ki, k in enumerate(test_pack["keys"]) if k[0] in sm_set]
    N = len(sel_k) * 4
    amps = [0.0, 0.5, 1.0, 2.0, 3.0, 4.5]

    lbls = np.empty(N, dtype=np.int64)
    acqs = []
    boxes = []
    # Pre-generate fixed per-chip geometry/phases
    rng = np.random.default_rng(BASE_SEED + 31000)
    base_data = []
    pos = 0
    for ki in sel_k:
        k = test_pack["keys"][ki]
        acq_s = "|".join(map(str, k[1:]))
        box = test_pack["boxes"][ki]
        for pi in range(4):
            y0 = test_pack["tifs"][ki, pi]
            A = np.power(np.maximum(y0.astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
            S = A * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
            scale = max(float(np.percentile(A, 95)), 0.05)
            # Fixed mild diffuse floor
            N_floor = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) * (0.08 * scale / math.sqrt(2.0))
            # Fixed side-entering sharp bright building wall (reaches from border into outer flank)
            side = int(rng.integers(4))
            u = XX if side < 2 else YY
            # Wall occupies u < wall_cut (left/top) or u > 127-wall_cut (right/bottom), cut in [28, 44]
            wall_cut = float(rng.uniform(28.0, 44.0))
            dist_in = (wall_cut - u) if (side % 2 == 0) else (u - (127.0 - wall_cut))
            wall_mask = 1.0 / (1.0 + np.exp(-dist_in / 3.5))
            tex = 0.55 + 0.45 * (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) / math.sqrt(2.0)
            W_unit = wall_mask * tex * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi))
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            base_data.append((S, scale, N_floor, W_unit, theta, wall_mask > 0.5))
            lbls[pos] = test_pack["lbls"][ki]
            acqs.append(acq_s)
            boxes.append(box)
            pos += 1

    sweep_packs = {}
    for amp in amps:
        imgs = np.empty((N, 128, 128), dtype=np.uint8)
        for i, (S, scale, N_floor, W_unit, theta, _) in enumerate(base_data):
            N_tot = N_floor + (amp * scale) * W_unit
            I_amp = np.abs(S + np.exp(1j * theta) * N_tot)
            den = max(float(np.percentile(I_amp, 99.5)), 1e-6)
            imgs[i] = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), 0.90)), 0, 255).astype(np.uint8)
        clouds = compute_m1_clouds_for_u8(imgs, m1_bank, device, seed=BASE_SEED + 31500 + int(amp * 100))
        # Mean M1_Ea p_rev on vehicle box vs wall outside box
        rev_veh, rev_wall = [], []
        for i in range(N):
            rv = clouds["Ea"][i, :, 0].astype(np.float32).reshape(8, 8)
            x1, y1, x2, y2 = boxes[i]
            mbox = np.zeros((8, 8), dtype=bool)
            for r in range(8):
                for c in range(8):
                    if max(16 + c * 12, x1) < min(16 + (c + 1) * 12, x2) and max(16 + r * 12, y1) < min(16 + (r + 1) * 12, y2):
                        mbox[r, c] = True
            wm_cell = base_data[i][5][16:112, 16:112].reshape(8, 12, 8, 12).mean(axis=(1, 3)) > 0.5
            mwall = wm_cell & (~mbox)
            if mbox.any():
                rev_veh.append(float(rv[mbox].mean()))
            if mwall.any():
                rev_wall.append(float(rv[mwall].mean()))
        sweep_packs[amp] = {
            "imgs": imgs,
            "clouds": clouds,
            "mean_p_rev_vehicle": round(float(np.mean(rev_veh)), 4) if rev_veh else 0.0,
            "mean_p_rev_wall": round(float(np.mean(rev_wall)), 4) if rev_wall else 0.0,
        }
    return {"amps": amps, "lbls": lbls, "acqs": np.array(acqs), "n_chips": N, "packs": sweep_packs}


def score_wall_sweep_logits(logits: np.ndarray, lbls: np.ndarray, cls_to_idx: dict):
    idx_x3 = cls_to_idx["SHACMAN_DeLong_X3000"]
    idx_lg = np.array([cls_to_idx[c] for c in sorted(s2b.LARGE_TRUCK_HIGH_GROUP)], dtype=np.int64)
    preds = logits.argmax(axis=1)
    true_l = logits[np.arange(len(lbls)), lbls]
    x3_l = logits[:, idx_x3]
    max_lg_l = logits[:, idx_lg].max(axis=1)
    return {
        "smallcar_top1": round(float((preds == lbls).mean()), 5),
        "pred_large_truck_frac": round(float(np.isin(preds, idx_lg).mean()), 5),
        "pred_x3000_frac": round(float((preds == idx_x3).mean()), 5),
        "mean_logit_x3000_minus_true": round(float((x3_l - true_l).mean()), 4),
        "mean_logit_max_largetruck_minus_true": round(float((max_lg_l - true_l).mean()), 4),
    }


# =============================================================================
# PHASE 0B: PURE-SOURCE 20-BLOCK FIXED INJECTION SCALE LOCK (master_val ONLY!)
# =============================================================================
@torch.no_grad()
def extract_pre10_tokens(model: s2c.SIPCHiViT_v2C, imgs: np.ndarray, device: torch.device, bp_mask_224: torch.Tensor) -> np.ndarray:
    model.eval()
    bb = model.backbone
    N = len(imgs)
    out = np.empty((N, 196, 512), dtype=np.float16)
    for s in range(0, N, 128):
        e = min(N, s + 128)
        x = s2c.prep_batch_x224(imgs[s:e], device, bp_mask_224)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            x = bb.patch_embed(x)
            for blk in bb.blocks[: -bb.num_main_blocks]:
                x = blk(x)
            x = x[..., 0, 0, :]
            if bb.ape:
                x = x + bb.absolute_pos_embed
            x = bb.pos_drop(x)
        out[s:e] = x.half().cpu().numpy()
    return out


@torch.no_grad()
def forward_from_pre10_20block(
    model: s2c.SIPCHiViT_v2C,
    pre10: np.ndarray,
    cp: np.ndarray,
    a_ra: float,
    a_ta: float,
    a_rp: float,
    a_tp: float,
    device: torch.device,
):
    model.eval()
    bb = model.backbone
    main_start = len(bb.blocks) - bb.num_main_blocks
    N = len(pre10)
    logits = np.empty((N, 40), dtype=np.float32)
    pool_tv_sum = 0.0
    for s in range(0, N, 128):
        e = min(N, s + 128)
        x = torch.from_numpy(pre10[s:e]).to(device, non_blocking=True)
        cp_b = torch.from_numpy(cp[s:e]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            dp_rev, dp_tie = model._centered_cloud(cp_b)
            kb = (-a_ra * dp_rev - a_ta * dp_tie).unsqueeze(1).unsqueeze(2)
            for bi in range(main_start, len(bb.blocks)):
                x = SIPCHiViT_v3A._forward_block_sdpa(bb.blocks[bi], x, kb)
            log_w = -a_rp * dp_rev - a_tp * dp_tie
            w = torch.softmax(log_w, dim=1)
            w0 = torch.softmax(-a_tp * dp_tie, dim=1)
            pool_tv_sum += float((0.5 * (w - w0).abs().sum(dim=1)).sum().item())
            h = torch.sum(x * w.to(x.dtype).unsqueeze(-1), dim=1)
            lg = bb.head(bb.fc_norm(h))
        logits[s:e] = lg.float().cpu().numpy()
    return logits, pool_tv_sum / N


def build_pure_source_panel_m1(pack: dict, panel_type: str, m1_bank: dict, device: torch.device, seed_off: int):
    """
    Build pure-source evaluation panel ('clean', 'panel_a_std', 'panel_b_hard_dir', 'panel_c_unseen')
    with M1 clouds {'zero', 'Ed_rand', 'Ea'} sharing M1_Ea p_tie.
    """
    rng = np.random.default_rng(BASE_SEED + seed_off)
    n_k = len(pack["keys"])
    N = n_k * 4
    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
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
                y1 = y0.copy()
            elif panel_type == "panel_a_std":
                y1 = s2c.native_coherent_perturb(
                    y0, fam, rng,
                    pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
                    pack["boxes"][d_ki] if d_ki >= 0 else None,
                    False, use_agc,
                )
            elif panel_type == "panel_b_hard_dir":
                y1 = s2d.native_hard_localized_directional(y0, rng, use_agc)
            elif panel_type == "panel_c_unseen":
                y1 = s2e.native_unseen_panel_c(
                    y0, pack["tifs"][d_ki, pi], pack["boxes"][d_ki], rng, use_agc
                )
            else:
                raise ValueError(panel_type)
            imgs[pos] = y1
            lbls[pos] = pack["lbls"][ki]
            acqs.append(acq_s)
            pos += 1
    clouds = compute_m1_clouds_for_u8(imgs, m1_bank, device, seed=BASE_SEED + seed_off + 777)
    return {"imgs": imgs, "lbls": lbls, "acqs": np.array(acqs), "clouds": clouds}


# =============================================================================
# SHARED STRONG-CLUTTER PURE-SOURCE TRAINING EPOCH GENERATOR
# =============================================================================
def materialize_stage3a_epoch(tr_pack: dict, m1_bank: dict, device: torch.device, ep_seed: int):
    """
    Bit-identical strong-clutter pure-source training epoch shared across Flat / M1_Ed_rand / M1_Ea:
      - 15% clean (50% pure AGC/gamma, 50% untouched)
      - 20% extended diffuse (sig in [0.05, 0.85]*scale)
      - 20% directional_std (Stage 2C standard directional)
      - 25% hard localized directional (Panel B family; Panel C oblique walls NEVER included!)
      - 20% extended real_bg (alpha in [0.10, 1.25]*scale from cross-acq source donor)
      - +-8 px zero-fill shift + frozen M1_MLP_v2 clouds {'zero', 'Ed_rand', 'Ea'} sharing M1_Ea p_tie.
    """
    rng = np.random.default_rng(ep_seed)
    n_k = len(tr_pack["keys"])
    N = n_k * 4
    order = rng.permutation(N)
    usable_d = [i for i in range(n_k) if tr_pack["usable_donor"][i]]
    acqs = [k[1:] for k in tr_pack["keys"]]

    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    rsh = rng.choice(RAND_SHIFTS, size=(N, 2))
    lg_a = ea_a = edr_a = gt_a = None

    for pos, idx_flat in enumerate(order):
        ki, pi = divmod(int(idx_flat), 4)
        y0 = tr_pack["tifs"][ki, pi]
        u = float(rng.random())
        use_agc = bool(rng.random() < 0.50)

        if u < 0.15:
            y1_raw = s2c.native_coherent_perturb(y0, "diffuse", rng, None, None, True, use_agc)
        elif u < 0.35:
            # Extended diffuse
            A = np.power(np.maximum(y0.astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
            S = A * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
            sc_s = max(float(np.percentile(A, 95)), 0.05)
            sig = float(np.exp(rng.uniform(math.log(0.05), math.log(0.85)))) * sc_s
            N_f = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) * (sig / math.sqrt(2.0))
            I_amp = np.abs(S + np.exp(1j * rng.uniform(0, 2 * math.pi)) * N_f)
            if use_agc:
                den = max(float(np.percentile(I_amp, rng.uniform(98.5, 99.95))), 1e-6)
                y1_raw = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), rng.uniform(0.75, 1.05))), 0, 255).astype(np.uint8)
            else:
                y1_raw = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), 0.88)), 0, 255).astype(np.uint8)
        elif u < 0.55:
            y1_raw = s2c.native_coherent_perturb(y0, "directional", rng, None, None, False, use_agc)
        elif u < 0.80:
            y1_raw = s2d.native_hard_localized_directional(y0, rng, use_agc)
        else:
            # Extended real_bg
            while True:
                d_ki = usable_d[int(rng.integers(len(usable_d)))]
                if acqs[d_ki] != acqs[ki]:
                    break
            A = np.power(np.maximum(y0.astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
            S = A * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
            sc_s = max(float(np.percentile(A, 95)), 0.05)
            x1, y1b, x2, y2b = tr_pack["boxes"][d_ki]
            du = tr_pack["tifs"][d_ki, pi]
            strips = [
                (y1b - 6, du[: max(0, y1b - 6), :]),
                (128 - y2b - 7, du[min(128, y2b + 7) :, :]),
                (x1 - 6, du[:, : max(0, x1 - 6)]),
                (128 - x2 - 7, du[:, min(128, x2 + 7) :]),
            ]
            cands = [st for w, st in strips if w >= 12]
            st = cands[int(rng.integers(len(cands)))]
            tiled = np.pad(st, ((128, 128), (128, 128)), mode="reflect")
            ry, rx = int(rng.integers(0, tiled.shape[0] - 127)), int(rng.integers(0, tiled.shape[1] - 127))
            B_amp = np.power(np.maximum(tiled[ry : ry + 128, rx : rx + 128].astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
            b_sc = max(float(np.percentile(B_amp, 95)), 0.03)
            alpha_bg = float(np.exp(rng.uniform(math.log(0.10), math.log(1.25))))
            N_f = (B_amp * (alpha_bg * sc_s / b_sc)) * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
            I_amp = np.abs(S + np.exp(1j * rng.uniform(0, 2 * math.pi)) * N_f)
            if use_agc:
                den = max(float(np.percentile(I_amp, rng.uniform(98.5, 99.95))), 1e-6)
                y1_raw = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), rng.uniform(0.75, 1.05))), 0, 255).astype(np.uint8)
            else:
                y1_raw = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), 0.88)), 0, 255).astype(np.uint8)

        dy = int(rng.integers(-SHIFT_RANGE, SHIFT_RANGE + 1))
        dx = int(rng.integers(-SHIFT_RANGE, SHIFT_RANGE + 1))
        y1_s = s2a2.shift_u8_zero_fill(y1_raw, dy, dx)
        v_s = s2a2.shift_u8_zero_fill(np.ones((128, 128), dtype=np.uint8), dy, dx).astype(bool)

        imgs[pos] = y1_s
        lbls[pos] = tr_pack["lbls"][ki]
        lg, ea, edr, gt = extract_m1_obs_fast(y1_s, v_s, int(rsh[pos, 0]), int(rsh[pos, 1]))
        if lg_a is None:
            lg_a = np.empty((N, *lg.shape), dtype=np.float32)
            ea_a = np.empty((N, *ea.shape), dtype=np.float32)
            edr_a = np.empty((N, *edr.shape), dtype=np.float32)
            gt_a = np.empty((N, *gt.shape), dtype=np.float32)
        lg_a[pos], ea_a[pos], edr_a[pos], gt_a[pos] = lg, ea, edr, gt

    clouds = infer_m1_ea_edr(m1_bank, lg_a, ea_a, edr_a, gt_a, device)
    pix_sha = hashlib.sha256(imgs.tobytes()).hexdigest()
    return imgs, lbls, clouds, pix_sha


def make_opt_sched_v3a(model: SIPCHiViT_v3A, total_steps: int, warmup_steps: int):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR_BACKBONE, weight_decay=WD_BACKBONE)

    def lr_fn(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)


def train_one_epoch_v3a(
    model: SIPCHiViT_v3A,
    ema_m: SIPCHiViT_v3A,
    opt,
    sched,
    imgs: np.ndarray,
    lbls: np.ndarray,
    cp: np.ndarray,
    device: torch.device,
    bp_mask_224: torch.Tensor,
    mix_seed: int,
):
    model.train()
    N = len(lbls)
    rng = np.random.default_rng(mix_seed)
    tot_loss, steps = 0.0, 0
    for s in range(0, N, BATCH_SIZE):
        e = min(N, s + BATCH_SIZE)
        if e - s < 2:
            continue
        x = s2c.prep_batch_x224(imgs[s:e], device, bp_mask_224)
        yb = torch.from_numpy(lbls[s:e]).to(device, non_blocking=True)
        cp_b = torch.from_numpy(cp[s:e]).to(device, non_blocking=True)

        use_mix = float(rng.random()) < MIXUP_PROB
        if use_mix:
            lam = float(rng.beta(MIXUP_ALPHA, MIXUP_ALPHA))
            perm = torch.from_numpy(rng.permutation(e - s)).to(device)
            x_in = lam * x + (1.0 - lam) * x[perm]
            cp_in = (lam * cp_b.float() + (1.0 - lam) * cp_b[perm].float()).half()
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
        s2c.update_ema_trainable(ema_m, model, EMA_DECAY)
        tot_loss += float(loss.item())
        steps += 1
    return tot_loss / max(1, steps)


def mv_opt(opt, dev):
    for st in opt.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(dev, non_blocking=True)


# =============================================================================
# 3-SEED PAIRED ACQUISITION-GROUPED BOOTSTRAP CONTRAST (EXACT WITHIN-SEED PAIRING)
# =============================================================================
def paired_3seed_scene_contrast(
    preds_a_list: list[dict],
    preds_b_list: list[dict],
    scene_packs: dict,
    seed: int,
    n_boot: int = N_BOOT,
) -> dict:
    """
    Computes exact paired within-scene acquisition-grouped bootstrap 95% CI for the
    3-seed mean accuracy difference mean_s [Acc(A_s) - Acc(B_s)]!
    Resamples acquisition groups jointly across ALL 3 seeds so acquisition variance is exact.
    """
    rng = np.random.default_rng(seed)
    n_seeds = len(preds_a_list)
    by_scene = {}
    scene_draws = {}

    for sc in ("factory", "urban", "woodland"):
        lbls = scene_packs[sc]["lbls"]
        acqs = scene_packs[sc]["acqs"]
        # Per-chip average paired diff across the 3 seeds: d_i = mean_s (1[A_s == y] - 1[B_s == y])
        diff_per_seed = []
        for si in range(n_seeds):
            ca = (preds_a_list[si][sc] == lbls).astype(np.float64)
            cb = (preds_b_list[si][sc] == lbls).astype(np.float64)
            diff_per_seed.append(ca - cb)
        d_bar = np.mean(diff_per_seed, axis=0)

        # Group by acquisition
        uniq, inv = np.unique(acqs, return_inverse=True)
        G = len(uniq)
        g_sum = np.bincount(inv, weights=d_bar, minlength=G)
        g_cnt = np.bincount(inv, minlength=G).astype(np.float64)
        obs_diff = float(g_sum.sum() / g_cnt.sum())

        idx_b = rng.integers(0, G, size=(n_boot, G))
        draws = g_sum[idx_b].sum(axis=1) / g_cnt[idx_b].sum(axis=1)
        scene_draws[sc] = draws
        by_scene[sc] = {
            "diff": round(obs_diff, 6),
            "ci95_lo": round(float(np.percentile(draws, 2.5)), 6),
            "ci95_hi": round(float(np.percentile(draws, 97.5)), 6),
            "per_seed_diffs": [round(float(arr.mean()), 6) for arr in diff_per_seed],
            "seed_sd": round(float(np.std([float(arr.mean()) for arr in diff_per_seed], ddof=1)), 6) if n_seeds > 1 else 0.0,
            "n_acqs": int(G),
        }

    mean_draws = (scene_draws["factory"] + scene_draws["urban"] + scene_draws["woodland"]) / 3.0
    per_seed_m3 = [
        round(
            (by_scene["factory"]["per_seed_diffs"][si] + by_scene["urban"]["per_seed_diffs"][si] + by_scene["woodland"]["per_seed_diffs"][si]) / 3.0,
            6,
        )
        for si in range(n_seeds)
    ]
    return {
        "mean_3scene_diff": round(float(np.mean(per_seed_m3)), 6),
        "mean_3scene_ci95_lo": round(float(np.percentile(mean_draws, 2.5)), 6),
        "mean_3scene_ci95_hi": round(float(np.percentile(mean_draws, 97.5)), 6),
        "per_seed_mean3_diffs": per_seed_m3,
        "seed_sd_mean3": round(float(np.std(per_seed_m3, ddof=1)), 6) if n_seeds > 1 else 0.0,
        "by_scene": by_scene,
    }


def smallcar_and_sink_diagnostics(preds_by_scene: dict, scene_packs: dict, cls_to_idx: dict) -> dict:
    """Computes SmallCar recall, LargeTruck confusion frac, X3000 & Hawtai sink counts on target scenes."""
    idx_x3 = cls_to_idx["SHACMAN_DeLong_X3000"]
    idx_hw = cls_to_idx["Hawtai_EV160B"]
    idx_lg = np.array([cls_to_idx[c] for c in sorted(s2b.LARGE_TRUCK_HIGH_GROUP)], dtype=np.int64)
    out = {}
    for sc in ("factory", "urban", "woodland"):
        pr = preds_by_scene[sc]
        lb = scene_packs[sc]["lbls"]
        cn = scene_packs[sc]["cnames"]
        m_sm = np.isin(cn, list(s2b.SMALL_CAR_ZERO_GROUP))
        out[sc] = {
            "n_smallcar": int(m_sm.sum()),
            "smallcar_recall": round(float((pr[m_sm] == lb[m_sm]).mean()), 5) if m_sm.any() else 0.0,
            "smallcar_as_largetruck_frac": round(float(np.isin(pr[m_sm], idx_lg).mean()), 5) if m_sm.any() else 0.0,
            "pred_x3000_frac": round(float((pr == idx_x3).mean()), 5),
            "pred_hawtai_frac": round(float((pr == idx_hw).mean()), 5),
        }
    out["mean_3scene_smallcar_recall"] = round(float(np.mean([out[s]["smallcar_recall"] for s in ("factory", "urban", "woodland")])), 5)
    return out


# =============================================================================
# PUBLICATION FIGURE (4 PANELS)
# =============================================================================
def make_stage3a_figure(report: dict, out_path: Path):
    plt.rcParams.update(
        {
            "font.size": 8.6,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "legend.fontsize": 7.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=180)
    fig.subplots_adjust(wspace=0.25, hspace=0.33, top=0.91, bottom=0.07, left=0.06, right=0.98)
    fig.suptitle(
        "Stage 3A: 3-Seed Full-Depth (20-Block) Co-Training of Frozen M1_MLP_v2 with SARATR-X HiViT-B",
        fontsize=12.0,
        fontweight="bold",
        y=0.965,
    )

    # Panel A: Pure-Source SmallCar -> X3000 / LargeTruck Wall Sweep Falsification
    ax = axes[0, 0]
    ws = report["phase0_smallcar_wall_probe"]
    amps = ws["amps"]
    s1_fl = [ws["frozen_S1"]["Flat"][str(a)]["mean_logit_x3000_minus_true"] for a in amps]
    s1_ea = [ws["frozen_S1"]["M1_Ea"][str(a)]["mean_logit_x3000_minus_true"] for a in amps]
    s3_fl = [ws["stage3a_3seed_mean"]["Flat"][str(a)]["mean_logit_x3000_minus_true"] for a in amps]
    s3_ea = [ws["stage3a_3seed_mean"]["M1_Ea"][str(a)]["mean_logit_x3000_minus_true"] for a in amps]
    ax.plot(amps, s1_fl, "o--", color="#6c757d", lw=1.6, label="Frozen S1 (Flat)")
    ax.plot(amps, s1_ea, "s--", color="#457b9d", lw=1.6, label="Frozen S1 (M1_Ea)")
    ax.plot(amps, s3_fl, "o-", color="#e76f51", lw=2.0, label="Stage 3A 3-Seed (Flat)")
    ax.plot(amps, s3_ea, "D-", color="#1d3557", lw=2.2, label="Stage 3A 3-Seed (M1_Ea)")
    ax.axhline(0.0, color="#222222", ls=":", lw=1.0)
    ax.set_xlabel("Side-Entering Bright Wall Amplitude (× scale)")
    ax.set_ylabel("Mean logit(X3000) − logit(True SmallCar)")
    ax.set_title("A. Pure-Source Falsification: Bright Wall → X3000 Logit Shift")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Pure-Source master_test Panels A / B / C (3-Seed Mean)
    ax = axes[0, 1]
    ps = report["phase1_source_3seed_summary"]["by_panel"]
    pkeys = ["clean", "panel_a_std", "panel_b_hard_dir", "panel_c_unseen"]
    plbls = ["Clean", "Panel A\n(Mild)", "Panel B\n(Hard Dir)", "Panel C\n(Unseen)"]
    x = np.arange(len(pkeys))
    w = 0.20
    a_specs = [
        ("Flat_tr__Flat_inf", "Flat + Flat", "#6c757d"),
        ("Flat_tr__Ea_inf", "Flat + Ea_inf", "#457b9d"),
        ("Ed_tr__Ed_inf", "Ed_rnd + Ed_rnd", "#e9c46a"),
        ("Ea_tr__Ea_inf", "Ea + Ea (Co-Tr)", "#1d3557"),
    ]
    for j, (ak, albl, col) in enumerate(a_specs):
        vals = [ps[p]["arms"][ak]["mean_top1"] * 100 for p in pkeys]
        sds = [ps[p]["arms"][ak]["sd_top1"] * 100 for p in pkeys]
        ax.bar(x + (j - 1.5) * w, vals, width=w, yerr=sds, capsize=2.2, color=col, label=albl)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Pure-Source master_test Top-1 (%)")
    ax.set_title("B. Pure-Source 3-Seed Mean ± SD (Panel C 100% Unseen)")
    ax.legend(loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Full 77,791 Real Target Paired 3-Seed Contrasts (Acq-Grouped 95% CI)
    ax = axes[1, 0]
    tc = report["phase2_target_full_77791"]["contrasts_3seed"]
    c_list = [
        ("Ea_minus_FlatTrainEaInf", "Co-Train Net:\n(Ea+Ea) − (Flat+Ea)"),
        ("Ea_minus_Flat", "Total SIPC:\n(Ea+Ea) − (Flat+Flat)"),
        ("Ea_minus_EdRand", "Alignment (Co-Tr):\n(Ea+Ea) − (Ed+Ed)"),
        ("Ea_minus_EaTrainEdInf", "Alignment (Swap):\n(Ea+Ea) − (Ea+Ed)"),
        ("Ea_minus_S0", "vs Stage 2C S0:\n(Ea+Ea) − S0_GAP"),
        ("Flat_minus_S0", "Strong Stream Only:\n(Flat+Flat) − S0_GAP"),
    ]
    yc = np.arange(len(c_list))
    diffs = [tc[k]["mean_3scene_diff"] * 100 for k, _ in c_list]
    el = [(tc[k]["mean_3scene_diff"] - tc[k]["mean_3scene_ci95_lo"]) * 100 for k, _ in c_list]
    eh = [(tc[k]["mean_3scene_ci95_hi"] - tc[k]["mean_3scene_diff"]) * 100 for k, _ in c_list]
    cols = ["#2a9d8f" if tc[k]["mean_3scene_ci95_lo"] > 0 else ("#e63946" if tc[k]["mean_3scene_ci95_hi"] < 0 else "#457b9d") for k, _ in c_list]
    ax.axvline(0.0, color="#222222", ls="--", lw=1.0)
    ax.errorbar(diffs, yc, xerr=[el, eh], fmt="o", color="#111111", ecolor="#444444", elinewidth=1.4, capsize=3.0, zorder=5)
    ax.scatter(diffs, yc, c=cols, s=42, zorder=6)
    for yi, (k, _) in enumerate(c_list):
        dval = diffs[yi]
        ax.text(tc[k]["mean_3scene_ci95_hi"] * 100 + 0.08, yi, f"{dval:+.2f}pp", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in c_list], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("3-Seed Mean 3-Scene ΔTop-1 (pp, Acq-Grouped 95% CI)")
    ax.set_title("C. Full 77,791 Real Target Paired Contrasts (3 Seeds)")
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Layerwise Attention TV Across blocks[10..29] on Real Target Scenes
    ax = axes[1, 1]
    ltv = report["phase2_layerwise_attn_tv_target"]
    blocks = np.arange(10, 30)
    for sc, col, lbl in [("factory", "#457b9d", "Factory"), ("urban", "#e76f51", "Urban"), ("woodland", "#2a9d8f", "Woodland")]:
        arr = ltv[sc]["mean_3seed_by_block_10_to_29"]
        ptv = ltv[sc]["mean_3seed_pool_tv"]
        ax.plot(blocks, np.array(arr) * 100, marker="o", ms=3.8, lw=1.8, color=col, label=f"{lbl} Attn TV (Pool TV={ptv*100:.1f}%)")
    ax.set_xticks(np.arange(10, 30, 2))
    ax.set_xlabel("Global Transformer Block Index (blocks[10..29])")
    ax.set_ylabel("Mean Attention-Weight TV Displacement (%)")
    ax.set_title("D. Real-Target Layerwise Attention TV vs Final-Pooling TV")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 3A figure -> {out_path}", flush=True)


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
    print("STAGE 3A: 3-SEED FULL-DEPTH (20-BLOCK) CO-TRAINING OF M1_MLP_v2 + HiViT-B")
    print(f"Device: {torch.cuda.get_device_name(0)} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # 1. Pure-source master split & native .tif preload (target_reads == 0)
    ms = d.base.build_master_split(np.random.default_rng(BASE_SEED))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    tif_splits = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    m1_bank = s2f.load_frozen_m1_bank(STAGE2E_DIR / "M1_MLP_v2", device)
    W_proj = s2a2.build_cell_to_token_projection()
    base_bb = s2a2.build_base_saratrx_hivit()
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)

    # Load frozen S1 (Stage 2C) for Phase 0A & 0B pure-source calibration
    ck_s1 = torch.load(STAGE2C_DIR / "S1_strong_sipc_ea.pt", map_location=device, weights_only=False)
    m_s1_ref = s2c.SIPCHiViT_v2C(base_bb, use_cloud=True, W_proj=W_proj).to(device)
    m_s1_ref.load_state_dict(ck_s1["state_dict"])
    m_s1_ref.eval()

    # Build fixed pure-source validation panels (Clean, A, B ONLY — Panel C 100% SEALED OUT!)
    print("\nBuilding pure-source master_val (Clean/A/B) & master_test (Clean/A/B/C) panels...", flush=True)
    val_panels = {
        "clean": build_pure_source_panel_m1(tif_splits["val"], "clean", m1_bank, device, 111000),
        "panel_a_std": build_pure_source_panel_m1(tif_splits["val"], "panel_a_std", m1_bank, device, 112000),
        "panel_b_hard_dir": build_pure_source_panel_m1(tif_splits["val"], "panel_b_hard_dir", m1_bank, device, 113000),
    }
    test_panels = {
        "clean": build_pure_source_panel_m1(tif_splits["test"], "clean", m1_bank, device, 121000),
        "panel_a_std": build_pure_source_panel_m1(tif_splits["test"], "panel_a_std", m1_bank, device, 122000),
        "panel_b_hard_dir": build_pure_source_panel_m1(tif_splits["test"], "panel_b_hard_dir", m1_bank, device, 123000),
        "panel_c_unseen": build_pure_source_panel_m1(tif_splits["test"], "panel_c_unseen", m1_bank, device, 124000),
    }
    assert d.base.AUDIT.target_reads == 0

    # =========================================================================
    # PHASE 0A: PURE-SOURCE SmallCar -> X3000 BRIGHT-WALL SWEEP (FROZEN S1)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 0A: Pure-Source SmallCar -> LargeTruck / X3000 Bright-Wall Falsification")
    print("=" * 78, flush=True)
    wall_sweep = build_smallcar_wall_sweep_pack(tif_splits["test"], cls_names, m1_bank, device)
    wall_probe_res = {
        "n_smallcar_chips": wall_sweep["n_chips"],
        "amps": wall_sweep["amps"],
        "cloud_p_rev_by_amp": {
            str(a): {
                "mean_p_rev_vehicle": wall_sweep["packs"][a]["mean_p_rev_vehicle"],
                "mean_p_rev_wall": wall_sweep["packs"][a]["mean_p_rev_wall"],
            }
            for a in wall_sweep["amps"]
        },
        "frozen_S1": {"Flat": {}, "M1_Ea": {}},
    }
    for amp in wall_sweep["amps"]:
        pk = wall_sweep["packs"][amp]
        p24, _ = s2d.extract_pre24_and_final_tokens(m_s1_ref, pk["imgs"], device, bp_mask_224)
        stie = pk["clouds"]["Ea"][:, :, 1].astype(np.float32)
        lg_fl, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m_s1_ref, p24, np.zeros_like(stie), stie, 0.0, True, device)
        lg_ea, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m_s1_ref, p24, pk["clouds"]["Ea"][:, :, 0].astype(np.float32), stie, 4.0, True, device)
        r_fl = score_wall_sweep_logits(lg_fl, wall_sweep["lbls"], cls_to_idx)
        r_ea = score_wall_sweep_logits(lg_ea, wall_sweep["lbls"], cls_to_idx)
        wall_probe_res["frozen_S1"]["Flat"][str(amp)] = r_fl
        wall_probe_res["frozen_S1"]["M1_Ea"][str(amp)] = r_ea
        print(
            f"  [Wall A={amp:3.1f}x] p_rev(veh/wall)={pk['mean_p_rev_vehicle']:.3f}/{pk['mean_p_rev_wall']:.3f} | "
            f"S1 Flat: Rec={r_fl['smallcar_top1']*100:5.1f}% LgTrk={r_fl['pred_large_truck_frac']*100:4.1f}% X3={r_fl['pred_x3000_frac']*100:4.1f}% dL(X3-y)={r_fl['mean_logit_x3000_minus_true']:+5.2f} | "
            f"M1_Ea: Rec={r_ea['smallcar_top1']*100:5.1f}% LgTrk={r_ea['pred_large_truck_frac']*100:4.1f}% X3={r_ea['pred_x3000_frac']*100:4.1f}% dL={r_ea['mean_logit_x3000_minus_true']:+5.2f}",
            flush=True,
        )
        del p24

    # =========================================================================
    # PHASE 0B: PURE-SOURCE 20-BLOCK FIXED SCALE LOCK (master_val Clean/A/B ONLY!)
    # =========================================================================
    cfg_path = OUT_DIR / "phase0_locked_config.json"
    if cfg_path.exists():
        locked_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        a_rev_attn_star = float(locked_cfg["locked_scalars"]["a_rev_attn"])
        a_rev_pool_star = float(locked_cfg["locked_scalars"]["a_rev_pool"])
        print(f"\n[RESUME] Loaded existing Phase 0B locked scalars: a_rev_attn={a_rev_attn_star}, a_rev_pool={a_rev_pool_star}", flush=True)
    else:
        print("\n" + "=" * 78)
        print("PHASE 0B: Pure-Source 20-Block Fixed Scale Lock (master_val Clean+A+B, target_reads=0)")
        print("=" * 78, flush=True)
        t_p0 = time.time()
        val_pre10 = {pk: extract_pre10_tokens(m_s1_ref, val_panels[pk]["imgs"], device, bp_mask_224) for pk in ("clean", "panel_a_std", "panel_b_hard_dir")}
        sweep_rows = []
        best_tuple = (-1.0, -1e9, 2.0, 8.0)

        # Reference Flat on master_val
        flat_accs = {}
        for pk in ("clean", "panel_a_std", "panel_b_hard_dir"):
            lg_f, _ = forward_from_pre10_20block(
                m_s1_ref, val_pre10[pk], val_panels[pk]["clouds"]["zero"],
                0.0, FIXED_A_TIE_ATTN, 0.0, FIXED_A_TIE_POOL, device,
            )
            flat_accs[pk] = float((lg_f.argmax(1) == val_panels[pk]["lbls"]).mean())
        print(f"  Val Flat baseline (Clean/A/B): {flat_accs['clean']*100:.2f}% / {flat_accs['panel_a_std']*100:.2f}% / {flat_accs['panel_b_hard_dir']*100:.2f}% (Mean={np.mean(list(flat_accs.values()))*100:.2f}%)", flush=True)

        for a_ra in GRID_A_REV_ATTN:
            for a_rp in GRID_A_REV_POOL:
                accs, mars, tvs = {}, {}, {}
                for pk in ("clean", "panel_a_std", "panel_b_hard_dir"):
                    lg_v, tv_v = forward_from_pre10_20block(
                        m_s1_ref, val_pre10[pk], val_panels[pk]["clouds"]["Ea"],
                        a_ra, FIXED_A_TIE_ATTN, a_rp, FIXED_A_TIE_POOL, device,
                    )
                    cv, mv = s2d.score_logits(lg_v, val_panels[pk]["lbls"])
                    accs[pk], mars[pk], tvs[pk] = float(cv.mean()), float(mv.mean()), float(tv_v)
                m_acc = float(np.mean(list(accs.values())))
                m_mar = float(np.mean(list(mars.values())))
                m_tv = float(np.mean(list(tvs.values())))
                sweep_rows.append(
                    {
                        "a_rev_attn": a_ra,
                        "a_rev_pool": a_rp,
                        "mean3_val_top1": round(m_acc, 6),
                        "mean3_val_margin": round(m_mar, 6),
                        "mean3_pool_tv": round(m_tv, 5),
                        "by_panel_val_top1": {k: round(v, 6) for k, v in accs.items()},
                    }
                )
                # Non-degenerate TV guard (<= 0.45) so weights never collapse to 1-token Dirac delta
                if m_tv <= 0.45 and ((m_acc > best_tuple[0] + 1e-9) or (abs(m_acc - best_tuple[0]) <= 1e-9 and m_mar > best_tuple[1])):
                    best_tuple = (m_acc, m_mar, a_ra, a_rp)

        a_rev_attn_star = float(best_tuple[2])
        a_rev_pool_star = float(best_tuple[3])
        del val_pre10
        torch.cuda.empty_cache()

        assert d.base.AUDIT.target_reads == 0
        locked_cfg = {
            "locked_scalars": {
                "a_rev_attn": a_rev_attn_star,
                "a_tie_attn": FIXED_A_TIE_ATTN,
                "a_rev_pool": a_rev_pool_star,
                "a_tie_pool": FIXED_A_TIE_POOL,
                "attn_start_block": 10,
                "block10_token_energy_gate": False,
                "scalars_trainable": False,
            },
            "val_flat_ref_top1": {k: round(v, 6) for k, v in flat_accs.items()},
            "best_val_mean3_top1": round(best_tuple[0], 6),
            "sweep_grid_28pts": sweep_rows,
            "source_access_audit": d.base.AUDIT.summary(),
            "elapsed_sec": round(time.time() - t_p0, 1),
        }
        d.save_json(cfg_path, locked_cfg)
        print(
            f"  [LOCKED 20-BLOCK SCALARS ({time.time()-t_p0:.1f}s)] "
            f"a_rev_attn*={a_rev_attn_star:.2f}, a_rev_pool*={a_rev_pool_star:.2f} | "
            f"Val Mean3={best_tuple[0]*100:.2f}% vs Flat={np.mean(list(flat_accs.values()))*100:.2f}% | "
            f"sha={d.sha(cfg_path)[:16]}..., target_reads=0",
            flush=True,
        )

    # Free frozen S1 ref before Phase 1 training
    del m_s1_ref
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 1: FULL 3-SEED x 3-ARM PURE-SOURCE CO-TRAINING (target_reads == 0!)
    # =========================================================================
    n_tr = len(tif_splits["train"]["keys"]) * 4
    steps_per_ep = n_tr // BATCH_SIZE + (1 if (n_tr % BATCH_SIZE) >= 2 else 0)
    seed_manifests = []

    for si, sd in enumerate(SEEDS):
        man_p = OUT_DIR / f"seed{sd}_frozen_manifest.json"
        if man_p.exists():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            all_ok = all(
                (OUT_DIR / f"seed{sd}_{aname}.pt").exists()
                and d.sha(OUT_DIR / f"seed{sd}_{aname}.pt") == man["checkpoint_hashes"][aname]
                for aname, _ in ARM_SPECS
            )
            if all_ok:
                print(f"\n[RESUME] Seed {sd} ({si+1}/{len(SEEDS)}) already frozen & SHA-256 verified -> skipping training!", flush=True)
                seed_manifests.append(man)
                continue

        t_sd = time.time()
        print("\n" + "=" * 78)
        print(f"PHASE 1 — SEED {sd} ({si+1}/{len(SEEDS)}): 3-Arm Co-Training (Flat / M1_Ed_rand / M1_Ea)")
        print(f"  Locked scalars: a_rev_attn={a_rev_attn_star}, a_rev_pool={a_rev_pool_star} (NON-TRAINABLE)")
        print(f"  Pure source ONLY | target_reads={d.base.AUDIT.target_reads}")
        print("=" * 78, flush=True)

        states = {}
        for aname, ck_key in ARM_SPECS:
            torch.manual_seed(sd)
            m = SIPCHiViT_v3A(
                base_bb, W_proj,
                a_rev_attn=a_rev_attn_star,
                a_tie_attn=FIXED_A_TIE_ATTN,
                a_rev_pool=a_rev_pool_star,
                a_tie_pool=FIXED_A_TIE_POOL,
                attn_start_block=10,
            )
            em = copy.deepcopy(m)
            opt, sched = make_opt_sched_v3a(m, EPOCHS * steps_per_ep, steps_per_ep)
            states[aname] = {
                "ck_key": ck_key,
                "m": m,
                "em": em,
                "opt": opt,
                "sched": sched,
                "best": -1.0,
                "best_ep": 0,
                "ckpt": OUT_DIR / f"seed{sd}_{aname}.pt",
                "hist": [],
            }

        # Check mid-seed epoch resume checkpoint
        res_p = OUT_DIR / f"seed{sd}_resume_ep.pt"
        start_ep = 1
        ep_pix_hashes = []
        if res_p.exists():
            rc = torch.load(res_p, map_location="cpu", weights_only=False)
            start_ep = int(rc["completed_epoch"]) + 1
            ep_pix_hashes = list(rc["ep_pix_hashes"])
            for aname, _ in ARM_SPECS:
                st = states[aname]
                st["m"].load_state_dict(rc["arms"][aname]["m"])
                st["em"].load_state_dict(rc["arms"][aname]["em"])
                st["opt"].load_state_dict(rc["arms"][aname]["opt"])
                st["sched"].load_state_dict(rc["arms"][aname]["sched"])
                st["best"] = rc["arms"][aname]["best"]
                st["best_ep"] = rc["arms"][aname]["best_ep"]
                st["hist"] = rc["arms"][aname]["hist"]
            print(f"  [RESUME MID-SEED] Resuming Seed {sd} from epoch {start_ep}/{EPOCHS}", flush=True)

        for ep in range(start_ep, EPOCHS + 1):
            te0 = time.time()
            ep_seed = sd * 100 + 5000 + ep
            imgs_ep, lbls_ep, clouds_ep, pix_sha = materialize_stage3a_epoch(tif_splits["train"], m1_bank, device, ep_seed)
            ep_pix_hashes.append(pix_sha)
            t_gen = time.time() - te0

            for aname, _ in ARM_SPECS:
                st = states[aname]
                st["m"].to(device)
                st["em"].to(device)
                mv_opt(st["opt"], device)
                loss = train_one_epoch_v3a(
                    st["m"], st["em"], st["opt"], st["sched"],
                    imgs_ep, lbls_ep, clouds_ep[st["ck_key"]],
                    device, bp_mask_224, mix_seed=sd * 100 + 9000 + ep,
                )
                if ep in (4, 6, 8, 9, 10):
                    vc = float((eval_v3a_logits(st["em"], val_panels["clean"]["imgs"], val_panels["clean"]["clouds"][st["ck_key"]], device, bp_mask_224).argmax(1) == val_panels["clean"]["lbls"]).mean())
                    va = float((eval_v3a_logits(st["em"], val_panels["panel_a_std"]["imgs"], val_panels["panel_a_std"]["clouds"][st["ck_key"]], device, bp_mask_224).argmax(1) == val_panels["panel_a_std"]["lbls"]).mean())
                    vb = float((eval_v3a_logits(st["em"], val_panels["panel_b_hard_dir"]["imgs"], val_panels["panel_b_hard_dir"]["clouds"][st["ck_key"]], device, bp_mask_224).argmax(1) == val_panels["panel_b_hard_dir"]["lbls"]).mean())
                    obj = (vc + va + vb) / 3.0
                    st["hist"].append({"ep": ep, "loss": round(loss, 4), "val_clean": round(vc, 5), "val_a": round(va, 5), "val_b": round(vb, 5), "val_obj": round(obj, 5)})
                    if obj > st["best"]:
                        st["best"], st["best_ep"] = obj, ep
                        torch.save(
                            {
                                "state_dict": {k: v.cpu() for k, v in st["em"].state_dict().items()},
                                "seed": sd,
                                "arm": aname,
                                "cloud_key": st["ck_key"],
                                "epoch": ep,
                                "val_obj": round(obj, 6),
                                "locked_scalars": locked_cfg["locked_scalars"],
                            },
                            st["ckpt"],
                        )
                st["m"].cpu()
                st["em"].cpu()
                mv_opt(st["opt"], torch.device("cpu"))
                torch.cuda.empty_cache()

            # Save atomic mid-seed resume checkpoint after every epoch
            torch.save(
                {
                    "completed_epoch": ep,
                    "ep_pix_hashes": ep_pix_hashes,
                    "arms": {
                        an: {
                            "m": states[an]["m"].state_dict(),
                            "em": states[an]["em"].state_dict(),
                            "opt": states[an]["opt"].state_dict(),
                            "sched": states[an]["sched"].state_dict(),
                            "best": states[an]["best"],
                            "best_ep": states[an]["best_ep"],
                            "hist": states[an]["hist"],
                        }
                        for an, _ in ARM_SPECS
                    },
                },
                res_p,
            )

            if ep in (1, 4, 6, 8, 9, 10):
                if states["Flat"]["hist"]:
                    msg = " | ".join(f"{an}:{states[an]['hist'][-1]['val_obj']*100:.2f}%(B={states[an]['hist'][-1]['val_b']*100:.1f})" for an, _ in ARM_SPECS)
                else:
                    msg = "warmup/early"
                print(f"  [Seed {sd} ep {ep:2d}/{EPOCHS}] gen={t_gen:.1f}s tot={time.time()-te0:.1f}s | {msg}", flush=True)

        # Free training states before loading best frozen EMA checkpoints for pure-source test eval
        best_meta = {an: {"best_ep": states[an]["best_ep"], "best_val_obj": round(states[an]["best"], 6), "hist": states[an]["hist"]} for an, _ in ARM_SPECS}
        del states
        torch.cuda.empty_cache()

        # Verify pure-source health on master_test (Clean, Panel A, Panel B, Sealed Unseen Panel C)
        frozen_m = {}
        ckpt_hashes = {}
        for aname, _ in ARM_SPECS:
            p_ck = OUT_DIR / f"seed{sd}_{aname}.pt"
            ckpt_hashes[aname] = d.sha(p_ck)
            ck = torch.load(p_ck, map_location=device, weights_only=False)
            m = SIPCHiViT_v3A(
                base_bb, W_proj,
                a_rev_attn=a_rev_attn_star,
                a_tie_attn=FIXED_A_TIE_ATTN,
                a_rev_pool=a_rev_pool_star,
                a_tie_pool=FIXED_A_TIE_POOL,
                attn_start_block=10,
            ).to(device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            frozen_m[aname] = m

        src_test_sd = {}
        print(f"\n  --- Seed {sd} Pure-Source master_test Health Check (target_reads={d.base.AUDIT.target_reads}) ---", flush=True)
        for pk in ("clean", "panel_a_std", "panel_b_hard_dir", "panel_c_unseen"):
            tp = test_panels[pk]
            lgs = {
                "Flat_tr__Flat_inf": eval_v3a_logits(frozen_m["Flat"], tp["imgs"], tp["clouds"]["zero"], device, bp_mask_224, False),
                "Flat_tr__Ea_inf": eval_v3a_logits(frozen_m["Flat"], tp["imgs"], tp["clouds"]["Ea"], device, bp_mask_224, False),
                "Ed_tr__Ed_inf": eval_v3a_logits(frozen_m["M1_Ed_rand"], tp["imgs"], tp["clouds"]["Ed_rand"], device, bp_mask_224, False),
                "Ea_tr__Ed_inf": eval_v3a_logits(frozen_m["M1_Ea"], tp["imgs"], tp["clouds"]["Ed_rand"], device, bp_mask_224, False),
                "Ea_tr__Ea_inf": eval_v3a_logits(frozen_m["M1_Ea"], tp["imgs"], tp["clouds"]["Ea"], device, bp_mask_224, False),
                "Ea_tr__Ea_PoolOnly": eval_v3a_logits(frozen_m["M1_Ea"], tp["imgs"], tp["clouds"]["Ea"], device, bp_mask_224, True),
            }
            accs = {k: round(float((v.argmax(1) == tp["lbls"]).mean()), 6) for k, v in lgs.items()}
            c_cotr = s2d.paired_contrast_full(lgs["Ea_tr__Ea_inf"], lgs["Flat_tr__Ea_inf"], tp["lbls"], tp["acqs"], sd + 11)
            c_flat = s2d.paired_contrast_full(lgs["Ea_tr__Ea_inf"], lgs["Flat_tr__Flat_inf"], tp["lbls"], tp["acqs"], sd + 12)
            c_ed = s2d.paired_contrast_full(lgs["Ea_tr__Ea_inf"], lgs["Ed_tr__Ed_inf"], tp["lbls"], tp["acqs"], sd + 13)
            c_swap = s2d.paired_contrast_full(lgs["Ea_tr__Ea_inf"], lgs["Ea_tr__Ed_inf"], tp["lbls"], tp["acqs"], sd + 14)
            c_20vP = s2d.paired_contrast_full(lgs["Ea_tr__Ea_inf"], lgs["Ea_tr__Ea_PoolOnly"], tp["lbls"], tp["acqs"], sd + 15)
            tv_m = measure_layerwise_attn_and_pool_tv(frozen_m["M1_Ea"], tp["imgs"], tp["clouds"]["Ea"], device, bp_mask_224, max_n=1024)
            src_test_sd[pk] = {
                "top1": accs,
                "Ea_minus_FlatTrainEaInf": c_cotr,
                "Ea_minus_Flat": c_flat,
                "Ea_minus_EdRand": c_ed,
                "Ea_minus_EaTrainEdInf": c_swap,
                "Ea_20Block_minus_PoolOnly": c_20vP,
                "layerwise_tv": tv_m,
            }
            print(
                f"    [{pk:16s}] Flat={accs['Flat_tr__Flat_inf']*100:5.2f}% Flat+Ea={accs['Flat_tr__Ea_inf']*100:5.2f}% "
                f"Ed={accs['Ed_tr__Ed_inf']*100:5.2f}% Ea={accs['Ea_tr__Ea_inf']*100:5.2f}% (PoolOnly={accs['Ea_tr__Ea_PoolOnly']*100:5.2f}%) | "
                f"CoTr={c_cotr['acc_diff']['diff']*100:+5.2f}pp Ea-Ed={c_ed['acc_diff']['diff']*100:+5.2f}pp | "
                f"AttnTV={tv_m['attn_tv_mean_all20']*100:.1f}% PoolTV={tv_m['pool_tv']*100:.1f}%",
                flush=True,
            )

        # Also evaluate pure-source SmallCar bright-wall sweep on this seed's frozen Flat & Ea!
        wall_sd = {"Flat": {}, "M1_Ea": {}}
        for amp in wall_sweep["amps"]:
            pk = wall_sweep["packs"][amp]
            lg_f = eval_v3a_logits(frozen_m["Flat"], pk["imgs"], pk["clouds"]["zero"], device, bp_mask_224, False)
            lg_e = eval_v3a_logits(frozen_m["M1_Ea"], pk["imgs"], pk["clouds"]["Ea"], device, bp_mask_224, False)
            wall_sd["Flat"][str(amp)] = score_wall_sweep_logits(lg_f, wall_sweep["lbls"], cls_to_idx)
            wall_sd["M1_Ea"][str(amp)] = score_wall_sweep_logits(lg_e, wall_sweep["lbls"], cls_to_idx)

        del frozen_m
        torch.cuda.empty_cache()

        # Remove temp mid-seed resume file now that all 3 checkpoints are cleanly frozen
        if res_p.exists():
            res_p.unlink()

        assert d.base.AUDIT.target_reads == 0, "TARGET LEAK DURING PHASE 1!"
        man = {
            "seed": sd,
            "checkpoint_hashes": ckpt_hashes,
            "epoch_pixel_hashes": ep_pix_hashes,
            "training_summary": best_meta,
            "pure_source_master_test": src_test_sd,
            "pure_source_smallcar_wall_sweep": wall_sd,
            "source_access_audit": d.base.AUDIT.summary(),
            "elapsed_sec": round(time.time() - t_sd, 1),
        }
        d.save_json(man_p, man)
        seed_manifests.append(man)
        print(f"  [FROZEN SEED {sd}] All 3 checkpoints saved & hashed in {(time.time()-t_sd)/60:.1f} min (target_reads=0).", flush=True)

    # Aggregate Phase 1 3-Seed Pure-Source Summary & Pre-Target Freeze Manifest
    source_access_pre_target = d.base.AUDIT.summary()
    assert source_access_pre_target["total_target_reads"] == 0, "Target leak before Phase 2!"

    src_3seed_summary = {"by_panel": {}}
    for pk in ("clean", "panel_a_std", "panel_b_hard_dir", "panel_c_unseen"):
        arm_ag = {}
        for ak in ("Flat_tr__Flat_inf", "Flat_tr__Ea_inf", "Ed_tr__Ed_inf", "Ea_tr__Ed_inf", "Ea_tr__Ea_inf", "Ea_tr__Ea_PoolOnly"):
            vs = [m["pure_source_master_test"][pk]["top1"][ak] for m in seed_manifests]
            arm_ag[ak] = {"mean_top1": round(float(np.mean(vs)), 6), "sd_top1": round(float(np.std(vs, ddof=1)), 6), "per_seed": [round(float(x), 6) for x in vs]}
        ctr_ag = {}
        for ck in ("Ea_minus_FlatTrainEaInf", "Ea_minus_Flat", "Ea_minus_EdRand", "Ea_minus_EaTrainEdInf", "Ea_20Block_minus_PoolOnly"):
            ds = [m["pure_source_master_test"][pk][ck]["acc_diff"]["diff"] for m in seed_manifests]
            ctr_ag[ck] = {"mean_diff": round(float(np.mean(ds)), 6), "sd_diff": round(float(np.std(ds, ddof=1)), 6), "per_seed": [round(float(x), 6) for x in ds]}
        src_3seed_summary["by_panel"][pk] = {"arms": arm_ag, "contrasts": ctr_ag}

    # Aggregate 3-seed SmallCar wall sweep
    wall_probe_res["stage3a_3seed_mean"] = {"Flat": {}, "M1_Ea": {}}
    wall_probe_res["stage3a_per_seed"] = {str(m["seed"]): m["pure_source_smallcar_wall_sweep"] for m in seed_manifests}
    for ak in ("Flat", "M1_Ea"):
        for amp in wall_sweep["amps"]:
            sa = str(amp)
            keys_m = ("smallcar_top1", "pred_large_truck_frac", "pred_x3000_frac", "mean_logit_x3000_minus_true", "mean_logit_max_largetruck_minus_true")
            wall_probe_res["stage3a_3seed_mean"][ak][sa] = {
                km: round(float(np.mean([m["pure_source_smallcar_wall_sweep"][ak][sa][km] for m in seed_manifests])), 5)
                for km in keys_m
            }

    all9_man_p = OUT_DIR / "all9_pre_target_freeze_manifest.json"
    d.save_json(
        all9_man_p,
        {
            "seeds": SEEDS,
            "locked_scalars": locked_cfg["locked_scalars"],
            "phase0_locked_config_sha256": d.sha(cfg_path),
            "all9_checkpoint_hashes": {str(m["seed"]): m["checkpoint_hashes"] for m in seed_manifests},
            "source_access_pre_target": source_access_pre_target,
            "pure_source_3seed_summary": src_3seed_summary,
        },
    )
    all9_sha = d.sha(all9_man_p)
    print("\n" + "=" * 78)
    print(f"[ALL 9 CHECKPOINTS FROZEN & HASHED] sha={all9_sha[:16]}... | total_target_reads=0")
    print("=" * 78, flush=True)

    # Free pure-source RAM packs before loading full 77,791 real target chips
    del tif_splits, val_panels, test_panels, wall_sweep
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: UNIFIED FROZEN REAL TARGET RE-EVALUATION (FULL 77,791 CHIPS!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 2: UNIFIED FROZEN RE-EVALUATION ON PREVIOUSLY EVALUATED EOC_scene (77,791 CHIPS)")
    print("  NOTE: All 9 checkpoints frozen at target_reads==0; zero target training or tuning.")
    print("=" * 78, flush=True)

    full_scenes = {
        "factory": s2b.load_full_scene(EOC_ROOT / "test_factory", cls_to_idx, "factory"),
        "urban": s2b.load_full_scene(EOC_ROOT / "test_urban", cls_to_idx, "urban"),
        "woodland": s2b.load_full_scene(EOC_ROOT / "test_woodland", cls_to_idx, "woodland"),
    }

    # Exact Stage 2C 12,047-chip parity mask inside full_scenes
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

    # Load Stage 2C anchor S0_strong_gap + ALL 9 frozen Stage 3A checkpoints (kept on CPU, moved 1 at a time or batched cleanly)
    ck_s0 = torch.load(STAGE2C_DIR / "S0_strong_gap.pt", map_location="cpu", weights_only=False)
    m_s0 = s2c.SIPCHiViT_v2C(base_bb, use_cloud=False, W_proj=W_proj)
    m_s0.load_state_dict(ck_s0["state_dict"])
    m_s0.eval()
    sha_s0 = d.sha(STAGE2C_DIR / "S0_strong_gap.pt")

    models_9 = {}
    for sd in SEEDS:
        models_9[sd] = {}
        for aname, _ in ARM_SPECS:
            p_ck = OUT_DIR / f"seed{sd}_{aname}.pt"
            ck = torch.load(p_ck, map_location="cpu", weights_only=False)
            m = SIPCHiViT_v3A(
                base_bb, W_proj,
                a_rev_attn=a_rev_attn_star,
                a_tie_attn=FIXED_A_TIE_ATTN,
                a_rev_pool=a_rev_pool_star,
                a_tie_pool=FIXED_A_TIE_POOL,
                attn_start_block=10,
            )
            m.load_state_dict(ck["state_dict"])
            m.eval()
            models_9[sd][aname] = m

    eval_arm_templates = [
        "Flat_tr__Flat_inf",
        "Flat_tr__Ea_inf",
        "Ed_tr__Ed_inf",
        "Ea_tr__Ed_inf",
        "Ea_tr__Ea_inf",
    ]
    preds_s0 = {}
    preds_3a = {sd: {ak: {} for ak in eval_arm_templates} for sd in SEEDS}

    CHUNK = 4096
    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        t_sc = time.time()
        pack = full_scenes[sc]
        N = len(pack["lbls"])
        preds_s0[sc] = np.empty(N, dtype=np.int64)
        for sd in SEEDS:
            for ak in eval_arm_templates:
                preds_3a[sd][ak][sc] = np.empty(N, dtype=np.int64)

        for s in range(0, N, CHUNK):
            e = min(N, s + CHUNK)
            imgs_c = pack["imgs"][s:e]
            lbls_c = pack["lbls"][s:e]
            cl_c = compute_m1_clouds_for_u8(imgs_c, m1_bank, device, seed=BASE_SEED + 88000 + sc_i * 100 + (s // CHUNK))

            # S0 anchor
            m_s0.to(device)
            _, preds_s0[sc][s:e] = s2c.eval_v2c(m_s0, imgs_c, lbls_c, None, device, bp_mask_224)
            m_s0.cpu()

            # All 9 frozen Stage 3A models (5 eval configs per seed)
            for sd in SEEDS:
                # Flat model -> Flat_inf and Ea_inf
                mf = models_9[sd]["Flat"].to(device)
                preds_3a[sd]["Flat_tr__Flat_inf"][sc][s:e] = eval_v3a_logits(mf, imgs_c, cl_c["zero"], device, bp_mask_224, False).argmax(1)
                preds_3a[sd]["Flat_tr__Ea_inf"][sc][s:e] = eval_v3a_logits(mf, imgs_c, cl_c["Ea"], device, bp_mask_224, False).argmax(1)
                mf.cpu()

                # Ed_rand model -> Ed_inf
                md = models_9[sd]["M1_Ed_rand"].to(device)
                preds_3a[sd]["Ed_tr__Ed_inf"][sc][s:e] = eval_v3a_logits(md, imgs_c, cl_c["Ed_rand"], device, bp_mask_224, False).argmax(1)
                md.cpu()

                # Ea model -> Ed_inf and Ea_inf
                me = models_9[sd]["M1_Ea"].to(device)
                preds_3a[sd]["Ea_tr__Ed_inf"][sc][s:e] = eval_v3a_logits(me, imgs_c, cl_c["Ed_rand"], device, bp_mask_224, False).argmax(1)
                preds_3a[sd]["Ea_tr__Ea_inf"][sc][s:e] = eval_v3a_logits(me, imgs_c, cl_c["Ea"], device, bp_mask_224, False).argmax(1)
                me.cpu()
            torch.cuda.empty_cache()

        print(
            f"  Evaluated FULL {sc:8s} ({N:5d} chips, {time.time()-t_sc:.1f}s) | "
            f"S0={(preds_s0[sc]==pack['lbls']).mean()*100:.2f}% | "
            f"3-Seed Mean Flat={np.mean([(preds_3a[sd]['Flat_tr__Flat_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% "
            f"Flat+Ea={np.mean([(preds_3a[sd]['Flat_tr__Ea_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% "
            f"Ed={np.mean([(preds_3a[sd]['Ed_tr__Ed_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% "
            f"Ea={np.mean([(preds_3a[sd]['Ea_tr__Ea_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}%",
            flush=True,
        )

    # Helper to score full 77,791 & 12,047 parity suites
    def score_target_suite(scene_packs: dict, p_s0: dict, p_3a: dict, title: str):
        print(f"\n--- {title} ---", flush=True)
        res = {"S0_strong_gap": {}, "per_seed": {}, "mean_3seed_arms": {}, "contrasts_3seed": {}, "smallcar_sink_3seed": {}}
        # S0
        s0_row = {sc: s2b.score_predictions(p_s0[sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
        s0_row["mean_3scene_top1"] = round(float(np.mean([s0_row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
        s0_row["mean_3scene_macro_recall"] = round(float(np.mean([s0_row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
        res["S0_strong_gap"] = s0_row
        print(
            f"  {'S0_strong_gap':22s} | F={s0_row['factory']['top1']*100:5.2f}% U={s0_row['urban']['top1']*100:5.2f}% "
            f"W={s0_row['woodland']['top1']*100:5.2f}% | Mean3={s0_row['mean_3scene_top1']*100:5.2f}%",
            flush=True,
        )

        # Per seed
        for sd in SEEDS:
            res["per_seed"][str(sd)] = {}
            for ak in eval_arm_templates:
                row = {sc: s2b.score_predictions(p_3a[sd][ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
                row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
                row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
                row["smallcar_sink"] = smallcar_and_sink_diagnostics(p_3a[sd][ak], scene_packs, cls_to_idx)
                res["per_seed"][str(sd)][ak] = row

        # 3-seed mean ± SD per arm
        for ak in eval_arm_templates:
            m3s = [res["per_seed"][str(sd)][ak]["mean_3scene_top1"] for sd in SEEDS]
            mrs = [res["per_seed"][str(sd)][ak]["mean_3scene_macro_recall"] for sd in SEEDS]
            by_sc = {}
            for sc in ("factory", "urban", "woodland"):
                vs = [res["per_seed"][str(sd)][ak][sc]["top1"] for sd in SEEDS]
                by_sc[sc] = {"mean": round(float(np.mean(vs)), 6), "sd": round(float(np.std(vs, ddof=1)), 6), "per_seed": [round(float(x), 6) for x in vs]}
            res["mean_3seed_arms"][ak] = {
                "mean_3scene_top1": round(float(np.mean(m3s)), 6),
                "sd_3scene_top1": round(float(np.std(m3s, ddof=1)), 6),
                "per_seed_mean3": [round(float(x), 6) for x in m3s],
                "mean_3scene_macro_recall": round(float(np.mean(mrs)), 6),
                "by_scene": by_sc,
            }
            # SmallCar & Sink 3-seed mean
            sc_sm = {}
            for sc in ("factory", "urban", "woodland"):
                sc_sm[sc] = {
                    km: round(float(np.mean([res["per_seed"][str(sd)][ak]["smallcar_sink"][sc][km] for sd in SEEDS])), 5)
                    for km in ("smallcar_recall", "smallcar_as_largetruck_frac", "pred_x3000_frac", "pred_hawtai_frac")
                }
            sc_sm["mean_3scene_smallcar_recall"] = round(float(np.mean([sc_sm[s]["smallcar_recall"] for s in ("factory", "urban", "woodland")])), 5)
            res["smallcar_sink_3seed"][ak] = sc_sm
            print(
                f"  {ak:22s} | F={by_sc['factory']['mean']*100:5.2f}±{by_sc['factory']['sd']*100:.2f} "
                f"U={by_sc['urban']['mean']*100:5.2f}±{by_sc['urban']['sd']*100:.2f} "
                f"W={by_sc['woodland']['mean']*100:5.2f}±{by_sc['woodland']['sd']*100:.2f} | "
                f"Mean3={res['mean_3seed_arms'][ak]['mean_3scene_top1']*100:5.2f}±{res['mean_3seed_arms'][ak]['sd_3scene_top1']*100:.2f}% | "
                f"SmCar={sc_sm['mean_3scene_smallcar_recall']*100:4.2f}% U_X3={sc_sm['urban']['pred_x3000_frac']*100:4.1f}%",
                flush=True,
            )

        # 3-Seed Paired Acquisition-Grouped Contrasts
        ctr_specs = [
            ("Ea_minus_FlatTrainEaInf", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__Ea_inf"] for sd in SEEDS]),
            ("Ea_minus_Flat", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__Flat_inf"] for sd in SEEDS]),
            ("FlatTrainEaInf_minus_Flat", [p_3a[sd]["Flat_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__Flat_inf"] for sd in SEEDS]),
            ("Ea_minus_EdRand", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Ed_tr__Ed_inf"] for sd in SEEDS]),
            ("Ea_minus_EaTrainEdInf", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Ea_tr__Ed_inf"] for sd in SEEDS]),
            ("Ea_minus_S0", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_s0 for _ in SEEDS]),
            ("Flat_minus_S0", [p_3a[sd]["Flat_tr__Flat_inf"] for sd in SEEDS], [p_s0 for _ in SEEDS]),
        ]
        print(f"\n  3-Seed Paired Contrasts ({title}, Acq-Grouped 95% CI):", flush=True)
        for ci, (cn, la, lb) in enumerate(ctr_specs):
            cr = paired_3seed_scene_contrast(la, lb, scene_packs, BASE_SEED + 700 + ci)
            res["contrasts_3seed"][cn] = cr
            ps_str = ", ".join(f"{x*100:+.2f}" for x in cr["per_seed_mean3_diffs"])
            print(
                f"    {cn:26s}: {cr['mean_3scene_diff']*100:+6.2f}pp [{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] "
                f"(seeds: {ps_str}) | F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
                flush=True,
            )
        return res

    res_full_77k = score_target_suite(full_scenes, preds_s0, preds_3a, "FULL 77,791 REAL TARGET CHIPS (3-Seed Frozen Re-Eval)")

    sub12_scenes = {sc: {k: full_scenes[sc][k][subset_12k_idx[sc]] for k in ("lbls", "acqs", "pols", "deps", "cnames")} for sc in ("factory", "urban", "woodland")}
    p_s0_12 = {sc: preds_s0[sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")}
    p_3a_12 = {sd: {ak: {sc: preds_3a[sd][ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in eval_arm_templates} for sd in SEEDS}
    res_sub_12k = score_target_suite(sub12_scenes, p_s0_12, p_3a_12, "EXACT STAGE 2C 12,047-CHIP SUBSET (3-Seed Frozen Re-Eval)")

    # =========================================================================
    # PHASE 2B: REAL-TARGET LAYERWISE ATTN TV, 20-BLOCK vs POOL-ONLY, & BG-GRAYING (3,600 CHIPS)
    # =========================================================================
    print("\n--- Real-Target Diagnostics on 3,600 Chips (Layerwise Attn TV, 20-Block vs Pool-Only, Bg-Graying) ---", flush=True)
    sub36 = {sc: s2b.stratified_subset_indices(full_scenes[sc], 1200, BASE_SEED + 900 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}
    ltv_target = {}
    pool_vs_20_target = {}
    bg_gray_res = {"Flat_tr__Flat_inf": {"full": [], "box": [], "bg": []}, "Ea_tr__Ea_inf": {"full": [], "box": [], "bg": []}}

    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        idx = sub36[sc]
        imgs_s = full_scenes[sc]["imgs"][idx]
        boxes_s = full_scenes[sc]["boxes"][idx]
        lbls_s = full_scenes[sc]["lbls"][idx]
        cl_full = compute_m1_clouds_for_u8(imgs_s, m1_bank, device, seed=BASE_SEED + 9500 + sc_i)

        # Build Box-Only & Bg-Only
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
        cl_bo = compute_m1_clouds_for_u8(bo, m1_bank, device, seed=BASE_SEED + 9600 + sc_i)
        cl_bg = compute_m1_clouds_for_u8(bg, m1_bank, device, seed=BASE_SEED + 9700 + sc_i)

        tv_per_sd = []
        acc_20_sd, acc_po_sd = [], []
        fl_f, fl_bo, fl_bg = [], [], []
        ea_f, ea_bo, ea_bg = [], [], []

        for sd in SEEDS:
            mf = models_9[sd]["Flat"].to(device)
            fl_f.append(float((preds_3a[sd]["Flat_tr__Flat_inf"][sc][idx] == lbls_s).mean()))
            fl_bo.append(float((eval_v3a_logits(mf, bo, cl_bo["zero"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            fl_bg.append(float((eval_v3a_logits(mf, bg, cl_bg["zero"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            mf.cpu()

            me = models_9[sd]["M1_Ea"].to(device)
            tv_per_sd.append(measure_layerwise_attn_and_pool_tv(me, imgs_s, cl_full["Ea"], device, bp_mask_224, max_n=600))
            acc_20_sd.append(float((preds_3a[sd]["Ea_tr__Ea_inf"][sc][idx] == lbls_s).mean()))
            acc_po_sd.append(float((eval_v3a_logits(me, imgs_s, cl_full["Ea"], device, bp_mask_224, True).argmax(1) == lbls_s).mean()))
            ea_f.append(float((preds_3a[sd]["Ea_tr__Ea_inf"][sc][idx] == lbls_s).mean()))
            ea_bo.append(float((eval_v3a_logits(me, bo, cl_bo["Ea"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            ea_bg.append(float((eval_v3a_logits(me, bg, cl_bg["Ea"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            me.cpu()
        torch.cuda.empty_cache()

        bg_gray_res["Flat_tr__Flat_inf"]["full"].append(float(np.mean(fl_f)))
        bg_gray_res["Flat_tr__Flat_inf"]["box"].append(float(np.mean(fl_bo)))
        bg_gray_res["Flat_tr__Flat_inf"]["bg"].append(float(np.mean(fl_bg)))
        bg_gray_res["Ea_tr__Ea_inf"]["full"].append(float(np.mean(ea_f)))
        bg_gray_res["Ea_tr__Ea_inf"]["box"].append(float(np.mean(ea_bo)))
        bg_gray_res["Ea_tr__Ea_inf"]["bg"].append(float(np.mean(ea_bg)))

        ltv_target[sc] = {
            "mean_3seed_pool_tv": round(float(np.mean([t["pool_tv"] for t in tv_per_sd])), 5),
            "mean_3seed_attn_tv_all20": round(float(np.mean([t["attn_tv_mean_all20"] for t in tv_per_sd])), 5),
            "mean_3seed_by_block_10_to_29": [round(float(np.mean([t["attn_tv_by_block_10_to_29"][bi] for t in tv_per_sd])), 5) for bi in range(20)],
        }
        pool_vs_20_target[sc] = {
            "ea_20block_top1": round(float(np.mean(acc_20_sd)), 6),
            "ea_pool_only_top1": round(float(np.mean(acc_po_sd)), 6),
            "diff_20block_minus_pool_only": round(float(np.mean(acc_20_sd) - np.mean(acc_po_sd)), 6),
        }
        print(
            f"  [{sc:8s}] AttnTV(20-blk)={ltv_target[sc]['mean_3seed_attn_tv_all20']*100:.2f}% PoolTV={ltv_target[sc]['mean_3seed_pool_tv']*100:.2f}% | "
            f"20-Blk={pool_vs_20_target[sc]['ea_20block_top1']*100:.2f}% vs PoolOnly={pool_vs_20_target[sc]['ea_pool_only_top1']*100:.2f}% "
            f"(Δ={pool_vs_20_target[sc]['diff_20block_minus_pool_only']*100:+.2f}pp)",
            flush=True,
        )

    bg_gray_summary = {
        ak: {
            "full_mean_3scene": round(float(np.mean(d_g["full"])), 6),
            "box_only_mean_3scene": round(float(np.mean(d_g["box"])), 6),
            "bg_only_mean_3scene": round(float(np.mean(d_g["bg"])), 6),
        }
        for ak, d_g in bg_gray_res.items()
    }
    for ak, d_g in bg_gray_summary.items():
        print(f"  [Bg-Gray 3-Seed] {ak:18s}: Full={d_g['full_mean_3scene']*100:.2f}% | Box-Only={d_g['box_only_mean_3scene']*100:.2f}% | Bg-Only={d_g['bg_only_mean_3scene']*100:.2f}%", flush=True)

    # Save complete final report + figure
    report = {
        "meta": {
            "stage": "Stage 3A — 3-Seed Controlled Full-Depth (20-Block) Co-Training of Frozen M1_MLP_v2 + HiViT-B",
            "evaluation_status_label": "Frozen Re-Evaluation on Previously Evaluated EOC_scene Target Benchmark (all 9 checkpoints frozen at target_reads==0; zero unseen target acquisitions remain; zero target training or tuning)",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "phase0_locked_config_sha256": d.sha(cfg_path),
            "all9_pre_target_freeze_manifest_sha256": all9_sha,
            "s0_anchor_sha256": sha_s0,
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "locked_scalars": locked_cfg["locked_scalars"],
            "source_access_pre_target": source_access_pre_target,
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
        "phase0_smallcar_wall_probe": wall_probe_res,
        "phase0_locked_config": locked_cfg,
        "phase1_source_3seed_summary": src_3seed_summary,
        "phase1_per_seed_manifests": {str(m["seed"]): {"checkpoint_hashes": m["checkpoint_hashes"], "training_summary": m["training_summary"], "pure_source_master_test": m["pure_source_master_test"]} for m in seed_manifests},
        "phase2_target_full_77791": res_full_77k,
        "phase2_target_subset_12047": res_sub_12k,
        "phase2_layerwise_attn_tv_target": ltv_target,
        "phase2_20block_vs_pool_only_target_3600": pool_vs_20_target,
        "phase2_anti_shortcut_bg_graying_3600": bg_gray_summary,
    }

    rep_p = OUT_DIR / "stage3a_cotrain_3seed_report.json"
    d.save_json(rep_p, report)
    fig_p = OUT_DIR / "fig_stage3a_cotrain_3seed.png"
    make_stage3a_figure(report, fig_p)

    print("\n" + "=" * 78)
    print(f"STAGE 3A COMPLETE in {(time.time()-t_start)/60:.1f} min! Report -> {rep_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
