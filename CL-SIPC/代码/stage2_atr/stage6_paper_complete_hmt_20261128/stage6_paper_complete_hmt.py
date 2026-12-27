#!/usr/bin/env python3
"""
Stage 6: Paper-Complete Physics-Guided Three-Stage Zero-Box SAR ATR
         (Lean R4 Head -> Shift-Equivariant M1_v3 & Dual Risk-Aware Local Middle -> RelGate-Tail)

Closes every remaining scientific & reviewer gap from Stage 5 strictly under
Single 8-bit Chip (128x128 uint8), Zero-Box, Strict Source-Only (total_target_reads == 0
through Phases 0, 1, 2, and 3 freeze; unified read-only frozen re-evaluation on EOC_scene
Full 77,791 + Exact 12,047 Parity Subset + HH Polarization Subset + Per-Depression Slices):

  Phase 0 (Mandatory Pre-Flight Unit Tests — 4/4):
    1. M1_v3 exact translation equivariance test (interior shift (16, -16) -> (2, -2) cells).
    2. M1_v3 16x16 -> 7x7 (R4Loc56) & 16x16 -> 14x14 (R4Loc64 centered canvas) impulse co-alignment.
    3. Bit-identical initial model digest across LocalRes18_NoM1 vs LocalRes18_M1v3 per seed.
    4. Exact nested degeneration of RelGate-Tail to CalStatic when beta_r == beta_u == 0.

  Phase 1 (M1_v3 Shift-Equivariant Full-Chip 16x16 Risk Head — target_reads == 0):
    - Pure-Conv2d Multi-Scale Dilated Residual 2D network (NO absolute (r,c) coordinates!)
      operating on full 128x128 chip (eliminating M1_v2's 16-px blind outer rim!).
    - Trained ONLY on pure-source master_train Stage 2E training clutter + random +/-16 px shifts
      (Panel C oblique walls remain 100% SEALED UNSEEN!).
    - Pure-source master_val lock of (attn_start*, a_rev_attn*, a_rev_pool*) on frozen Lean R4,
      plus Step 1 Oracle Closure Benchmark (Lean R4 vs M1_v2 vs M1_v3 vs M1_v3_Rot90 vs Oracle).

  Phase 2 (3 Paired Seeds x 3 Local Specialist Arms = 9 Frozen Models — target_reads == 0):
    - A1_Res18_NoM1  : HighRes-ResNet18 on R4Loc56 (4 anti-AGC ch, +/-10px jitter), M1 DISABLED.
                       Directly delivers the mandatory causal `Local w/ M1 vs w/o M1` ablation!
    - A2_Res18_M1v3  : Bit-identical init to A1 + co-aligned M1_v3 7x7 risk pooling + visibility-
                       weighted L2_PairInv part consistency + EMA.
    - A3_ViT_M1v3    : SARATR-X checkpoint-600.pth HiViT-B (blocks[0..13] frozen, blocks[14..29]
                       fine-tuned with SAM+MixUp+EMA+DropPath) on zero-box R4Loc64 soft-Tukey
                       native-scale 128x128->224x224 canvas + co-aligned M1_v3 14x14 risk pooling!
                       Also evaluated with M1_v3-Off, M1_v3-Rot90, and blind FixCtr64 controls.

  Phase 3 (Pure-Source Temperature Calibration & RelGate-Tail Lock + Freeze Manifest — target_reads == 0):
    - Calibrates branch temperatures (T_g*, T_c*, T_v*) on stressed master_val NLL.
    - Locks nested Tail hierarchy:
        RawStatic -> CalStatic -> RelRiskOnly (r_ext - r_loc) -> RelGate-Tail (r_ext - r_loc + u_loc - u_glob)
      for BOTH 2-Branch (Global+Res18, Global+ViT) and Full 3-Branch (Global+Res18+ViT).
    - Evaluates pure-source master_test (including 100% unseen Panel C) and writes
      stage6_pre_target_freeze_manifest.json at target_reads == 0.

  Phase 4 (Frozen Real Target Re-Evaluation — Full 77,791 + 12,047 + HH + Dep + Audits + Qualitative):
    - Per-scene compressed FP16 logit caches (cache_stage6_logits_{factory,urban,woodland}.npz).
    - Full paired 3-seed acquisition-grouped 95% CIs across all ablations.
    - Rescue vs Harm by M1_v3 visibility terciles (proving RelGate-Tail beats Static!).
    - Anti-Shortcut Background-Graying (3,600 chips), Real-Target +/-20px Stress (3,600 chips),
      Inference Latency & Parameter Complexity table, and qualitative rescue pack for Visio figures.

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage6_paper_complete_hmt_20261128\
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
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
STAGE4A_DIR = STAGE2_DIR / "stage4a_lean_r4_dynamic_m1_20261128"
STAGE5_DIR = STAGE2_DIR / "stage5_full_3stage_hmt_20261128"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
PRETRAIN_600 = SARATRX_ROOT / "model" / "checkpoint-600.pth"
if not PRETRAIN_600.exists():
    PRETRAIN_600 = Path(r"F:\sar_working\checkpoint-600.pth")
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

for _p in (STAGE5_DIR, STAGE4A_DIR, STAGE3A_DIR, STAGE2F_DIR, STAGE2E_DIR, STAGE2D_DIR, STAGE2C_DIR, STAGE2_DIR, SARATRX_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stage2a1_data as d  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2d_oracle_reversal_gate as s2d  # noqa: E402
import stage2e_cloudhead_v2 as s2e  # noqa: E402
import stage2f_universal_beta_and_target as s2f  # noqa: E402
import stage3a_cotrain_3seed as s3a  # noqa: E402
import stage4a_lean_r4_dynamic_m1 as s4a  # noqa: E402
import stage5_full_3stage_hmt as s5  # noqa: E402

BASE_SEED = 20261128
SEEDS = [20261128, 20261129, 20261130]
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

# Geometry constants
CROP56 = 56
CROP64 = 64
JITTER_PX = 10

# Training constants
M1V3_EPOCHS = 24
M1V3_BATCH = 64
M1V3_LR = 1.5e-3

RES18_EPOCHS = 16
RES18_BATCH = 128
RES18_LR = 1.0e-3

VIT_EPOCHS = 12
VIT_BATCH = 64
VIT_LR = 3.0e-4
VIT_SAM_RHO = 0.08
VIT_MIXUP_ALPHA = 0.6
VIT_DROP_PATH = 0.2
EMA_DECAY = 0.995

# Precomputed 8x8 cell pair indices for fast GPU 16x16 ground-truth (f_rev, f_tie)
_PI8, _PJ8 = d.base.build_pair_template(8)


# =============================================================================
# SAM OPTIMIZER & EMA (MATCHING R4 / ANALYSIS C EXACTLY)
# =============================================================================
class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.08, adaptive=False, **kwargs):
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def second_step(self, zero_grad=False, grad_clip: float = 5.0):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        if grad_clip > 0:
            params = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norms = [
            ((torch.abs(p) if g["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
            for g in self.param_groups for p in g["params"] if p.grad is not None
        ]
        if not norms:
            return torch.tensor(0.0, device=shared_device)
        return torch.norm(torch.stack(norms), p=2)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
    for eb, mb in zip(ema_model.buffers(), model.buffers()):
        if eb.dtype.is_floating_point:
            eb.data.mul_(decay).add_(mb.data, alpha=1.0 - decay)
        else:
            eb.data.copy_(mb.data)


# =============================================================================
# PHASE 1 MODULE: SHIFT-EQUIVARIANT FULL-CHIP 16x16 CLOUDHEAD v3 (M1_v3)
# =============================================================================
def build_m1v3_features_gpu(imgs_u8: torch.Tensor) -> torch.Tensor:
    """
    Purely shift-equivariant 6-channel physical SAR input on full 128x128 chip (NO absolute coords!):
      Ch 0: raw_01 = u8 / 255.0
      Ch 1: log_norm = log(1 + u8) / log(256)
      Ch 2: local_log_contrast = log(1 + u8) - avg_11x11(log(1 + u8))  [AGC-gain invariant]
      Ch 3: local_grad_mag = ||grad log(1 + u8)||_2
      Ch 4: local_tie_4nbr = fraction of 4-neighbors with exact pixel tie (u8 == nbr)
      Ch 5: chip_z = (raw_01 - mean(raw_01)) / (std(raw_01) + 0.05)  [global contrast anchor]
    Input : (B, 128, 128) uint8 or float [0..255] on GPU
    Output: (B, 6, 128, 128) float32
    """
    u8 = imgs_u8.float()
    if u8.ndim == 3:
        u8 = u8.unsqueeze(1)
    raw01 = u8 / 255.0
    logx = torch.log1p(u8)
    log_norm = logx / math.log(256.0)
    loc_mean = F.avg_pool2d(F.pad(logx, (5, 5, 5, 5), mode="replicate"), kernel_size=11, stride=1)
    loc_lc = ((logx - loc_mean) / 1.5).clamp(-4.0, 4.0)

    # Symmetric central gradient (shift-equivariant)
    xp = F.pad(logx, (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (xp[:, :, 1:-1, 2:] - xp[:, :, 1:-1, :-2])
    gy = 0.5 * (xp[:, :, 2:, 1:-1] - xp[:, :, :-2, 1:-1])
    gmag = (torch.sqrt(gx * gx + gy * gy + 1e-6) / 1.5).clamp(0.0, 4.0)

    # Exact 4-neighbor tie indicator
    up = F.pad(u8, (1, 1, 1, 1), mode="replicate")
    t_l = (up[:, :, 1:-1, :-2] == u8).float()
    t_r = (up[:, :, 1:-1, 2:] == u8).float()
    t_u = (up[:, :, :-2, 1:-1] == u8).float()
    t_d = (up[:, :, 2:, 1:-1] == u8).float()
    tie4 = 0.25 * (t_l + t_r + t_u + t_d)

    mu = raw01.mean(dim=(2, 3), keepdim=True)
    sd = raw01.std(dim=(2, 3), keepdim=True).clamp_min(0.05)
    chip_z = ((raw01 - mu) / sd).clamp(-4.0, 4.0) / 2.0

    return torch.cat([raw01, log_norm, loc_lc, gmag, tie4, chip_z], dim=1)


class _DilResBlock(nn.Module):
    def __init__(self, ch: int, dil: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=dil, dilation=dil, padding_mode="replicate", bias=False),
            nn.GroupNorm(8, ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(8, ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class CloudHeadV3ShiftEq2D(nn.Module):
    """
    Fully Shift-Equivariant Full-Chip 2D Reversal Risk Estimator (128x128 -> 16x16):
      - Zero absolute coordinate channels + replicate border padding (strict translation equivariance!).
      - Covers full [0:128, 0:128] (fixing M1_v2's 16-px blind outer border!).
      - Multi-scale dilated residual context (d=1, 2, 4 at 16x16 -> +/-32 px receptive context
        for spotting approaching oblique walls, corners, and shadows anywhere in the chip!).
    Outputs: logits (B, 2, 16, 16) for [p_rev, p_tie].
    """

    def __init__(self, in_ch: int = 6):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=3, stride=2, padding=1, padding_mode="replicate", bias=False),  # 64x64
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            _DilResBlock(48, dil=1),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, padding_mode="replicate", bias=False),     # 32x32
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
            _DilResBlock(96, dil=1),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, padding_mode="replicate", bias=False),    # 16x16
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
        )
        self.ctx = nn.Sequential(
            _DilResBlock(128, dil=1),
            _DilResBlock(128, dil=2),
            _DilResBlock(128, dil=4),
            _DilResBlock(128, dil=1),
        )
        # Global chip summary broadcast (translation-invariant scalar context!)
        self.glob_proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 128),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1),
        )
        self.register_buffer("temp_rev", torch.tensor(1.0))
        self.register_buffer("temp_tie", torch.tensor(1.0))

    def forward_logits(self, x6: torch.Tensor) -> torch.Tensor:
        h = self.ctx(self.down(x6))  # (B, 128, 16, 16)
        g_avg = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        g_bias = self.glob_proj(torch.cat([g_avg, g_max], dim=1)).unsqueeze(-1).unsqueeze(-1)
        return self.head(h + 0.35 * g_bias)  # (B, 2, 16, 16)

    def forward_probs(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        x6 = build_m1v3_features_gpu(imgs_u8)
        lg = self.forward_logits(x6)
        p_rev = torch.sigmoid(lg[:, 0:1] / self.temp_rev.clamp_min(0.2))
        p_tie = torch.sigmoid(lg[:, 1:2] / self.temp_tie.clamp_min(0.2))
        return torch.cat([p_rev, p_tie], dim=1)


@torch.no_grad()
def compute_gt_16x16_targets_gpu(y0_u8: torch.Tensor, y1_u8: torch.Tensor) -> torch.Tensor:
    """
    Exact cellwise ground-truth (f_rev, f_tie) on 16x16 grid of 8x8-px cells covering full 128x128!
    y0_u8, y1_u8: (B, 128, 128) uint8 on GPU -> returns (B, 2, 16, 16) float32.
    """
    B = y0_u8.shape[0]
    dev = y0_u8.device
    pi = torch.as_tensor(_PI8, device=dev, dtype=torch.long)
    pj = torch.as_tensor(_PJ8, device=dev, dtype=torch.long)

    c0 = y0_u8.reshape(B, 16, 8, 16, 8).permute(0, 1, 3, 2, 4).reshape(B, 256, 64).to(torch.int16)
    c1 = y1_u8.reshape(B, 16, 8, 16, 8).permute(0, 1, 3, 2, 4).reshape(B, 256, 64).to(torch.int16)
    d0 = c0[:, :, pi] - c0[:, :, pj]
    d1 = c1[:, :, pi] - c1[:, :, pj]
    f_rev = ((torch.sign(d0) * torch.sign(d1)) == -1).float().mean(dim=-1).reshape(B, 1, 16, 16)
    f_tie = (d1 == 0).float().mean(dim=-1).reshape(B, 1, 16, 16)
    return torch.cat([f_rev, f_tie], dim=1)


@torch.no_grad()
def predict_m1v3_maps(m1v3: CloudHeadV3ShiftEq2D, imgs_u8: np.ndarray, device: torch.device, bs: int = 256) -> np.ndarray:
    """Fast GPU inference returning (N, 2, 16, 16) float32 = [p_rev, p_tie] covering full [0:128, 0:128]."""
    m1v3.eval()
    N = len(imgs_u8)
    out = np.empty((N, 2, 16, 16), dtype=np.float32)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        xb = torch.from_numpy(imgs_u8[s:e]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
            pr = m1v3.forward_probs(xb)
        out[s:e] = pr.float().cpu().numpy()
    return out


def project_m1v3_to_r4_14x14(p_rev_16x16: np.ndarray) -> np.ndarray:
    """Projects full-chip 16x16 reversal risk to Lean R4's 14x14=196 token grid, zero-mean centered."""
    t = torch.from_numpy(p_rev_16x16.astype(np.float32)).unsqueeze(1)  # (N, 1, 16, 16)
    t14 = F.interpolate(t, size=(14, 14), mode="bilinear", align_corners=False).squeeze(1).reshape(-1, 196)
    dp = t14 - t14.mean(dim=1, keepdim=True)
    return dp.numpy().astype(np.float32)


def make_rot90_16x16_control(p_rev_16x16: np.ndarray, seed: int) -> np.ndarray:
    """Exact equal-strength +/-90 deg rotation control on 16x16 full-chip risk maps."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(p_rev_16x16)
    for i in range(len(p_rev_16x16)):
        k = 1 if (rng.random() < 0.5) else 3
        out[i] = np.rot90(p_rev_16x16[i], k=k)
    return out


# =============================================================================
# GEOMETRY: 56x56 & 64x64 BOXES + FULL-CHIP M1_v3 CO-ALIGNED SAMPLING
# =============================================================================
def fixed_box(px: float, py: float, size: int) -> tuple[int, int, int, int]:
    half = size // 2
    x0 = max(0, min(128 - size, int(round(px)) - half))
    y0 = max(0, min(128 - size, int(round(py)) - half))
    return x0, y0, x0 + size, y0 + size


def peaks_to_boxes(px_arr: np.ndarray, py_arr: np.ndarray, size: int) -> np.ndarray:
    N = len(px_arr)
    out = np.empty((N, 4), dtype=np.int32)
    for i in range(N):
        out[i] = fixed_box(float(px_arr[i]), float(py_arr[i]), size)
    return out


def sample_m1v3_to_crop_grid(m1v3_16: torch.Tensor, boxes: torch.Tensor, crop_size: int, out_grid: int) -> torch.Tensor:
    """
    Samples full-chip M1_v3 (B, 2, 16, 16) covering [0, 128) strictly at the out_grid x out_grid
    cell centers of each chip's crop [x0, y0, x1, y1]:
      x_orig(c) = x0 + (c + 0.5) * (crop_size / out_grid)
      gx = 2 * (x_orig / 128.0) - 1
    Returns: (B, 2, out_grid, out_grid) float32.
    """
    B = m1v3_16.shape[0]
    dev = m1v3_16.device
    offs = (torch.arange(out_grid, device=dev, dtype=torch.float32) + 0.5) * (float(crop_size) / float(out_grid))
    x0 = boxes[:, 0].float().view(B, 1, 1)
    y0 = boxes[:, 1].float().view(B, 1, 1)
    xs = x0 + offs.view(1, 1, out_grid).expand(B, out_grid, out_grid)
    ys = y0 + offs.view(1, out_grid, 1).expand(B, out_grid, out_grid)
    gx = 2.0 * (xs / 128.0) - 1.0
    gy = 2.0 * (ys / 128.0) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(m1v3_16.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


def make_tukey_window_2d(size: int = 64, alpha: float = 0.25) -> np.ndarray:
    """Smooth 2D Tukey window (1.0 across central 75%, smooth raised-cosine edge taper -> zero ringing)."""
    n = np.arange(size, dtype=np.float32)
    w = np.ones(size, dtype=np.float32)
    edge = int(round(alpha * (size - 1) / 2.0))
    if edge > 0:
        t = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        ramp = 0.5 * (1.0 - np.cos(math.pi * t))
        w[:edge] = ramp
        w[-edge:] = ramp[::-1]
    return np.outer(w, w).astype(np.float32)


TUKEY_64 = make_tukey_window_2d(CROP64, alpha=0.25)


def build_soft_centered_canvas_64(imgs_u8: np.ndarray, boxes_64: np.ndarray) -> np.ndarray:
    """
    Zero-Box Native-Scale Local Canvas matching H5_BR_Box_R4Recipe's physical scale (1 px = 1 px!):
      - Extracts 64x64 crop around R4 blk24 peak (px, py)
      - Applies smooth 2D Tukey edge taper (zero hard-edge ringing!)
      - Places at center [32:96, 32:96] of clean 128x128 float32 [0..1] canvas!
    Returns (N, 128, 128) float32 in [0, 1].
    """
    N = len(imgs_u8)
    out = np.zeros((N, 128, 128), dtype=np.float32)
    for i in range(N):
        x0, y0, x1, y1 = int(boxes_64[i, 0]), int(boxes_64[i, 1]), int(boxes_64[i, 2]), int(boxes_64[i, 3])
        crop = imgs_u8[i, y0:y1, x0:x1].astype(np.float32) / 255.0
        out[i, 32:96, 32:96] = crop * TUKEY_64
    return out


def sample_m1v3_for_centered_canvas_14x14(m1v3_16: torch.Tensor, boxes_64: torch.Tensor) -> torch.Tensor:
    """
    Co-aligns M1_v3 (B, 2, 16, 16) onto the 14x14 token grid of the centered 128x128 canvas
    where [32:96, 32:96] holds the crop [x0:x0+64, y0:y0+64]:
      For token (r, c) in 0..13, canvas coordinate is u = (idx + 0.5) * (128 / 14).
      Inside [32, 96], original chip coordinate is x_orig = x0 + (u - 32).
      Outside [32, 96] (zero-padded canvas margin), risk is masked to 0 (and active mask marks valid region).
    Returns: risk_14 (B, 2, 14, 14), active_mask_14 (B, 1, 14, 14)
    """
    B = m1v3_16.shape[0]
    dev = m1v3_16.device
    u = (torch.arange(14, device=dev, dtype=torch.float32) + 0.5) * (128.0 / 14.0)  # (14,)
    uu_x = u.view(1, 1, 14).expand(B, 14, 14)
    uu_y = u.view(1, 14, 1).expand(B, 14, 14)
    active = ((uu_x >= 32.0) & (uu_x <= 96.0) & (uu_y >= 32.0) & (uu_y <= 96.0)).float().unsqueeze(1)  # (B, 1, 14, 14)

    x0 = boxes_64[:, 0].float().view(B, 1, 1)
    y0 = boxes_64[:, 1].float().view(B, 1, 1)
    xs = (x0 + (uu_x - 32.0).clamp(0.0, 64.0)).clamp(0.0, 128.0)
    ys = (y0 + (uu_y - 32.0).clamp(0.0, 64.0)).clamp(0.0, 128.0)
    gx = 2.0 * (xs / 128.0) - 1.0
    gy = 2.0 * (ys / 128.0) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    r14 = F.grid_sample(m1v3_16.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return r14 * active, active


def compute_interior_exterior_risks(m1v3_16: np.ndarray, boxes_64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes exact physically separated risk summaries per chip from full-chip M1_v3 (N, 2, 16, 16):
      - r_loc(x): mean(p_rev + 0.35*p_tie) strictly INSIDE the R4Loc64 vehicle box
      - r_ext(x): mean(p_rev + 0.35*p_tie) strictly OUTSIDE the R4Loc64 vehicle box (full 128x128 exterior!)
    Used by Stage 3 RelGate-Tail: delta_r = r_ext - r_loc > 0 means bright exterior walls are
    corrupting Global R4 while the tight local crop is cleaner!
    """
    N = len(m1v3_16)
    comb = m1v3_16[:, 0] + 0.35 * m1v3_16[:, 1]  # (N, 16, 16)
    cy = (np.arange(16, dtype=np.float32) + 0.5) * 8.0
    cx = (np.arange(16, dtype=np.float32) + 0.5) * 8.0
    YY, XX = np.meshgrid(cy, cx, indexing="ij")
    r_loc = np.empty(N, dtype=np.float32)
    r_ext = np.empty(N, dtype=np.float32)
    for i in range(N):
        x0, y0, x1, y1 = boxes_64[i]
        m_in = (XX >= x0) & (XX <= x1) & (YY >= y0) & (YY <= y1)
        m_out = ~m_in
        r_loc[i] = float(comb[i][m_in].mean()) if m_in.any() else float(comb[i].mean())
        r_ext[i] = float(comb[i][m_out].mean()) if m_out.any() else float(comb[i].mean())
    return r_loc, r_ext


# =============================================================================
# STAGE 2B MODELS: LocalRes18 (NoM1 / M1v3) & SARATR-X LocalViT_M1v3
# =============================================================================
class LocalRes18SIPC(nn.Module):
    """
    Identical architecture for A1_Res18_NoM1 (use_risk=False) and A2_Res18_M1v3 (use_risk=True),
    guaranteeing bit-identical initial weights across the mandatory `w/ M1 vs w/o M1` ablation!
    """

    def __init__(self, num_classes: int = 40, use_risk: bool = True):
        super().__init__()
        self.use_risk = use_risk
        self.net = s5.LocalSIPCNet(num_classes=num_classes)

    def forward(self, x4_112: torch.Tensor, risk_7x7: torch.Tensor):
        if not self.use_risk:
            risk_in = torch.zeros_like(risk_7x7)
        else:
            risk_in = risk_7x7
        logits, f_sp, h_norm, _ = self.net(x4_112, risk_in, grl_lambda=0.0)
        return logits, f_sp, h_norm


class LocalViTSIPC(nn.Module):
    """
    SARATR-X Pretrained HiViT-B Local Specialist (blocks[0..13] FROZEN, blocks[14..29] fine-tuned)
    with Co-Aligned M1_v3 14x14 Spatial Risk-Weighted Attention Pooling!
    Zero extra pretraining data (uses identical checkpoint-600.pth as R4!).
    """

    def __init__(self, drop_path_rate: float = VIT_DROP_PATH, freeze_until: int = 14):
        super().__init__()
        from model.HiVit import HiViT, interpolate_pos_embed
        from timm.models.layers import trunc_normal_

        m = HiViT(
            img_size=224, embed_dim=512, depths=[2, 2, 20], num_heads=8,
            stem_mlp_ratio=3.0, in_chans=3, mlp_ratio=4.0, num_classes=40,
            ape=True, rpe=False, norm_layer=partial(nn.LayerNorm, eps=1e-6),
            drop_path_rate=drop_path_rate,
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
        m.head = nn.Sequential(nn.BatchNorm1d(m.head.in_features, affine=False, eps=1e-6), m.head)

        for name, p in m.named_parameters():
            p.requires_grad = False
            if name.startswith("fc_norm") or name.startswith("head"):
                p.requires_grad = True
            elif name.startswith("blocks."):
                if int(name.split(".")[1]) >= freeze_until:
                    p.requires_grad = True

        self.enc = m
        self.vis_attn = nn.Sequential(
            nn.Linear(512, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        # Learnable positive risk suppression scalars (active prior 2.0, 0.5)
        self.u_rev = nn.Parameter(torch.tensor(math.log(math.expm1(2.0)), dtype=torch.float32))
        self.u_tie = nn.Parameter(torch.tensor(math.log(math.expm1(0.5)), dtype=torch.float32))

    def forward_0_13(self, x224_3ch: torch.Tensor) -> torch.Tensor:
        enc = self.enc
        with torch.no_grad():
            x = enc.patch_embed(x224_3ch)
            for blk in enc.blocks[:-enc.num_main_blocks]:
                x = blk(x)
            x = x[..., 0, 0, :]
            if enc.ape:
                x = x + enc.absolute_pos_embed
            x = enc.pos_drop(x)
            for blk in enc.blocks[10:14]:
                x = blk(x, None, None)
        return x

    def pool_from_x29(self, x: torch.Tensor, risk_14: torch.Tensor, active_14: torch.Tensor, use_risk: bool = True) -> torch.Tensor:
        enc = self.enc
        s_vis = self.vis_attn(x).squeeze(-1)  # (B, 196)
        if use_risk:
            act = active_14.reshape(-1, 196).clamp_min(0.0)
            p_rev = risk_14[:, 0].reshape(-1, 196)
            p_tie = risk_14[:, 1].reshape(-1, 196)
            denom = act.sum(dim=1, keepdim=True).clamp_min(1.0)
            dp_rev = (p_rev - (p_rev * act).sum(dim=1, keepdim=True) / denom) * act
            dp_tie = (p_tie - (p_tie * act).sum(dim=1, keepdim=True) / denom) * act
            a_rev = F.softplus(self.u_rev)
            a_tie = F.softplus(self.u_tie)
            score = s_vis - a_rev * dp_rev - a_tie * dp_tie
        else:
            score = s_vis
        w = torch.softmax(score, dim=1)
        pooled = torch.bmm(w.unsqueeze(1), x).squeeze(1)
        return enc.head(enc.fc_norm(pooled))

    def forward_from_h14(self, h14: torch.Tensor, risk_14: torch.Tensor, active_14: torch.Tensor, use_risk: bool = True) -> torch.Tensor:
        x = h14
        for blk in self.enc.blocks[14:]:
            x = blk(x, None, None)  # (B, 196, 512)
        return self.pool_from_x29(x, risk_14, active_14, use_risk=use_risk)

    def forward(self, x224_3ch: torch.Tensor, risk_14: torch.Tensor, active_14: torch.Tensor, use_risk: bool = True) -> torch.Tensor:
        h14 = self.forward_0_13(x224_3ch)
        return self.forward_from_h14(h14, risk_14, active_14, use_risk=use_risk)


# =============================================================================
# STAGE 3: RELATIVE-RELIABILITY & CALIBRATED CONFIDENCE TAIL (RelGate-Tail)
# =============================================================================
def fit_temperature_nll(logits: np.ndarray, labels: np.ndarray) -> float:
    """Strict pure-source scalar temperature calibration minimizing NLL."""
    lg = logits.astype(np.float64)
    y = labels.astype(np.int64)

    def nll(T: float) -> float:
        z = lg / T
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(np.mean(lse - z[np.arange(len(y)), y]))

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return round(float(res.x), 4)


def calibrated_certainty(logits: np.ndarray, T: float) -> np.ndarray:
    """Normalized negative entropy certainty u in [0, 1]: 1 - H(p)/log(C)."""
    z = logits.astype(np.float64) / float(T)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    ent = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=1)
    return (1.0 - ent / math.log(z.shape[1])).astype(np.float32)


def znorm_logits(L: np.ndarray) -> np.ndarray:
    mu = L.mean(axis=1, keepdims=True)
    sd = np.maximum(L.std(axis=1, keepdims=True), 1e-4)
    return ((L - mu) / sd).astype(np.float32)


def fuse_2branch_relgate(
    L_g: np.ndarray, L_l: np.ndarray,
    r_ext: np.ndarray, r_loc: np.ndarray,
    T_g: float, T_l: float,
    alpha0: float, beta_r: float, beta_u: float,
    use_cal: bool = True,
) -> np.ndarray:
    """
    Nested Relative-Reliability & Calibrated Confidence Tail Fusion:
      - use_cal=False, beta_r=0, beta_u=0 : RawStatic (Stage 5 baseline: znorm(L_g) + alpha0 * znorm(L_l))
      - use_cal=True,  beta_r=0, beta_u=0 : CalStatic ((L_g/T_g) + alpha0 * (L_l/T_l))
      - use_cal=True,  beta_r>0, beta_u=0 : RelRiskOnly (modulated by r_ext - r_loc)
      - use_cal=True,  beta_r>0, beta_u>0 : Full RelGate-Tail (r_ext - r_loc + u_l - u_g)
    """
    if not use_cal:
        return znorm_logits(L_g) + float(alpha0) * znorm_logits(L_l)
    zg = L_g.astype(np.float32) / float(T_g)
    zl = L_l.astype(np.float32) / float(T_l)
    if beta_r == 0.0 and beta_u == 0.0:
        return zg + float(alpha0) * zl
    dr = (r_ext - r_loc).astype(np.float32)
    du = (calibrated_certainty(L_l, T_l) - calibrated_certainty(L_g, T_g)) if beta_u != 0.0 else 0.0
    gate = np.exp(np.clip(float(beta_r) * dr + float(beta_u) * du, -1.6, 1.6))
    w = (float(alpha0) * gate)[:, None]
    return zg + w * zl


def fuse_3branch_relgate(
    L_g: np.ndarray, L_c: np.ndarray, L_v: np.ndarray,
    r_ext: np.ndarray, r_loc: np.ndarray,
    T_g: float, T_c: float, T_v: float,
    a_c: float, a_v: float, beta_r: float, beta_u: float,
    use_cal: bool = True,
) -> np.ndarray:
    """
    Nested Tri-View Orthogonal Tail Fusion (Global R4+M1_v3 + LocalRes18_M1v3 + LocalViT_M1v3):
      - When beta_r=0, beta_u=0: exact CalStatic (or RawStatic if use_cal=False).
      - When beta_r, beta_u active: scales BOTH local specialists by relative exterior-vs-interior
        clutter contrast (r_ext - r_loc) AND each specialist's calibrated certainty vs Global R4!
    """
    if not use_cal:
        return znorm_logits(L_g) + float(a_c) * znorm_logits(L_c) + float(a_v) * znorm_logits(L_v)
    zg = L_g.astype(np.float32) / float(T_g)
    zc = L_c.astype(np.float32) / float(T_c)
    zv = L_v.astype(np.float32) / float(T_v)
    if beta_r == 0.0 and beta_u == 0.0:
        return zg + float(a_c) * zc + float(a_v) * zv
    dr = (r_ext - r_loc).astype(np.float32)
    ug = calibrated_certainty(L_g, T_g) if beta_u != 0.0 else 0.0
    uc = calibrated_certainty(L_c, T_c) if beta_u != 0.0 else 0.0
    uv = calibrated_certainty(L_v, T_v) if beta_u != 0.0 else 0.0
    gc = np.exp(np.clip(float(beta_r) * dr + float(beta_u) * (uc - ug), -1.6, 1.6))
    gv = np.exp(np.clip(float(beta_r) * dr + float(beta_u) * (uv - ug), -1.6, 1.6))
    return zg + (float(a_c) * gc)[:, None] * zc + (float(a_v) * gv)[:, None] * zv


# =============================================================================
# PHASE 0: MANDATORY PRE-FLIGHT UNIT TESTS (4/4)
# =============================================================================
def run_stage6_unit_tests(device: torch.device) -> dict:
    print("\n" + "=" * 78)
    print("PHASE 0: MANDATORY PRE-FLIGHT UNIT TESTS (4/4)")
    print("=" * 78, flush=True)

    # 1. Exact interior translation equivariance of CloudHeadV3ShiftEq2D (no coordinate bias + replicate border!)
    torch.manual_seed(BASE_SEED)
    m_eq = CloudHeadV3ShiftEq2D().to(device).eval()
    rng = np.random.default_rng(BASE_SEED)
    img0 = np.full((1, 128, 128), 32, dtype=np.uint8)
    img0[0, 56:72, 56:72] = rng.integers(50, 220, size=(16, 16), dtype=np.uint8)
    img1 = np.roll(np.roll(img0, 8, axis=1), -8, axis=2)  # exact (+1, -1) cell shift
    with torch.no_grad():
        p0 = m_eq.forward_probs(torch.from_numpy(img0).to(device))[0, :, 6:10, 6:10]
        p1 = m_eq.forward_probs(torch.from_numpy(img1).to(device))[0, :, 7:11, 5:9]
        eq_err = float((p0 - p1).abs().max().item())
        assert eq_err < 5e-3, f"M1_v3 shift equivariance violated: {eq_err}"
    print(f"  [PASS 1] M1_v3 full-network interior shift equivariance (+8,-8px -> +1,-1 cells): max_prob_diff = {eq_err:.2e}", flush=True)

    # 2. Exact M1_v3 16x16 -> 7x7 (56x56) and 14x14 (64x64 centered canvas) co-alignment
    max_err_56 = 0.0
    max_err_64 = 0.0
    for _ in range(16):
        px = float(rng.uniform(28.0, 100.0))
        py = float(rng.uniform(28.0, 100.0))
        bx56 = fixed_box(px, py, CROP56)
        bx64 = fixed_box(px, py, CROP64)
        # Pick interior 16x16 cell strictly inside bx56
        vc = [c for c in range(1, 15) if (bx56[0] + 4 <= c * 8 + 4 <= bx56[2] - 4)]
        vr = [r for r in range(1, 15) if (bx56[1] + 4 <= r * 8 + 4 <= bx56[3] - 4)]
        rc, cc = int(rng.choice(vr)), int(rng.choice(vc))
        m16 = torch.zeros(1, 2, 16, 16, device=device)
        m16[0, 0, rc, cc] = 1.0

        r7 = sample_m1v3_to_crop_grid(m16, torch.tensor([bx56], device=device), CROP56, 7)[0, 0].cpu().numpy()
        rr, cc7 = divmod(int(np.argmax(r7)), 7)
        err56 = math.hypot(bx56[1] + (rr + 0.5) * 8.0 - (rc * 8 + 4.0), bx56[0] + (cc7 + 0.5) * 8.0 - (cc * 8 + 4.0))
        max_err_56 = max(max_err_56, err56)
        assert err56 <= 6.0, f"56x56 M1_v3 misalignment: {err56:.2f}px"

        r14, act14 = sample_m1v3_for_centered_canvas_14x14(m16, torch.tensor([bx64], device=device))
        r14_np = r14[0, 0].cpu().numpy()
        rr14, cc14 = divmod(int(np.argmax(r14_np)), 14)
        u_y = (rr14 + 0.5) * (128.0 / 14.0)
        u_x = (cc14 + 0.5) * (128.0 / 14.0)
        y_orig = bx64[1] + (u_y - 32.0)
        x_orig = bx64[0] + (u_x - 32.0)
        err64 = math.hypot(y_orig - (rc * 8 + 4.0), x_orig - (cc * 8 + 4.0))
        max_err_64 = max(max_err_64, err64)
        assert err64 <= 6.5, f"64x64 canvas M1_v3 misalignment: {err64:.2f}px"
    print(f"  [PASS 2] M1_v3 co-alignment (16 random boxes): 56->7x7 max_err={max_err_56:.2f}px, 64->14x14 max_err={max_err_64:.2f}px", flush=True)

    # 3. Bit-identical init digest across A1_Res18_NoM1 & A2_Res18_M1v3
    torch.manual_seed(BASE_SEED)
    ma = LocalRes18SIPC(use_risk=False)
    torch.manual_seed(BASE_SEED)
    mb = LocalRes18SIPC(use_risk=True)
    da, db = s5.model_state_digest(ma), s5.model_state_digest(mb)
    assert da == db, "Init digest mismatch between NoM1 and M1v3!"
    print(f"  [PASS 3] Bit-identical LocalRes18 init digest across NoM1 / M1v3 ({da[:16]}...)", flush=True)

    # 4. Exact nested degeneration of RelGate-Tail
    Lg = rng.standard_normal((12, 40)).astype(np.float32)
    Lc = rng.standard_normal((12, 40)).astype(np.float32)
    Lv = rng.standard_normal((12, 40)).astype(np.float32)
    re = rng.uniform(0.1, 0.7, 12).astype(np.float32)
    rl = rng.uniform(0.1, 0.7, 12).astype(np.float32)
    f2_cal = fuse_2branch_relgate(Lg, Lc, re, rl, 1.5, 1.2, 0.7, 0.0, 0.0, True)
    f2_ref = (Lg / 1.5) + 0.7 * (Lc / 1.2)
    d2 = float(np.abs(f2_cal - f2_ref).max())
    f3_cal = fuse_3branch_relgate(Lg, Lc, Lv, re, rl, 1.5, 1.2, 1.3, 0.4, 0.6, 0.0, 0.0, True)
    f3_ref = (Lg / 1.5) + 0.4 * (Lc / 1.2) + 0.6 * (Lv / 1.3)
    d3 = float(np.abs(f3_cal - f3_ref).max())
    assert d2 < 1e-6 and d3 < 1e-6, f"Nested degeneration failed: {d2}, {d3}"
    print(f"  [PASS 4] RelGate-Tail exact nested degeneration verified (2br={d2:.1e}, 3br={d3:.1e})", flush=True)

    return {
        "m1v3_shift_equivariance_max_diff": round(eq_err, 8),
        "coalign_56_7x7_max_err_px": round(max_err_56, 3),
        "coalign_64_14x14_max_err_px": round(max_err_64, 3),
        "res18_bit_exact_init_digest": da[:16],
        "relgate_nested_degen_max_diff": round(max(d2, d3), 8),
    }


# =============================================================================
# PHASE 1: TRAIN & LOCK M1_v3 + STEP 1 ORACLE CLOSURE BENCHMARK (target_reads==0)
# =============================================================================
def build_source_clutter_bank(tr_pack: dict, n_views: int = 3, seed: int = BASE_SEED + 1000) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates n_views deterministic counterfactual perturbed images per pure-source master_train
    chip across domains {0:clean/AGC, 1:diffuse, 2:dir_std, 3:hard_wall, 4:real_bg}.
    Panel C oblique walls remain 100% SEALED OUT!
    Returns:
      - clean_flat : (N_chips, 128, 128) uint8
      - pert_bank  : (n_views, N_chips, 128, 128) uint8
    """
    n_k = len(tr_pack["keys"])
    N = n_k * 4
    clean_flat = tr_pack["tifs"].reshape(N, 128, 128)
    pert_bank = np.empty((n_views, N, 128, 128), dtype=np.uint8)
    usable_d = [i for i in range(n_k) if tr_pack["usable_donor"][i]]
    all_acqs = [k[1:] for k in tr_pack["keys"]]
    rng = np.random.default_rng(seed)

    # Balanced probabilities favoring structured directional/hard_wall & real_bg clutter
    dom_probs = np.array([0.14, 0.16, 0.22, 0.30, 0.18], dtype=np.float64)
    for v in range(n_views):
        pos = 0
        for ki in range(n_k):
            d_ki = usable_d[int(rng.integers(len(usable_d)))]
            while all_acqs[d_ki] == all_acqs[ki]:
                d_ki = usable_d[int(rng.integers(len(usable_d)))]
            for pi in range(4):
                dom_id = int(rng.choice(5, p=dom_probs))
                pert_bank[v, pos] = s5.perturb_single_domain(
                    clean_flat[pos], dom_id, rng, tr_pack["tifs"][d_ki, pi], tr_pack["boxes"][d_ki]
                )
                pos += 1
    return clean_flat, pert_bank


def train_or_load_m1v3(
    tr_clean: np.ndarray,
    tr_pert_bank: np.ndarray,
    val_pack: dict,
    device: torch.device,
) -> tuple[CloudHeadV3ShiftEq2D, dict]:
    ckpt_p = OUT_DIR / "m1_v3_shifteq2d.pt"
    meta_p = OUT_DIR / "m1_v3_meta.json"
    if ckpt_p.exists() and meta_p.exists():
        m = CloudHeadV3ShiftEq2D().to(device)
        m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False))
        m.eval()
        print(f"\n[RESUME] Loaded frozen M1_v3 -> {ckpt_p.name}", flush=True)
        return m, json.loads(meta_p.read_text(encoding="utf-8"))

    print("\n" + "=" * 78)
    print("PHASE 1A: TRAINING FULL-CHIP SHIFT-EQUIVARIANT CLOUDHEAD v3 (M1_v3, target_reads==0)")
    print("=" * 78, flush=True)
    t0 = time.time()
    torch.manual_seed(BASE_SEED + 101)
    np.random.seed(BASE_SEED + 101)
    rng = np.random.default_rng(BASE_SEED + 101)

    # Build pure-source validation pairs (Panel A + Panel B 0px + Panel B +/-16px; Panel C sealed out!)
    va_clean, va_pert_bank = build_source_clutter_bank(val_pack, n_views=2, seed=BASE_SEED + 2000)
    N_va = len(va_clean)
    # Apply +/-16px circular shift to view 1 of val to validate shift equivariance!
    va_y0_list, va_y1_list = [va_clean], [va_pert_bank[0]]
    y0_sh = np.empty_like(va_clean)
    y1_sh = np.empty_like(va_clean)
    for i in range(N_va):
        sdy = int(rng.choice([-16, 16]))
        sdx = int(rng.choice([-16, 16]))
        y0_sh[i] = np.roll(np.roll(va_clean[i], sdy, axis=0), sdx, axis=1)
        y1_sh[i] = np.roll(np.roll(va_pert_bank[1, i], sdy, axis=0), sdx, axis=1)
    va_y0_list.append(y0_sh)
    va_y1_list.append(y1_sh)
    va_y0_all = np.concatenate(va_y0_list, axis=0)
    va_y1_all = np.concatenate(va_y1_list, axis=0)

    # Precompute exact GPU 16x16 targets for val
    va_tgt = np.empty((len(va_y0_all), 2, 16, 16), dtype=np.float32)
    for s in range(0, len(va_y0_all), 256):
        e = min(len(va_y0_all), s + 256)
        va_tgt[s:e] = compute_gt_16x16_targets_gpu(
            torch.from_numpy(va_y0_all[s:e]).to(device),
            torch.from_numpy(va_y1_all[s:e]).to(device),
        ).cpu().numpy()

    model = CloudHeadV3ShiftEq2D().to(device)
    ema_m = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=M1V3_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=M1V3_EPOCHS, eta_min=5e-5)

    N_tr = len(tr_clean)
    n_views = tr_pert_bank.shape[0]
    best_val_bce = 1e9
    best_sd = None

    for ep in range(1, M1V3_EPOCHS + 1):
        model.train()
        perm = rng.permutation(N_tr)
        tr_loss = 0.0
        n_b = 0
        for s in range(0, N_tr, M1V3_BATCH):
            idx = perm[s : s + M1V3_BATCH]
            v_sel = rng.integers(0, n_views, size=len(idx))
            y0_b = tr_clean[idx].copy()
            y1_b = tr_pert_bank[v_sel, idx].copy()
            # 50% random translation up to +/-20 px + random 90-deg flip/rot (isotropic physics!)
            for j in range(len(idx)):
                if rng.random() < 0.55:
                    sdy = int(rng.integers(-20, 21))
                    sdx = int(rng.integers(-20, 21))
                    y0_b[j] = np.roll(np.roll(y0_b[j], sdy, axis=0), sdx, axis=1)
                    y1_b[j] = np.roll(np.roll(y1_b[j], sdy, axis=0), sdx, axis=1)
                if rng.random() < 0.5:
                    y0_b[j] = y0_b[j][:, ::-1]
                    y1_b[j] = y1_b[j][:, ::-1]
                if rng.random() < 0.5:
                    y0_b[j] = y0_b[j][::-1, :]
                    y1_b[j] = y1_b[j][::-1, :]

            t0_g = torch.from_numpy(y0_b).to(device, non_blocking=True)
            t1_g = torch.from_numpy(y1_b).to(device, non_blocking=True)
            tgt = compute_gt_16x16_targets_gpu(t0_g, t1_g)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                x6 = build_m1v3_features_gpu(t1_g)
                lg = model.forward_logits(x6)
                # Emphasize reversal risk (2.0x) + tie risk (0.5x)
                loss = 2.0 * F.binary_cross_entropy_with_logits(lg[:, 0], tgt[:, 0]) + 0.5 * F.binary_cross_entropy_with_logits(lg[:, 1], tgt[:, 1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            update_ema(ema_m, model, 0.992)
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        # Pure-source val check
        ema_m.eval()
        va_bce_sum = 0.0
        va_mae_rev = 0.0
        with torch.no_grad():
            for s in range(0, len(va_y1_all), 256):
                e = min(len(va_y1_all), s + 256)
                t1_v = torch.from_numpy(va_y1_all[s:e]).to(device)
                tv = torch.from_numpy(va_tgt[s:e]).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                    lg_v = ema_m.forward_logits(build_m1v3_features_gpu(t1_v))
                bce = F.binary_cross_entropy_with_logits(lg_v[:, 0].float(), tv[:, 0])
                mae = (torch.sigmoid(lg_v[:, 0].float()) - tv[:, 0]).abs().mean()
                va_bce_sum += float(bce.item()) * (e - s)
                va_mae_rev += float(mae.item()) * (e - s)
        va_bce = va_bce_sum / len(va_y1_all)
        va_mae = va_mae_rev / len(va_y1_all)
        if va_bce < best_val_bce:
            best_val_bce = va_bce
            best_sd = copy.deepcopy(ema_m.state_dict())
        if ep in (1, 6, 12, 18, M1V3_EPOCHS):
            print(f"  [M1_v3 ep {ep:2d}/{M1V3_EPOCHS}] tr_loss={tr_loss/n_b:.4f} | val_rev_bce={va_bce:.4f} val_rev_mae={va_mae:.4f} ({time.time()-t0:.0f}s)", flush=True)

    ema_m.load_state_dict(best_sd)
    ema_m.eval()

    # Pure-source temperature calibration on val logits for rev & tie
    va_lgs = np.empty((len(va_y1_all), 2, 16, 16), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(va_y1_all), 256):
            e = min(len(va_y1_all), s + 256)
            t1_v = torch.from_numpy(va_y1_all[s:e]).to(device)
            va_lgs[s:e] = ema_m.forward_logits(build_m1v3_features_gpu(t1_v)).float().cpu().numpy()

    def fit_sig_T(lg_arr: np.ndarray, y_arr: np.ndarray) -> float:
        l_flat = lg_arr.ravel().astype(np.float64)
        y_flat = y_arr.ravel().astype(np.float64)
        def obj(T):
            z = np.clip(l_flat / T, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(-np.mean(y_flat * np.log(p + 1e-9) + (1.0 - y_flat) * np.log(1.0 - p + 1e-9)))
        res = minimize_scalar(obj, bounds=(0.3, 4.0), method="bounded")
        return round(float(res.x), 4)

    T_rev = fit_sig_T(va_lgs[:, 0], va_tgt[:, 0])
    T_tie = fit_sig_T(va_lgs[:, 1], va_tgt[:, 1])
    ema_m.temp_rev.fill_(T_rev)
    ema_m.temp_tie.fill_(T_tie)

    p_rev_val = 1.0 / (1.0 + np.exp(-np.clip(va_lgs[:, 0] / T_rev, -20, 20)))
    val_corr = float(np.corrcoef(p_rev_val.ravel(), va_tgt[:, 0].ravel())[0, 1])
    val_mae_cal = float(np.abs(p_rev_val - va_tgt[:, 0]).mean())

    torch.save(ema_m.state_dict(), ckpt_p)
    meta = {
        "n_params": int(sum(p.numel() for p in ema_m.parameters())),
        "best_val_rev_bce": round(best_val_bce, 5),
        "val_rev_mae_cal": round(val_mae_cal, 5),
        "val_rev_pearson_r": round(val_corr, 4),
        "temp_rev": T_rev,
        "temp_tie": T_tie,
        "ckpt_sha256": d.sha(ckpt_p),
        "elapsed_s": round(time.time() - t0, 1),
    }
    d.save_json(meta_p, meta)
    print(f"  [M1_v3 SAVED] params={meta['n_params']:,} | val_mae={val_mae_cal:.4f} r={val_corr:.4f} T_rev={T_rev} T_tie={T_tie} ({meta['elapsed_s']}s)", flush=True)
    return ema_m, meta


def lock_m1v3_on_lean_r4_and_step1_closure(
    val_pack: dict,
    test_pack: dict,
    r4_enc,
    m1_v2_bank: dict,
    m1_v3: CloudHeadV3ShiftEq2D,
    bp_mask_224: torch.Tensor,
    sorted_to_tid: np.ndarray,
    device: torch.device,
) -> tuple[dict, dict]:
    """
    Phase 1B (target_reads == 0):
      1. Locks (attn_start*, a_rev_attn*, a_rev_pool*) for M1_v3 on frozen Lean R4 using ONLY pure-source master_val
         (panel_b_sh0 + panel_b_sh16, with panel_a guard >= R4 - 1.2 pp).
      2. Runs exact Step 1 Oracle Closure Benchmark on master_test (Panel A, B 0/±16px, Unseen Panel C 0/±16px)
         comparing Lean_R4 vs M1_v2 vs M1_v3 vs M1_v3_Rot90 vs Full-Chip Oracle_16x16!
    """
    lock_p = OUT_DIR / "phase1_m1v3_r4_lock.json"
    step1_p = OUT_DIR / "phase1_step1_oracle_closure.json"
    if lock_p.exists() and step1_p.exists():
        print("[RESUME] Loaded Phase 1B M1_v3 lock & Step 1 closure.", flush=True)
        return json.loads(lock_p.read_text(encoding="utf-8")), json.loads(step1_p.read_text(encoding="utf-8"))

    print("\n" + "=" * 78)
    print("PHASE 1B: LOCKING M1_v3 ON FROZEN LEAN R4 + STEP 1 ORACLE CLOSURE (target_reads==0)")
    print("=" * 78, flush=True)

    # 1. Pure-source master_val panels for M1_v3 locking
    vp_a = s4a.build_source_panel_with_shift(val_pack, "panel_a_std", 0, 611000)
    vp_b0 = s4a.build_source_panel_with_shift(val_pack, "panel_b_hard_dir", 0, 612000)
    vp_b16 = s4a.build_source_panel_with_shift(val_pack, "panel_b_hard_dir", 16, 613000)

    val_cache = {}
    for k, pk in [("a", vp_a), ("b0", vp_b0), ("b16", vp_b16)]:
        _, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, pk["imgs"], bp_mask_224, sorted_to_tid, device, cache_block=10)
        p16 = predict_m1v3_maps(m1_v3, pk["imgs"], device)[:, 0]
        dp14 = project_m1v3_to_r4_14x14(p16)
        val_cache[k] = {"lbls": pk["lbls"], "L_r4": L_r4, "pre10": pre10, "dp14": dp14, "r4_acc": float((L_r4.argmax(1) == pk["lbls"]).mean())}

    r4_a_acc = val_cache["a"]["r4_acc"]
    best_cfg = None
    best_score = -1.0
    grid_rows = []
    # Focused physically meaningful grid around Stage 4A operating regime
    for a_attn in (0.0, 2.0, 3.0, 4.5, 6.0):
        for a_pool in (4.0, 7.5, 11.2, 15.0):
            accs = {}
            for k in ("a", "b0", "b16"):
                Lg, _ = s4a.forward_lean_r4_from_cache(
                    r4_enc, val_cache[k]["pre10"], 10, val_cache[k]["dp14"], 10, a_attn, a_pool, sorted_to_tid, device
                )
                accs[k] = float((Lg.argmax(1) == val_cache[k]["lbls"]).mean())
            sc = 0.5 * (accs["b0"] + accs["b16"])
            guard_ok = accs["a"] >= (r4_a_acc - 0.012)
            grid_rows.append({"a_attn": a_attn, "a_pool": a_pool, "a": round(accs["a"], 5), "b0": round(accs["b0"], 5), "b16": round(accs["b16"], 5), "stress_mean": round(sc, 5), "guard_ok": guard_ok})
            if guard_ok and sc > best_score:
                best_score = sc
                best_cfg = {"attn_start": 10, "a_rev_attn": a_attn, "a_rev_pool": a_pool, "val_stress_mean": round(sc, 5), "val_a": round(accs["a"], 5), "val_b0": round(accs["b0"], 5), "val_b16": round(accs["b16"], 5)}

    # Also score Stage 4A's M1_v2 on exact same val panels for strict source-only comparison
    v2_accs = {}
    for k, pk in [("a", vp_a), ("b0", vp_b0), ("b16", vp_b16)]:
        cm2 = s5.compute_m1_fixed_maps_full(pk["imgs"], m1_v2_bank, device, BASE_SEED + 615000)
        z0 = np.zeros(len(pk["lbls"]), dtype=np.int64)
        dp2 = s4a.project_and_center_rev_maps(cm2["Ea_rev"], z0, z0)
        Lg2, _ = s4a.forward_lean_r4_from_cache(r4_enc, val_cache[k]["pre10"], 10, dp2, 10, 3.0, 11.2, sorted_to_tid, device)
        v2_accs[k] = round(float((Lg2.argmax(1) == pk["lbls"]).mean()), 5)
    v2_stress = round(0.5 * (v2_accs["b0"] + v2_accs["b16"]), 5)

    del val_cache
    torch.cuda.empty_cache()

    lock_info = {
        "m1v3_locked": best_cfg,
        "m1v2_val_stress_mean": v2_stress,
        "m1v2_val_by_panel": v2_accs,
        "r4_val_panel_a": round(r4_a_acc, 5),
        "m1v3_beats_m1v2_on_val": bool(best_cfg["val_stress_mean"] > v2_stress),
        "grid_rows": grid_rows,
    }
    d.save_json(lock_p, lock_info)
    print(
        f"  [M1_v3 LOCK] a_attn*={best_cfg['a_rev_attn']}, a_pool*={best_cfg['a_rev_pool']} | "
        f"val stress: M1_v3={best_cfg['val_stress_mean']*100:.2f}% vs M1_v2={v2_stress*100:.2f}% "
        f"(b0={best_cfg['val_b0']*100:.2f}% vs {v2_accs['b0']*100:.2f}%, b16={best_cfg['val_b16']*100:.2f}% vs {v2_accs['b16']*100:.2f}%)",
        flush=True,
    )

    # 2. Step 1 Oracle Closure Benchmark on master_test (5 panels, including 100% Unseen Panel C 0 & ±16px!)
    specs = [
        ("panel_a_sh0", "panel_a_std", 0, 311000),
        ("panel_b_sh0", "panel_b_hard_dir", 0, 312000),
        ("panel_b_sh16", "panel_b_hard_dir", 16, 313000),
        ("panel_c_sh0", "panel_c_unseen", 0, 314000),
        ("panel_c_sh16", "panel_c_unseen", 16, 315000),
    ]
    n_k = len(test_pack["keys"])
    N = n_k * 4
    z0 = np.zeros(N, dtype=np.int64)
    usable_d = [i for i in range(n_k) if test_pack["usable_donor"][i]]
    all_acqs = [k[1:] for k in test_pack["keys"]]
    step1_out = {}

    for pname, ptype, sh, soff in specs:
        rng = np.random.default_rng(BASE_SEED + soff)
        imgs_y0 = np.empty((N, 128, 128), dtype=np.uint8)
        imgs_y1 = np.empty((N, 128, 128), dtype=np.uint8)
        lbls = np.empty(N, dtype=np.int64)
        acqs = []
        fams_k = np.resize(np.arange(3), n_k)
        rng.shuffle(fams_k)
        pos = 0
        for ki in range(n_k):
            k = test_pack["keys"][ki]
            acq_s = "|".join(map(str, k[1:]))
            fam = d.FAMILIES[int(fams_k[ki])]
            use_agc = bool(rng.random() < 0.50)
            d_ki = -1
            if (ptype == "panel_a_std" and fam == "real_bg") or (ptype == "panel_c_unseen"):
                while True:
                    cand = usable_d[int(rng.integers(len(usable_d)))]
                    if all_acqs[cand] != all_acqs[ki]:
                        d_ki = cand
                        break
            for pi in range(4):
                y0 = test_pack["tifs"][ki, pi]
                if ptype == "panel_a_std":
                    y1 = s2c.native_coherent_perturb(y0, fam, rng, test_pack["tifs"][d_ki, pi] if d_ki >= 0 else None, test_pack["boxes"][d_ki] if d_ki >= 0 else None, False, use_agc)
                elif ptype == "panel_b_hard_dir":
                    y1 = s2d.native_hard_localized_directional(y0, rng, use_agc)
                else:
                    y1 = s2e.native_unseen_panel_c(y0, test_pack["tifs"][d_ki, pi], test_pack["boxes"][d_ki], rng, use_agc)
                if sh > 0:
                    sdy = sh if (rng.random() < 0.5) else -sh
                    sdx = sh if (rng.random() < 0.5) else -sh
                    y0 = np.roll(np.roll(y0, sdy, axis=0), sdx, axis=1)
                    y1 = np.roll(np.roll(y1, sdy, axis=0), sdx, axis=1)
                imgs_y0[pos], imgs_y1[pos] = y0, y1
                lbls[pos] = test_pack["lbls"][ki]
                acqs.append(acq_s)
                pos += 1

        # Exact full-chip 16x16 Oracle f_rev
        ora16 = np.empty((N, 16, 16), dtype=np.float32)
        for s in range(0, N, 256):
            e = min(N, s + 256)
            ora16[s:e] = compute_gt_16x16_targets_gpu(torch.from_numpy(imgs_y0[s:e]).to(device), torch.from_numpy(imgs_y1[s:e]).to(device))[:, 0].cpu().numpy()

        cm2 = s5.compute_m1_fixed_maps_full(imgs_y1, m1_v2_bank, device, BASE_SEED + soff + 10)
        p16_v3 = predict_m1v3_maps(m1_v3, imgs_y1, device)[:, 0]
        p16_rot = make_rot90_16x16_control(p16_v3, BASE_SEED + soff + 99)

        _, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, imgs_y1, bp_mask_224, sorted_to_tid, device, cache_block=10)
        lgs = {"Lean_R4": L_r4}

        dp_v2 = s4a.project_and_center_rev_maps(cm2["Ea_rev"], z0, z0)
        lgs["M1_v2"], _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10, 10, dp_v2, 10, 3.0, 11.2, sorted_to_tid, device)

        for ak, arr16 in [("M1_v3", p16_v3), ("M1_v3_Rot90", p16_rot), ("Oracle_16x16", ora16)]:
            dp14 = project_m1v3_to_r4_14x14(arr16)
            lgs[ak], _ = s4a.forward_lean_r4_from_cache(
                r4_enc, pre10, 10, dp14, 10, best_cfg["a_rev_attn"], best_cfg["a_rev_pool"], sorted_to_tid, device
            )
        acqs_arr = np.array(acqs)
        top1s = {ak: round(float((v.argmax(1) == lbls).mean()), 6) for ak, v in lgs.items()}
        c_v3_r4 = s2d.paired_contrast_full(lgs["M1_v3"], lgs["Lean_R4"], lbls, acqs_arr, BASE_SEED + 1)
        c_v3_v2 = s2d.paired_contrast_full(lgs["M1_v3"], lgs["M1_v2"], lbls, acqs_arr, BASE_SEED + 2)
        c_v3_rot = s2d.paired_contrast_full(lgs["M1_v3"], lgs["M1_v3_Rot90"], lbls, acqs_arr, BASE_SEED + 3)
        c_ora_v3 = s2d.paired_contrast_full(lgs["Oracle_16x16"], lgs["M1_v3"], lbls, acqs_arr, BASE_SEED + 4)
        c_ora_r4 = s2d.paired_contrast_full(lgs["Oracle_16x16"], lgs["Lean_R4"], lbls, acqs_arr, BASE_SEED + 5)
        cap_v3 = round(c_v3_r4["acc_diff"]["diff"] / max(c_ora_r4["acc_diff"]["diff"], 1e-6), 4) if c_ora_r4["acc_diff"]["diff"] > 0.002 else None

        step1_out[pname] = {
            "top1": top1s,
            "M1_v3_minus_LeanR4": c_v3_r4,
            "M1_v3_minus_M1_v2": c_v3_v2,
            "M1_v3_minus_Rot90": c_v3_rot,
            "Oracle16_minus_M1_v3": c_ora_v3,
            "m1v3_oracle_capture_ratio": cap_v3,
        }
        print(
            f"  [Closure {pname:12s}] R4={top1s['Lean_R4']*100:5.2f}% | M1_v2={top1s['M1_v2']*100:5.2f}% -> M1_v3={top1s['M1_v3']*100:5.2f}% "
            f"(Rot90={top1s['M1_v3_Rot90']*100:5.2f}%) | Ora16={top1s['Oracle_16x16']*100:5.2f}% | "
            f"v3-v2={c_v3_v2['acc_diff']['diff']*100:+5.2f}pp [{c_v3_v2['acc_diff']['ci95_lo']*100:+5.2f},{c_v3_v2['acc_diff']['ci95_hi']*100:+5.2f}] | cap={cap_v3}",
            flush=True,
        )
        del pre10, lgs
        torch.cuda.empty_cache()

    assert d.base.AUDIT.target_reads == 0
    d.save_json(step1_p, step1_out)
    return lock_info, step1_out


# =============================================================================
# PHASE 2: TRAIN 3 PAIRED SEEDS x 3 LOCAL ARMS (Res18_NoM1, Res18_M1v3, ViT_M1v3)
# =============================================================================
@torch.no_grad()
def eval_local_res18(model: LocalRes18SIPC, imgs_u8: np.ndarray, boxes56: np.ndarray, m1v3_16: np.ndarray, bp56: torch.Tensor, device: torch.device, bs: int = 256) -> np.ndarray:
    model.eval()
    N = len(imgs_u8)
    crops = s5.extract_crops_56_u8(imgs_u8, boxes56)
    out = np.empty((N, 40), dtype=np.float32)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        cb = torch.from_numpy(crops[s:e]).to(device, non_blocking=True)
        x4 = s5.build_anti_agc_4ch_local(cb, bp56)
        r16 = torch.from_numpy(m1v3_16[s:e]).to(device, non_blocking=True)
        bx = torch.from_numpy(boxes56[s:e]).to(device, non_blocking=True)
        r7 = sample_m1v3_to_crop_grid(r16, bx, CROP56, 7)
        with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
            lg, _, _ = model(x4, r7)
        out[s:e] = lg.float().cpu().numpy()
    return out


@torch.no_grad()
def precompute_vit_h14(model: LocalViTSIPC, imgs_u8: np.ndarray, boxes64: np.ndarray, device: torch.device, bs: int = 128) -> np.ndarray:
    """Computes frozen blocks[0..13] tokens (N, 196, 512) float16 ONCE per crop set (bit-exact)."""
    model.eval()
    N = len(imgs_u8)
    canvas = build_soft_centered_canvas_64(imgs_u8, boxes64)
    out = np.empty((N, 196, 512), dtype=np.float16)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        x01 = torch.from_numpy(canvas[s:e]).to(device, non_blocking=True).unsqueeze(1)
        x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
            h14 = model.forward_0_13(x224)
        out[s:e] = h14.half().cpu().numpy()
    return out


@torch.no_grad()
def eval_local_vit_from_h14_multi(
    model: LocalViTSIPC, h14_arr: np.ndarray, boxes64: np.ndarray,
    m1v3_16: np.ndarray, m1v3_rot_16: np.ndarray, device: torch.device, bs: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs blocks[14..29] ONCE and evaluates (m1v3, nom1, rot90) from exact same x29 -> 9x faster!"""
    model.eval()
    N = len(h14_arr)
    out_m1 = np.empty((N, 40), dtype=np.float32)
    out_no = np.empty((N, 40), dtype=np.float32)
    out_rt = np.empty((N, 40), dtype=np.float32)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        hb = torch.from_numpy(h14_arr[s:e]).to(device, non_blocking=True)
        bx = torch.from_numpy(boxes64[s:e]).to(device, non_blocking=True)
        r14, act14 = sample_m1v3_for_centered_canvas_14x14(torch.from_numpy(m1v3_16[s:e]).to(device, non_blocking=True), bx)
        r14_rt, _ = sample_m1v3_for_centered_canvas_14x14(torch.from_numpy(m1v3_rot_16[s:e]).to(device, non_blocking=True), bx)
        with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
            x = hb
            for blk in model.enc.blocks[14:]:
                x = blk(x, None, None)
            out_m1[s:e] = model.pool_from_x29(x, r14, act14, True).float().cpu().numpy()
            out_no[s:e] = model.pool_from_x29(x, r14, act14, False).float().cpu().numpy()
            out_rt[s:e] = model.pool_from_x29(x, r14_rt, act14, True).float().cpu().numpy()
    return out_m1, out_no, out_rt


@torch.no_grad()
def eval_local_vit_from_h14(
    model: LocalViTSIPC, h14_arr: np.ndarray, boxes64: np.ndarray, m1v3_16: np.ndarray,
    device: torch.device, use_risk: bool = True, bs: int = 256,
) -> np.ndarray:
    model.eval()
    N = len(h14_arr)
    out = np.empty((N, 40), dtype=np.float32)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        hb = torch.from_numpy(h14_arr[s:e]).to(device, non_blocking=True)
        bx = torch.from_numpy(boxes64[s:e]).to(device, non_blocking=True)
        r14, act14 = sample_m1v3_for_centered_canvas_14x14(torch.from_numpy(m1v3_16[s:e]).to(device, non_blocking=True), bx)
        with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
            out[s:e] = model.forward_from_h14(hb, r14, act14, use_risk=use_risk).float().cpu().numpy()
    return out


@torch.no_grad()
def eval_local_vit(
    model: LocalViTSIPC, imgs_u8: np.ndarray, boxes64: np.ndarray, m1v3_16: np.ndarray,
    device: torch.device, use_risk: bool = True, bs: int = 128,
) -> np.ndarray:
    model.eval()
    N = len(imgs_u8)
    canvas = build_soft_centered_canvas_64(imgs_u8, boxes64)
    out = np.empty((N, 40), dtype=np.float32)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        x01 = torch.from_numpy(canvas[s:e]).to(device, non_blocking=True).unsqueeze(1)
        x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        r16 = torch.from_numpy(m1v3_16[s:e]).to(device, non_blocking=True)
        bx = torch.from_numpy(boxes64[s:e]).to(device, non_blocking=True)
        r14, act14 = sample_m1v3_for_centered_canvas_14x14(r16, bx)
        with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
            lg = model(x224, r14, act14, use_risk=use_risk)
        out[s:e] = lg.float().cpu().numpy()
    return out


def train_local_res18_pair_for_seed(
    sd: int,
    tr_clean: np.ndarray,
    tr_pert_bank: np.ndarray,
    tr_lbls: np.ndarray,
    tr_peaks: np.ndarray,
    tr_m1_clean: np.ndarray,
    tr_m1_pert: np.ndarray,
    val_panels: dict,
    bp56: torch.Tensor,
    device: torch.device,
) -> tuple[dict, dict]:
    """Trains A1_Res18_NoM1 & A2_Res18_M1v3 from BIT-IDENTICAL init weights for one seed."""
    models = {}
    meta = {"seed": sd, "arms": {}}
    # Create identical base init for this seed
    torch.manual_seed(sd)
    base_init = LocalRes18SIPC(use_risk=True)
    init_digest = s5.model_state_digest(base_init)
    meta["res18_init_digest"] = init_digest

    for arm_name, use_risk, use_pair_inv in [
        ("A1_Res18_NoM1", False, False),
        ("A2_Res18_M1v3", True, True),
    ]:
        ckpt_p = OUT_DIR / f"seed{sd}_{arm_name}.pt"
        if ckpt_p.exists():
            m = LocalRes18SIPC(use_risk=use_risk).to("cpu")
            m.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=False))
            m.eval()
            models[arm_name] = m
            meta["arms"][arm_name] = {"ckpt_sha256": d.sha(ckpt_p), "resumed": True}
            print(f"  [RESUME] Loaded {ckpt_p.name}", flush=True)
            continue

        t0 = time.time()
        rng = np.random.default_rng(sd + 500)
        torch.manual_seed(sd + 500)
        m = LocalRes18SIPC(use_risk=use_risk).to(device)
        m.load_state_dict(copy.deepcopy(base_init.state_dict()))
        assert s5.model_state_digest(m) == init_digest
        ema_m = copy.deepcopy(m).eval()

        opt = torch.optim.AdamW(m.parameters(), lr=RES18_LR, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RES18_EPOCHS, eta_min=3e-5)

        N_tr = len(tr_clean)
        n_views = tr_pert_bank.shape[0]
        best_val = -1.0
        best_sd = None
        best_ep = 0

        for ep in range(1, RES18_EPOCHS + 1):
            m.train()
            perm = rng.permutation(N_tr)
            for s in range(0, N_tr, RES18_BATCH):
                idx = perm[s : s + RES18_BATCH]
                B = len(idx)
                # Shared R4Loc56 coordinates + calibrated +/-10 px peak jitter!
                jx = rng.integers(-JITTER_PX, JITTER_PX + 1, size=B)
                jy = rng.integers(-JITTER_PX, JITTER_PX + 1, size=B)
                bxs = peaks_to_boxes(tr_peaks[idx, 0] + jx, tr_peaks[idx, 1] + jy, CROP56)
                v1 = rng.integers(0, n_views, size=B)
                v2 = (v1 + rng.integers(1, n_views, size=B)) % n_views

                # View 1: 35% clean + 65% perturbed; View 2: always perturbed (paired counterfactual!)
                use_cln = rng.random(B) < 0.35
                img1 = np.where(use_cln[:, None, None], tr_clean[idx], tr_pert_bank[v1, idx])
                m1_1 = np.where(use_cln[:, None, None, None], tr_m1_clean[idx], tr_m1_pert[v1, idx])
                img2 = tr_pert_bank[v2, idx]
                m1_2 = tr_m1_pert[v2, idx]

                c1 = torch.from_numpy(s5.extract_crops_56_u8(img1, bxs)).to(device, non_blocking=True)
                c2 = torch.from_numpy(s5.extract_crops_56_u8(img2, bxs)).to(device, non_blocking=True)
                yb = torch.from_numpy(tr_lbls[idx]).to(device, non_blocking=True)
                bx_t = torch.from_numpy(bxs).to(device, non_blocking=True)
                r7_1 = sample_m1v3_to_crop_grid(torch.from_numpy(m1_1).to(device, non_blocking=True), bx_t, CROP56, 7)
                r7_2 = sample_m1v3_to_crop_grid(torch.from_numpy(m1_2).to(device, non_blocking=True), bx_t, CROP56, 7)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                    x1 = s5.build_anti_agc_4ch_local(c1, bp56)
                    x2 = s5.build_anti_agc_4ch_local(c2, bp56)
                    lg1, f1, _ = m(x1, r7_1)
                    lg2, f2, _ = m(x2, r7_2)
                    loss = 0.5 * (F.cross_entropy(lg1, yb, label_smoothing=0.05) + F.cross_entropy(lg2, yb, label_smoothing=0.05))
                    if use_pair_inv:
                        # Visibility-weighted same-part feature invariance + symmetric KL logit invariance
                        m_clr = ((1.0 - r7_1[:, 0]) * (1.0 - r7_2[:, 0])).clamp(0.05, 1.0)  # (B, 7, 7)
                        f1n = F.normalize(f1.float(), dim=1)
                        f2n = F.normalize(f2.float(), dim=1)
                        part_cos = (1.0 - (f1n * f2n).sum(dim=1)) * m_clr
                        loss_part = part_cos.sum(dim=(1, 2)) / m_clr.sum(dim=(1, 2)).clamp_min(1.0)
                        p1 = F.softmax(lg1.float() / 1.5, dim=1)
                        p2 = F.softmax(lg2.float() / 1.5, dim=1)
                        kl = 0.5 * (F.kl_div(torch.log(p1 + 1e-8), p2.detach(), reduction="batchmean") + F.kl_div(torch.log(p2 + 1e-8), p1.detach(), reduction="batchmean"))
                        loss = loss + 0.45 * loss_part.mean() + 0.30 * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
                update_ema(ema_m, m, EMA_DECAY)
            sched.step()

            if ep >= 8 or ep == RES18_EPOCHS:
                va_b0 = eval_local_res18(ema_m, val_panels["panel_b_sh0"]["imgs"], val_panels["panel_b_sh0"]["boxes56"], val_panels["panel_b_sh0"]["m1v3"], bp56, device)
                va_b16 = eval_local_res18(ema_m, val_panels["panel_b_sh16"]["imgs"], val_panels["panel_b_sh16"]["boxes56"], val_panels["panel_b_sh16"]["m1v3"], bp56, device)
                sc = 0.5 * (float((va_b0.argmax(1) == val_panels["panel_b_sh0"]["lbls"]).mean()) + float((va_b16.argmax(1) == val_panels["panel_b_sh16"]["lbls"]).mean()))
                if sc > best_val:
                    best_val = sc
                    best_ep = ep
                    best_sd = copy.deepcopy(ema_m.state_dict())

        ema_m.load_state_dict(best_sd)
        ema_m.eval()
        torch.save(ema_m.state_dict(), ckpt_p)
        a_rev = float(F.softplus(ema_m.net.u_rev).item()) if use_risk else 0.0
        a_tie = float(F.softplus(ema_m.net.u_tie).item()) if use_risk else 0.0
        models[arm_name] = ema_m.cpu()
        meta["arms"][arm_name] = {
            "best_epoch": best_ep,
            "best_val_stress": round(best_val, 5),
            "learned_a_rev": round(a_rev, 3),
            "learned_a_tie": round(a_tie, 3),
            "ckpt_sha256": d.sha(ckpt_p),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"  [Seed {sd} {arm_name:14s}] best_ep={best_ep:2d} val_stress={best_val*100:.2f}% "
            f"(a_rev={a_rev:.2f}, a_tie={a_tie:.2f}) ({time.time()-t0:.0f}s)",
            flush=True,
        )
        torch.cuda.empty_cache()

    return models, meta


def train_local_vit_for_seed(
    sd: int,
    tr_clean: np.ndarray,
    tr_pert_bank: np.ndarray,
    tr_lbls: np.ndarray,
    tr_peaks: np.ndarray,
    tr_m1_clean: np.ndarray,
    tr_m1_pert: np.ndarray,
    val_panels: dict,
    device: torch.device,
) -> tuple[LocalViTSIPC, dict]:
    """
    Trains A3_ViT_M1v3: SARATR-X checkpoint-600.pth HiViT-B (blocks[0..13] frozen) on
    zero-box R4Loc64 soft-Tukey native-scale 128x128->224x224 canvas + M1_v3 14x14 risk pooling
    with SAM (rho=0.08) + MixUp (alpha=0.6) + EMA + DropPath (0.2) + counterfactual clutter!
    """
    ckpt_p = OUT_DIR / f"seed{sd}_A3_ViT_M1v3.pt"
    if ckpt_p.exists():
        m = LocalViTSIPC(drop_path_rate=0.0).to("cpu")
        m.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=False))
        m.eval()
        print(f"  [RESUME] Loaded {ckpt_p.name}", flush=True)
        return m, {"ckpt_sha256": d.sha(ckpt_p), "resumed": True}

    t0 = time.time()
    torch.manual_seed(sd + 900)
    np.random.seed(sd + 900)
    rng = np.random.default_rng(sd + 900)

    m = LocalViTSIPC(drop_path_rate=VIT_DROP_PATH, freeze_until=14).to(device)
    ema_m = copy.deepcopy(m).eval()
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = SAM(trainable, torch.optim.AdamW, rho=VIT_SAM_RHO, lr=VIT_LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt.base_optimizer, T_max=VIT_EPOCHS, eta_min=1e-5)

    N_tr = len(tr_clean)
    n_views = tr_pert_bank.shape[0]
    best_val = -1.0
    best_sd = None
    best_ep = 0
    start_ep = 1

    # Precompute frozen blocks[0..13] val h14 ONCE (bit-exact, saves ~12 min!)
    val_h14_b0 = precompute_vit_h14(m, val_panels["panel_b_sh0"]["imgs"], val_panels["panel_b_sh0"]["boxes64"], device)
    val_h14_b16 = precompute_vit_h14(m, val_panels["panel_b_sh16"]["imgs"], val_panels["panel_b_sh16"]["boxes64"], device)

    # Per-epoch crash-proof resume support!
    resume_p = OUT_DIR / f"seed{sd}_A3_ViT_M1v3_resume.pt"
    if resume_p.exists():
        ck_r = torch.load(resume_p, map_location=device, weights_only=False)
        m.load_state_dict(ck_r["model"])
        ema_m.load_state_dict(ck_r["ema"])
        opt.base_optimizer.load_state_dict(ck_r["opt"])
        sched.load_state_dict(ck_r["sched"])
        best_val = float(ck_r["best_val"])
        best_ep = int(ck_r["best_ep"])
        best_sd = ck_r["best_sd"]
        start_ep = int(ck_r["ep"]) + 1
        rng.bit_generator.state = ck_r["rng_state"]
        print(f"  [RESUME-EP] Seed {sd} A3_ViT_M1v3 resuming at ep {start_ep}/{VIT_EPOCHS} (best_val={best_val*100:.2f}% @ ep {best_ep})", flush=True)

    for ep in range(start_ep, VIT_EPOCHS + 1):
        ep_t0 = time.time()
        m.train()
        # Keep frozen blocks[0..13] in eval mode for deterministic norm/dropout
        m.enc.patch_embed.eval()
        for bi in range(14):
            m.enc.blocks[bi].eval()

        perm = rng.permutation(N_tr)
        for s in range(0, N_tr, VIT_BATCH):
            idx = perm[s : s + VIT_BATCH]
            B = len(idx)
            jx = rng.integers(-JITTER_PX, JITTER_PX + 1, size=B)
            jy = rng.integers(-JITTER_PX, JITTER_PX + 1, size=B)
            bxs = peaks_to_boxes(tr_peaks[idx, 0] + jx, tr_peaks[idx, 1] + jy, CROP64)

            # Mix clean (35%) and counterfactual perturbed chips (65%)!
            v_sel = rng.integers(0, n_views, size=B)
            use_cln = rng.random(B) < 0.35
            imgs_b = np.where(use_cln[:, None, None], tr_clean[idx], tr_pert_bank[v_sel, idx])
            m1_b = np.where(use_cln[:, None, None, None], tr_m1_clean[idx], tr_m1_pert[v_sel, idx])

            canvas = build_soft_centered_canvas_64(imgs_b, bxs)
            x01 = torch.from_numpy(canvas).to(device, non_blocking=True).unsqueeze(1)
            x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            yb = torch.from_numpy(tr_lbls[idx]).to(device, non_blocking=True)
            r14, act14 = sample_m1v3_for_centered_canvas_14x14(
                torch.from_numpy(m1_b).to(device, non_blocking=True),
                torch.from_numpy(bxs).to(device, non_blocking=True),
            )

            # MixUp (alpha=0.6) applied coherently to BOTH image canvas AND M1_v3 risk map!
            lam = float(rng.beta(VIT_MIXUP_ALPHA, VIT_MIXUP_ALPHA))
            mp = torch.randperm(B, device=device)
            x_mix = lam * x224 + (1.0 - lam) * x224[mp]
            r_mix = lam * r14 + (1.0 - lam) * r14[mp]
            y_b2 = yb[mp]

            # Precompute frozen blocks[0..13] ONCE for both SAM steps -> 2x faster!
            with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                h14 = m.forward_0_13(x_mix)

            # SAM step 1
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                lg = m.forward_from_h14(h14, r_mix, act14, use_risk=True)
                loss = lam * F.cross_entropy(lg, yb, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(lg, y_b2, label_smoothing=0.05)
            loss.backward()
            opt.first_step(zero_grad=True)

            # SAM step 2 (reusing exact frozen h14!)
            with torch.amp.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                lg2 = m.forward_from_h14(h14, r_mix, act14, use_risk=True)
                loss2 = lam * F.cross_entropy(lg2, yb, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(lg2, y_b2, label_smoothing=0.05)
            loss2.backward()
            opt.second_step(zero_grad=True, grad_clip=5.0)
            update_ema(ema_m, m, EMA_DECAY)
        sched.step()

        sc_str = ""
        if ep >= 6 or ep == VIT_EPOCHS:
            va_b0 = eval_local_vit_from_h14(ema_m, val_h14_b0, val_panels["panel_b_sh0"]["boxes64"], val_panels["panel_b_sh0"]["m1v3"], device, True)
            va_b16 = eval_local_vit_from_h14(ema_m, val_h14_b16, val_panels["panel_b_sh16"]["boxes64"], val_panels["panel_b_sh16"]["m1v3"], device, True)
            sc = 0.5 * (float((va_b0.argmax(1) == val_panels["panel_b_sh0"]["lbls"]).mean()) + float((va_b16.argmax(1) == val_panels["panel_b_sh16"]["lbls"]).mean()))
            sc_str = f" val_stress={sc*100:.2f}%"
            if sc > best_val:
                best_val = sc
                best_ep = ep
                best_sd = copy.deepcopy(ema_m.state_dict())
        print(f"    [Seed {sd} ViT ep {ep:2d}/{VIT_EPOCHS}] {time.time()-ep_t0:.0f}s{sc_str}", flush=True)
        torch.save({
            "ep": ep, "model": m.state_dict(), "ema": ema_m.state_dict(),
            "opt": opt.base_optimizer.state_dict(), "sched": sched.state_dict(),
            "best_val": best_val, "best_ep": best_ep, "best_sd": best_sd,
            "rng_state": rng.bit_generator.state,
        }, resume_p)

    ema_m.load_state_dict(best_sd)
    ema_m.eval()
    torch.save(ema_m.state_dict(), ckpt_p)
    if resume_p.exists():
        resume_p.unlink()
    a_rev = float(F.softplus(ema_m.u_rev).item())
    a_tie = float(F.softplus(ema_m.u_tie).item())
    meta = {
        "best_epoch": best_ep,
        "best_val_stress": round(best_val, 5),
        "learned_a_rev": round(a_rev, 3),
        "learned_a_tie": round(a_tie, 3),
        "ckpt_sha256": d.sha(ckpt_p),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [Seed {sd} A3_ViT_M1v3   ] best_ep={best_ep:2d} val_stress={best_val*100:.2f}% "
        f"(a_rev={a_rev:.2f}, a_tie={a_tie:.2f}) ({time.time()-t0:.0f}s)",
        flush=True,
    )
    torch.cuda.empty_cache()
    return ema_m.cpu(), meta


# =============================================================================
# PHASE 3: PURE-SOURCE TEMPERATURE CALIBRATION & RELGATE-TAIL LOCK
# =============================================================================
def lock_tail_fusion_pure_source(
    val_panels: dict,
    res18_models: dict,
    vit_models: dict,
    bp56: torch.Tensor,
    device: torch.device,
) -> dict:
    """
    Locks ALL temperatures (T_g*, T_c*, T_v*) and nested Tail fusion parameters
    (RawStatic, CalStatic, RelRiskOnly, RelGate-Tail) strictly on pure-source master_val
    (non-memorized stressed panels: panel_a, panel_b_sh0, panel_b_sh16; clean guard preserved).
    target_reads == 0 strictly enforced!
    """
    print("\n" + "=" * 78)
    print("PHASE 3: PURE-SOURCE CALIBRATION & RELGATE-TAIL LOCK (target_reads == 0)")
    print("=" * 78, flush=True)

    # Collect per-seed val logits on (clean, panel_a, panel_b_sh0, panel_b_sh16)
    pnames = ("clean", "panel_a", "panel_b_sh0", "panel_b_sh16")
    val_L = {p: {"Lg": val_panels[p]["L_r4_m1v3"], "Lc": {}, "Lv": {}, "r_ext": val_panels[p]["r_ext"], "r_loc": val_panels[p]["r_loc"], "y": val_panels[p]["lbls"]} for p in pnames}
    for sd in SEEDS:
        mc = res18_models[sd]["A2_Res18_M1v3"].to(device)
        mv = vit_models[sd].to(device)
        for p in pnames:
            val_L[p]["Lc"][sd] = eval_local_res18(mc, val_panels[p]["imgs"], val_panels[p]["boxes56"], val_panels[p]["m1v3"], bp56, device)
            val_L[p]["Lv"][sd] = eval_local_vit(mv, val_panels[p]["imgs"], val_panels[p]["boxes64"], val_panels[p]["m1v3"], device, True)
        mc.cpu()
        mv.cpu()
    torch.cuda.empty_cache()

    # 1. Temperature calibration on stressed val (panel_a + panel_b_sh0 + panel_b_sh16)
    st_panels = ("panel_a", "panel_b_sh0", "panel_b_sh16")
    Lg_st = np.concatenate([val_L[p]["Lg"] for p in st_panels], axis=0)
    y_st = np.concatenate([val_L[p]["y"] for p in st_panels], axis=0)
    T_g = fit_temperature_nll(Lg_st, y_st)
    T_c = round(float(np.mean([fit_temperature_nll(np.concatenate([val_L[p]["Lc"][sd] for p in st_panels], axis=0), y_st) for sd in SEEDS])), 4)
    T_v = round(float(np.mean([fit_temperature_nll(np.concatenate([val_L[p]["Lv"][sd] for p in st_panels], axis=0), y_st) for sd in SEEDS])), 4)
    print(f"  [Temp Cal on Stressed master_val] T_g*={T_g:.4f} | T_c*(Res18)={T_c:.4f} | T_v*(ViT)={T_v:.4f}", flush=True)

    r4_a_acc = float((val_L["panel_a"]["Lg"].argmax(1) == val_L["panel_a"]["y"]).mean())
    guard_floor = r4_a_acc - 0.010

    def score_2br(branch_key: str, T_l: float, a0: float, br: float, bu: float, use_cal: bool) -> tuple[float, float]:
        sc_list, a_list = [], []
        for sd in SEEDS:
            pa = fuse_2branch_relgate(val_L["panel_a"]["Lg"], val_L["panel_a"][branch_key][sd], val_L["panel_a"]["r_ext"], val_L["panel_a"]["r_loc"], T_g, T_l, a0, br, bu, use_cal)
            p0 = fuse_2branch_relgate(val_L["panel_b_sh0"]["Lg"], val_L["panel_b_sh0"][branch_key][sd], val_L["panel_b_sh0"]["r_ext"], val_L["panel_b_sh0"]["r_loc"], T_g, T_l, a0, br, bu, use_cal)
            p16 = fuse_2branch_relgate(val_L["panel_b_sh16"]["Lg"], val_L["panel_b_sh16"][branch_key][sd], val_L["panel_b_sh16"]["r_ext"], val_L["panel_b_sh16"]["r_loc"], T_g, T_l, a0, br, bu, use_cal)
            a_list.append(float((pa.argmax(1) == val_L["panel_a"]["y"]).mean()))
            sc_list.append(0.5 * (float((p0.argmax(1) == val_L["panel_b_sh0"]["y"]).mean()) + float((p16.argmax(1) == val_L["panel_b_sh16"]["y"]).mean())))
        return float(np.mean(sc_list)), float(np.mean(a_list))

    locked_2br = {}
    for bname, bkey, Tl in [("2br_Res18", "Lc", T_c), ("2br_ViT", "Lv", T_v)]:
        best_raw = max(((a, *score_2br(bkey, Tl, a, 0.0, 0.0, False)) for a in (0.3, 0.5, 0.7, 0.9, 1.1, 1.3)), key=lambda t: t[1] if t[2] >= guard_floor else -1.0)
        best_cal = max(((a, *score_2br(bkey, Tl, a, 0.0, 0.0, True)) for a in (0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5)), key=lambda t: t[1] if t[2] >= guard_floor else -1.0)
        best_rr = max(((a, br, *score_2br(bkey, Tl, a, br, 0.0, True)) for a in (0.5, 0.7, 0.9, 1.1, 1.3) for br in (0.5, 1.0, 1.5, 2.5)), key=lambda t: t[2] if t[3] >= guard_floor else -1.0)
        best_rg = max(((a, br, bu, *score_2br(bkey, Tl, a, br, bu, True)) for a in (0.5, 0.7, 0.9, 1.1, 1.3) for br in (0.0, 0.75, 1.5, 2.5) for bu in (0.5, 1.0, 1.5, 2.2)), key=lambda t: t[3] if t[4] >= guard_floor else -1.0)
        locked_2br[bname] = {
            "RawStatic": {"alpha0": best_raw[0], "val_stress": round(best_raw[1], 5), "val_a": round(best_raw[2], 5)},
            "CalStatic": {"alpha0": best_cal[0], "val_stress": round(best_cal[1], 5), "val_a": round(best_cal[2], 5)},
            "RelRiskOnly": {"alpha0": best_rr[0], "beta_r": best_rr[1], "val_stress": round(best_rr[2], 5), "val_a": round(best_rr[3], 5)},
            "RelGate": {"alpha0": best_rg[0], "beta_r": best_rg[1], "beta_u": best_rg[2], "val_stress": round(best_rg[3], 5), "val_a": round(best_rg[4], 5)},
        }
        print(
            f"  [Lock {bname:10s}] RawSt(a={best_raw[0]})={best_raw[1]*100:.2f}% | CalSt(a={best_cal[0]})={best_cal[1]*100:.2f}% | "
            f"RelRisk(a={best_rr[0]},br={best_rr[1]})={best_rr[2]*100:.2f}% | RelGate(a={best_rg[0]},br={best_rg[1]},bu={best_rg[2]})={best_rg[3]*100:.2f}%",
            flush=True,
        )

    # 3-Branch Tri-View Fusion Lock (Global + Res18 + ViT)
    def score_3br(ac: float, av: float, br: float, bu: float, use_cal: bool) -> tuple[float, float]:
        sc_list, a_list = [], []
        for sd in SEEDS:
            pa = fuse_3branch_relgate(val_L["panel_a"]["Lg"], val_L["panel_a"]["Lc"][sd], val_L["panel_a"]["Lv"][sd], val_L["panel_a"]["r_ext"], val_L["panel_a"]["r_loc"], T_g, T_c, T_v, ac, av, br, bu, use_cal)
            p0 = fuse_3branch_relgate(val_L["panel_b_sh0"]["Lg"], val_L["panel_b_sh0"]["Lc"][sd], val_L["panel_b_sh0"]["Lv"][sd], val_L["panel_b_sh0"]["r_ext"], val_L["panel_b_sh0"]["r_loc"], T_g, T_c, T_v, ac, av, br, bu, use_cal)
            p16 = fuse_3branch_relgate(val_L["panel_b_sh16"]["Lg"], val_L["panel_b_sh16"]["Lc"][sd], val_L["panel_b_sh16"]["Lv"][sd], val_L["panel_b_sh16"]["r_ext"], val_L["panel_b_sh16"]["r_loc"], T_g, T_c, T_v, ac, av, br, bu, use_cal)
            a_list.append(float((pa.argmax(1) == val_L["panel_a"]["y"]).mean()))
            sc_list.append(0.5 * (float((p0.argmax(1) == val_L["panel_b_sh0"]["y"]).mean()) + float((p16.argmax(1) == val_L["panel_b_sh16"]["y"]).mean())))
        return float(np.mean(sc_list)), float(np.mean(a_list))

    best3_raw = max(((ac, av, *score_3br(ac, av, 0.0, 0.0, False)) for ac in (0.3, 0.5, 0.7) for av in (0.5, 0.8, 1.1)), key=lambda t: t[2] if t[3] >= guard_floor else -1.0)
    best3_cal = max(((ac, av, *score_3br(ac, av, 0.0, 0.0, True)) for ac in (0.3, 0.5, 0.7, 0.9) for av in (0.5, 0.8, 1.1, 1.4)), key=lambda t: t[2] if t[3] >= guard_floor else -1.0)
    best3_rr = max(((ac, av, br, *score_3br(ac, av, br, 0.0, True)) for ac in (0.4, 0.6, 0.8) for av in (0.6, 0.9, 1.2) for br in (0.5, 1.0, 1.75, 2.5)), key=lambda t: t[3] if t[4] >= guard_floor else -1.0)
    best3_rg = max(((ac, av, br, bu, *score_3br(ac, av, br, bu, True)) for ac in (0.4, 0.6, 0.8) for av in (0.6, 0.9, 1.2) for br in (0.0, 0.75, 1.5, 2.25) for bu in (0.5, 1.0, 1.5, 2.2)), key=lambda t: t[4] if t[5] >= guard_floor else -1.0)
    locked_3br = {
        "RawStatic": {"a_c": best3_raw[0], "a_v": best3_raw[1], "val_stress": round(best3_raw[2], 5), "val_a": round(best3_raw[3], 5)},
        "CalStatic": {"a_c": best3_cal[0], "a_v": best3_cal[1], "val_stress": round(best3_cal[2], 5), "val_a": round(best3_cal[3], 5)},
        "RelRiskOnly": {"a_c": best3_rr[0], "a_v": best3_rr[1], "beta_r": best3_rr[2], "val_stress": round(best3_rr[3], 5), "val_a": round(best3_rr[4], 5)},
        "RelGate": {"a_c": best3_rg[0], "a_v": best3_rg[1], "beta_r": best3_rg[2], "beta_u": best3_rg[3], "val_stress": round(best3_rg[4], 5), "val_a": round(best3_rg[5], 5)},
    }
    print(
        f"  [Lock 3br_TriView] RawSt({best3_raw[0]},{best3_raw[1]})={best3_raw[2]*100:.2f}% | CalSt({best3_cal[0]},{best3_cal[1]})={best3_cal[2]*100:.2f}% | "
        f"RelRisk({best3_rr[0]},{best3_rr[1]},br={best3_rr[2]})={best3_rr[3]*100:.2f}% | RelGate({best3_rg[0]},{best3_rg[1]},br={best3_rg[2]},bu={best3_rg[3]})={best3_rg[4]*100:.2f}%",
        flush=True,
    )

    assert d.base.AUDIT.target_reads == 0
    return {"temps": {"T_g": T_g, "T_c": T_c, "T_v": T_v}, "guard_floor": round(guard_floor, 5), "two_branch": locked_2br, "three_branch": locked_3br}


# =============================================================================
# PUBLICATION 4-PANEL FIGURE FOR STAGE 6
# =============================================================================
def make_stage6_figure(report: dict, out_path: Path):
    plt.rcParams.update({
        "font.size": 8.6,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(17.8, 11.4), dpi=180)
    fig.subplots_adjust(wspace=0.25, hspace=0.36, top=0.905, bottom=0.07, left=0.145, right=0.985)
    fig.suptitle(
        "Stage 6: Complete Physics-Guided 3-Stage SAR ATR (Lean R4 Head → M1_v3 & Dual Local Middle → RelGate-Tail)",
        fontsize=11.8,
        fontweight="bold",
        y=0.962,
    )

    # Panel A: Step 1 Oracle Closure (M1_v2 vs M1_v3 vs Oracle_16x16 on Pure-Source Stress)
    ax = axes[0, 0]
    s1 = report["phase1_step1_oracle_closure"]
    pkeys = ["panel_a_sh0", "panel_b_sh0", "panel_b_sh16", "panel_c_sh0", "panel_c_sh16"]
    plbls = ["Panel A\n0 px", "Panel B\n0 px", "Panel B\n±16 px", "Panel C\n(Unseen) 0 px", "Panel C\n(Unseen) ±16 px"]
    x = np.arange(len(pkeys))
    w = 0.20
    for j, (ak, lbl, col) in enumerate([
        ("Lean_R4", "Lean R4", "#6c757d"),
        ("M1_v2", "R4 + M1_v2 (8×8 MLP)", "#457b9d"),
        ("M1_v3", "R4 + M1_v3 (16×16 2D)", "#1d3557"),
        ("Oracle_16x16", "R4 + Oracle 16×16", "#2a9d8f"),
    ]):
        vs = [s1[p]["top1"][ak] * 100 for p in pkeys]
        ax.bar(x + (j - 1.5) * w, vs, width=w, color=col, label=lbl)
    for xi, pk in enumerate(pkeys):
        if pk == "panel_a_sh0":
            continue
        dv = (s1[pk]["top1"]["M1_v3"] - s1[pk]["top1"]["M1_v2"]) * 100
        ax.text(xi + 0.5 * w, s1[pk]["top1"]["M1_v3"] * 100 + 1.2, f"{dv:+.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1d3557")
    ax.set_xticks(x)
    ax.set_xticklabels(plbls, fontsize=7.7)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Pure-Source master_test Top-1 (%)")
    ax.set_title("A. Step 1 Oracle Closure: Full-Chip Shift-Equivariant M1_v3 vs M1_v2")
    ax.legend(loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Full 77,791 Real Target Ladder (3-Seed Mean)
    ax = axes[0, 1]
    t77 = report["target_full_77791"]
    l_specs = [
        ("Lean_R4", "Lean R4", False),
        ("Global_R4_M1v3", "Global\nR4+M1v3", False),
        ("Tail2_Res18_NoM1_CalSt", "G + Res18\n(No M1)", True),
        ("Tail2_Res18_M1v3_RelGate", "G + Res18\n(M1v3+RG)", True),
        ("Tail2_ViT_M1v3_RelGate", "G + ViT\n(M1v3+RG)", True),
        ("Tail3_Tri_CalStatic", "Full 3-Br\nCalStatic", True),
        ("Tail3_Tri_RelGate", "Full 3-Stage\nRelGate-Tail", True),
    ]
    xb = np.arange(len(l_specs))
    wb = 0.22
    fv, uv, wv, mv = [], [], [], []
    for k, _, is_3s in l_specs:
        if is_3s:
            row = t77["mean_3seed_arms"][k]
            fv.append(row["by_scene"]["factory"]["mean"] * 100)
            uv.append(row["by_scene"]["urban"]["mean"] * 100)
            wv.append(row["by_scene"]["woodland"]["mean"] * 100)
            mv.append(row["mean_3scene_top1"] * 100)
        else:
            row = t77["global_anchors"][k]
            fv.append(row["factory"]["top1"] * 100)
            uv.append(row["urban"]["top1"] * 100)
            wv.append(row["woodland"]["top1"] * 100)
            mv.append(row["mean_3scene_top1"] * 100)
    ax.bar(xb - wb, fv, width=wb, color="#457b9d", label="Factory (31,843)")
    ax.bar(xb, uv, width=wb, color="#e76f51", label="Urban (41,901)")
    ax.bar(xb + wb, wv, width=wb, color="#2a9d8f", label="Woodland (4,047)")
    ax.plot(xb, mv, color="#111111", marker="D", ms=5.0, lw=1.9, label="3-Scene Mean", zorder=5)
    for xi, mval in enumerate(mv):
        ax.text(xi, max(fv[xi], uv[xi], wv[xi], mval) + 0.9, f"{mval:.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in l_specs], fontsize=7.2)
    ax.set_ylim(0, max(max(fv), max(uv), max(wv)) * 1.18)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("B. Full 77,791 Target Ladder (3 Paired Seeds, Zero-Box Source-Only)")
    ax.legend(loc="lower right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Paired 3-Seed Causal Contrasts on Full 77,791
    ax = axes[1, 0]
    tc = t77["contrasts_3seed"]
    cl = [
        ("FullTri_RelGate_minus_LeanR4", "Full 3-Stage − Lean R4"),
        ("FullTri_RelGate_minus_GlobalM1v3", "Full 3-Stage − Global(R4+M1v3)"),
        ("Global_M1v3_minus_M1v2", "Global Risk: M1_v3 − M1_v2"),
        ("Solo_Res18_M1v3_minus_NoM1", "Solo Local CNN: w/ M1 − w/o M1"),
        ("Tail2_Res18_M1v3_minus_NoM1", "Fused Local CNN: w/ M1 − w/o M1"),
        ("Solo_ViT_R4Loc_minus_FixCtr", "Solo Local ViT: R4Loc − FixCtr"),
        ("Tail3_RelGate_minus_RawStatic", "Tail: RelGate − RawStatic"),
        ("Tail3_RelGate_minus_CalStatic", "Tail: RelGate − CalStatic"),
    ]
    cl = [(k, lbl) for k, lbl in cl if k in tc]
    yc = np.arange(len(cl))
    diffs = [tc[k]["mean_3scene_diff"] * 100 for k, _ in cl]
    el = [(tc[k]["mean_3scene_diff"] - tc[k]["mean_3scene_ci95_lo"]) * 100 for k, _ in cl]
    eh = [(tc[k]["mean_3scene_ci95_hi"] - tc[k]["mean_3scene_diff"]) * 100 for k, _ in cl]
    cols = ["#2a9d8f" if tc[k]["mean_3scene_ci95_lo"] > 0 else ("#e63946" if tc[k]["mean_3scene_ci95_hi"] < 0 else "#457b9d") for k, _ in cl]
    ax.axvline(0.0, color="#222222", ls="--", lw=1.0)
    ax.errorbar(diffs, yc, xerr=[el, eh], fmt="o", color="#111111", ecolor="#444444", elinewidth=1.4, capsize=3.0, zorder=5)
    ax.scatter(diffs, yc, c=cols, s=42, zorder=6)
    for yi, (k, _) in enumerate(cl):
        dv = diffs[yi]
        lo = tc[k]["mean_3scene_ci95_lo"] * 100
        hi = tc[k]["mean_3scene_ci95_hi"] * 100
        if dv < 0:
            ax.text(lo - 0.2, yi, f"{dv:+.2f}pp", va="center", ha="right", fontsize=7.4, fontweight="bold")
        else:
            ax.text(hi + 0.2, yi, f"{dv:+.2f}pp", va="center", ha="left", fontsize=7.4, fontweight="bold")
    pad_lo = min(-2.0, min(tc[k]["mean_3scene_ci95_lo"] * 100 for k, _ in cl) - 1.6)
    pad_hi = max(3.0, max(tc[k]["mean_3scene_ci95_hi"] * 100 for k, _ in cl) + 2.2)
    ax.set_xlim(pad_lo, pad_hi)
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in cl], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("3-Seed Mean 3-Scene ΔTop-1 (pp, Acq-Grouped 95% CI)")
    ax.set_title("C. Full 77,791 Paired Causal Ablation Contrasts")
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Rescue vs Harm by Local M1_v3 Visibility Terciles (CalStatic vs RelGate-Tail)
    ax = axes[1, 1]
    rh_st_all = report["rescue_vs_harm_77791"]["Tail3_Tri_CalStatic"]
    rh_rg_all = report["rescue_vs_harm_77791"]["Tail3_Tri_RelGate"]
    rh_st = rh_st_all["by_visibility_tercile"]
    rh_rg = rh_rg_all["by_visibility_tercile"]
    tks = ["clear_low_risk", "moderate_risk", "corrupted_high_risk"]
    tlbls = ["Clear Local\n(Low Risk)", "Moderate\nRisk", "Corrupted Local\n(High Risk)"]
    xd = np.arange(3)
    w = 0.19
    ax.bar(xd - 1.5 * w, [rh_st[t]["mean3_rescue_pp"] for t in tks], width=w, color="#8ecae6", label="CalStatic: Rescue (+)")
    ax.bar(xd - 0.5 * w, [-rh_st[t]["mean3_harm_pp"] for t in tks], width=w, color="#ffb703", label="CalStatic: Harm (−)")
    ax.bar(xd + 0.5 * w, [rh_rg[t]["mean3_rescue_pp"] for t in tks], width=w, color="#2a9d8f", label="RelGate-Tail: Rescue (+)")
    ax.bar(xd + 1.5 * w, [-rh_rg[t]["mean3_harm_pp"] for t in tks], width=w, color="#e63946", label="RelGate-Tail: Harm (−)")
    ax.axhline(0.0, color="#222222", lw=1.0)
    max_r = max(max(rh_st[t]["mean3_rescue_pp"], rh_rg[t]["mean3_rescue_pp"]) for t in tks)
    max_h = max(max(rh_st[t]["mean3_harm_pp"], rh_rg[t]["mean3_harm_pp"]) for t in tks)
    for xi, tk in enumerate(tks):
        nst = rh_st[tk]["mean3_net_pp"]
        nrg = rh_rg[tk]["mean3_net_pp"]
        top_y = max(rh_st[tk]["mean3_rescue_pp"], rh_rg[tk]["mean3_rescue_pp"]) + 0.35
        ax.text(xi, top_y, f"Net: St={nst:+.2f} / RG={nrg:+.2f}pp", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(tlbls, fontsize=8.0)
    ax.set_ylim(-(max_h + 2.4), max_r + 2.5)
    ax.set_ylabel("3-Scene Mean Chip Fraction: +Rescue / −Harm (pp)")
    ax.set_title("D. Rescue vs Harm by Local M1_v3 Visibility (CalStatic vs RelGate-Tail)")
    ax.legend(loc="lower left", ncol=2, frameon=True)
    ov_st = rh_st_all["overall"]
    ov_rg = rh_rg_all["overall"]
    ax.text(
        0.98, 0.05,
        f"Overall R/H: CalStatic={ov_st['mean3_rescue_to_harm_ratio']:.2f} (+{ov_st['mean3_net_pp']:.2f}pp) | RelGate={ov_rg['mean3_rescue_to_harm_ratio']:.2f} (+{ov_rg['mean3_net_pp']:.2f}pp)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#ced4da"),
    )
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 6 figure -> {out_path}", flush=True)


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"
    script_sha = d.sha(Path(__file__).resolve())
    pretrain_sha = d.sha(PRETRAIN_600)

    print("=" * 78)
    print("STAGE 6: PAPER-COMPLETE PHYSICS-GUIDED 3-STAGE SAR ATR")
    print(f"Device: {torch.cuda.get_device_name(0)} | AMP={AMP_DTYPE} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # PHASE 0
    unit_res = run_stage6_unit_tests(device)

    # Load pure-source master split, frozen Lean R4, and Stage 2E M1_v2 (for side-by-side comparison)
    ms = d.base.build_master_split(np.random.default_rng(20261127))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    sorted_to_tid = s4a.build_sorted_to_tid(ms, cls_names)
    tif_splits = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    r4_enc, r4_sha = s4a.load_frozen_lean_r4(device)
    m1_v2_bank = s2f.load_frozen_m1_bank(STAGE2E_DIR / "M1_MLP_v2", device)
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)
    bp_mask_56 = s5.make_bp_mask_56(device)

    # PHASE 1: Build pure-source counterfactual clutter bank, train M1_v3, lock on Lean R4, run Step 1 closure
    print("\nBuilding pure-source master_train counterfactual clutter bank (3 views x 12,240; Panel C sealed out)...", flush=True)
    t_cb = time.time()
    tr_clean, tr_pert_bank = build_source_clutter_bank(tif_splits["train"], n_views=3, seed=BASE_SEED + 1000)
    tr_lbls = np.repeat(tif_splits["train"]["lbls"], 4)
    print(f"  Built clutter bank {tr_pert_bank.shape} in {time.time()-t_cb:.1f}s", flush=True)

    m1_v3, m1_v3_meta = train_or_load_m1v3(tr_clean, tr_pert_bank, tif_splits["val"], device)
    p1_lock, step1_closure = lock_m1v3_on_lean_r4_and_step1_closure(
        tif_splits["val"], tif_splits["test"], r4_enc, m1_v2_bank, m1_v3, bp_mask_224, sorted_to_tid, device
    )
    M1V3_ATTN_START = int(p1_lock["m1v3_locked"]["attn_start"])
    M1V3_A_ATTN = float(p1_lock["m1v3_locked"]["a_rev_attn"])
    M1V3_A_POOL = float(p1_lock["m1v3_locked"]["a_rev_pool"])

    # Precompute clean R4 blk24 peaks + M1_v3 risk maps on master_train + val/test panels (fast GPU!)
    print("\nPrecomputing R4 blk24 peaks & M1_v3 risk maps on master_train + val/test panels...", flush=True)
    A24_tr, _, _ = s4a.run_lean_r4_pass1(r4_enc, tr_clean, bp_mask_224, sorted_to_tid, device, cache_block=24)
    px_tr, py_tr, _, _ = s4a.attn_to_peak_shift(A24_tr)
    tr_peaks = np.stack([px_tr, py_tr], axis=-1).astype(np.float32)
    del A24_tr
    tr_m1_clean = predict_m1v3_maps(m1_v3, tr_clean, device)
    tr_m1_pert = np.stack([predict_m1v3_maps(m1_v3, tr_pert_bank[v], device) for v in range(tr_pert_bank.shape[0])], axis=0)

    def build_panel_pack(pack: dict, ptype: str, sh: int, soff: int) -> dict:
        pk = s4a.build_source_panel_with_shift(pack, ptype, sh, soff)
        A24, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, pk["imgs"], bp_mask_224, sorted_to_tid, device, cache_block=M1V3_ATTN_START)
        px, py, _, _ = s4a.attn_to_peak_shift(A24)
        m16 = predict_m1v3_maps(m1_v3, pk["imgs"], device)
        dp14 = project_m1v3_to_r4_14x14(m16[:, 0])
        L_r4_m1v3, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10, M1V3_ATTN_START, dp14, M1V3_ATTN_START, M1V3_A_ATTN, M1V3_A_POOL, sorted_to_tid, device)
        del pre10
        bx56 = peaks_to_boxes(px, py, CROP56)
        bx64 = peaks_to_boxes(px, py, CROP64)
        r_loc, r_ext = compute_interior_exterior_risks(m16, bx64)
        return {
            "imgs": pk["imgs"], "lbls": pk["lbls"], "acqs": pk["acqs"],
            "L_r4": L_r4, "L_r4_m1v3": L_r4_m1v3,
            "boxes56": bx56, "boxes64": bx64, "m1v3": m16, "r_loc": r_loc, "r_ext": r_ext,
        }

    val_panels = {
        "clean": build_panel_pack(tif_splits["val"], "clean", 0, 621000),
        "panel_a": build_panel_pack(tif_splits["val"], "panel_a_std", 0, 622000),
        "panel_b_sh0": build_panel_pack(tif_splits["val"], "panel_b_hard_dir", 0, 623000),
        "panel_b_sh16": build_panel_pack(tif_splits["val"], "panel_b_hard_dir", 16, 624000),
    }
    test_panels = {
        "clean": build_panel_pack(tif_splits["test"], "clean", 0, 631000),
        "panel_a": build_panel_pack(tif_splits["test"], "panel_a_std", 0, 632000),
        "panel_b_sh0": build_panel_pack(tif_splits["test"], "panel_b_hard_dir", 0, 633000),
        "panel_b_sh16": build_panel_pack(tif_splits["test"], "panel_b_hard_dir", 16, 634000),
        "panel_c_sh0": build_panel_pack(tif_splits["test"], "panel_c_unseen", 0, 635000),
        "panel_c_sh16": build_panel_pack(tif_splits["test"], "panel_c_unseen", 16, 636000),
    }
    assert d.base.AUDIT.target_reads == 0

    # PHASE 2: Train 3 Paired Seeds x 3 Controlled Local Arms (9 frozen models)
    print("\n" + "=" * 78)
    print("PHASE 2: TRAINING 3 PAIRED SEEDS x 3 LOCAL ARMS (Res18_NoM1, Res18_M1v3, ViT_M1v3)")
    print("=" * 78, flush=True)
    res18_models = {}
    vit_models = {}
    train_meta = {}
    for sd in SEEDS:
        r_m, r_meta = train_local_res18_pair_for_seed(
            sd, tr_clean, tr_pert_bank, tr_lbls, tr_peaks, tr_m1_clean, tr_m1_pert, val_panels, bp_mask_56, device
        )
        v_m, v_meta = train_local_vit_for_seed(
            sd, tr_clean, tr_pert_bank, tr_lbls, tr_peaks, tr_m1_clean, tr_m1_pert, val_panels, device
        )
        res18_models[sd] = r_m
        vit_models[sd] = v_m
        train_meta[str(sd)] = {"res18": r_meta, "vit": v_meta}

    # Free training banks from RAM before Phase 4
    del tr_clean, tr_pert_bank, tr_m1_clean, tr_m1_pert

    # PHASE 3: Pure-Source Calibration & RelGate-Tail Lock + Master Test Verification + Freeze Manifest
    tail_lock = lock_tail_fusion_pure_source(val_panels, res18_models, vit_models, bp_mask_56, device)
    T_g, T_c, T_v = tail_lock["temps"]["T_g"], tail_lock["temps"]["T_c"], tail_lock["temps"]["T_v"]

    print("\n--- Pure-Source master_test Verification (including 100% Unseen Panel C, target_reads==0) ---", flush=True)
    src_test_res = {}
    for p in ("clean", "panel_a", "panel_b_sh0", "panel_b_sh16", "panel_c_sh0", "panel_c_sh16"):
        tp = test_panels[p]
        y = tp["lbls"]
        row = {
            "Lean_R4": round(float((tp["L_r4"].argmax(1) == y).mean()), 6),
            "Global_R4_M1v3": round(float((tp["L_r4_m1v3"].argmax(1) == y).mean()), 6),
        }
        s_r0, s_r1, s_v, t2_r, t2_v, t3_cs, t3_rg = [], [], [], [], [], [], []
        for sd in SEEDS:
            m_no = res18_models[sd]["A1_Res18_NoM1"].to(device)
            m_c = res18_models[sd]["A2_Res18_M1v3"].to(device)
            m_v = vit_models[sd].to(device)
            L_no = eval_local_res18(m_no, tp["imgs"], tp["boxes56"], tp["m1v3"], bp_mask_56, device)
            L_c = eval_local_res18(m_c, tp["imgs"], tp["boxes56"], tp["m1v3"], bp_mask_56, device)
            L_v = eval_local_vit(m_v, tp["imgs"], tp["boxes64"], tp["m1v3"], device, True)
            m_no.cpu(); m_c.cpu(); m_v.cpu()
            s_r0.append(float((L_no.argmax(1) == y).mean()))
            s_r1.append(float((L_c.argmax(1) == y).mean()))
            s_v.append(float((L_v.argmax(1) == y).mean()))
            cfg_r = tail_lock["two_branch"]["2br_Res18"]["RelGate"]
            cfg_v = tail_lock["two_branch"]["2br_ViT"]["RelGate"]
            cfg_3cs = tail_lock["three_branch"]["CalStatic"]
            cfg_3rg = tail_lock["three_branch"]["RelGate"]
            t2_r.append(float((fuse_2branch_relgate(tp["L_r4_m1v3"], L_c, tp["r_ext"], tp["r_loc"], T_g, T_c, cfg_r["alpha0"], cfg_r["beta_r"], cfg_r["beta_u"], True).argmax(1) == y).mean()))
            t2_v.append(float((fuse_2branch_relgate(tp["L_r4_m1v3"], L_v, tp["r_ext"], tp["r_loc"], T_g, T_v, cfg_v["alpha0"], cfg_v["beta_r"], cfg_v["beta_u"], True).argmax(1) == y).mean()))
            t3_cs.append(float((fuse_3branch_relgate(tp["L_r4_m1v3"], L_c, L_v, tp["r_ext"], tp["r_loc"], T_g, T_c, T_v, cfg_3cs["a_c"], cfg_3cs["a_v"], 0.0, 0.0, True).argmax(1) == y).mean()))
            t3_rg.append(float((fuse_3branch_relgate(tp["L_r4_m1v3"], L_c, L_v, tp["r_ext"], tp["r_loc"], T_g, T_c, T_v, cfg_3rg["a_c"], cfg_3rg["a_v"], cfg_3rg["beta_r"], cfg_3rg["beta_u"], True).argmax(1) == y).mean()))
        row.update({
            "Solo_Res18_NoM1": round(float(np.mean(s_r0)), 6),
            "Solo_Res18_M1v3": round(float(np.mean(s_r1)), 6),
            "Solo_ViT_M1v3": round(float(np.mean(s_v)), 6),
            "Tail2_Res18_RelGate": round(float(np.mean(t2_r)), 6),
            "Tail2_ViT_RelGate": round(float(np.mean(t2_v)), 6),
            "Tail3_Tri_CalStatic": round(float(np.mean(t3_cs)), 6),
            "Tail3_Tri_RelGate": round(float(np.mean(t3_rg)), 6),
        })
        src_test_res[p] = row
        print(
            f"  [SrcTest {p:12s}] R4={row['Lean_R4']*100:5.2f} -> G+M1v3={row['Global_R4_M1v3']*100:5.2f} | "
            f"Solo(NoM1/R18/ViT)={row['Solo_Res18_NoM1']*100:5.2f}/{row['Solo_Res18_M1v3']*100:5.2f}/{row['Solo_ViT_M1v3']*100:5.2f} | "
            f"Tail2(R18/ViT)={row['Tail2_Res18_RelGate']*100:5.2f}/{row['Tail2_ViT_RelGate']*100:5.2f} | "
            f"Tri(CalSt/RG)={row['Tail3_Tri_CalStatic']*100:5.2f}/{row['Tail3_Tri_RelGate']*100:5.2f}%",
            flush=True,
        )

    assert d.base.AUDIT.target_reads == 0
    source_access_pre_target = d.base.AUDIT.summary()
    pre_man_p = OUT_DIR / "stage6_pre_target_freeze_manifest.json"
    pre_man = {
        "script_sha256": script_sha,
        "r4_checkpoint_sha256": r4_sha,
        "saratrx_pretrain_sha256": pretrain_sha,
        "m1_v3_meta": m1_v3_meta,
        "m1_v3_r4_lock": p1_lock,
        "local_training_meta": train_meta,
        "locked_tail_params": tail_lock,
        "source_access_pre_target": source_access_pre_target,
    }
    d.save_json(pre_man_p, pre_man)
    pre_man_sha = d.sha(pre_man_p)
    print(f"\n[FREEZE LOCKED] total_target_reads={source_access_pre_target['total_target_reads']} | manifest_sha={pre_man_sha[:16]}...", flush=True)

    # Free source val/test image arrays
    del val_panels, test_panels
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 4: FULL 77,791 REAL TARGET FROZEN RE-EVALUATION + ALL DIAGNOSTICS
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 4: FULL 77,791 REAL TARGET FROZEN RE-EVALUATION + 12,047 + HH + AUDITS")
    print("=" * 78, flush=True)

    full_scenes = {
        "factory": s2b.load_full_scene(EOC_ROOT / "test_factory", cls_to_idx, "factory"),
        "urban": s2b.load_full_scene(EOC_ROOT / "test_urban", cls_to_idx, "urban"),
        "woodland": s2b.load_full_scene(EOC_ROOT / "test_woodland", cls_to_idx, "woodland"),
    }

    # Exact 12,047 R4 parity subset indices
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

    # Cache FP16 raw logits per scene for ALL branches -> enables exact nested Tail evaluation & zero recomputation!
    logits_cache = {}
    CHUNK = 4096
    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        cp = OUT_DIR / f"cache_stage6_logits_{sc}.npz"
        pack = full_scenes[sc]
        N = len(pack["lbls"])
        if cp.exists():
            z = np.load(cp)
            logits_cache[sc] = {k: z[k].astype(np.float32) for k in z.files}
            print(f"  [CACHE HIT] Loaded {cp.name} ({N} chips)", flush=True)
            continue

        t_sc = time.time()
        sc_d = {
            "L_r4": np.empty((N, 40), dtype=np.float16),
            "L_r4_m1v2": np.empty((N, 40), dtype=np.float16),
            "L_r4_m1v3": np.empty((N, 40), dtype=np.float16),
            "L_r4_m1v3_rot": np.empty((N, 40), dtype=np.float16),
            "r_loc": np.empty(N, dtype=np.float32),
            "r_ext": np.empty(N, dtype=np.float32),
        }
        for sd in SEEDS:
            for k in ("L_res18_nom1", "L_res18_m1v3", "L_vit_m1v3", "L_vit_nom1", "L_vit_rot90", "L_vit_fixctr"):
                sc_d[f"s{sd}_{k}"] = np.empty((N, 40), dtype=np.float16)

        for s in range(0, N, CHUNK):
            e = min(N, s + CHUNK)
            nc = e - s
            imgs_c = pack["imgs"][s:e]
            z0 = np.zeros(nc, dtype=np.int64)

            A24, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, imgs_c, bp_mask_224, sorted_to_tid, device, cache_block=M1V3_ATTN_START)
            px, py, _, _ = s4a.attn_to_peak_shift(A24)
            bx56 = peaks_to_boxes(px, py, CROP56)
            bx64 = peaks_to_boxes(px, py, CROP64)
            bx64_fix = np.tile(np.array(fixed_box(63.5, 63.5, CROP64), dtype=np.int32), (nc, 1))

            # M1_v2 (Stage 4A comparison) & M1_v3 (fast GPU!)
            cm2 = s5.compute_m1_fixed_maps_full(imgs_c, m1_v2_bank, device, BASE_SEED + 71000 + sc_i * 100 + (s // CHUNK))
            dp_v2 = s4a.project_and_center_rev_maps(cm2["Ea_rev"], z0, z0)
            L_v2, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10, M1V3_ATTN_START, dp_v2, 10, 3.0, 11.2, sorted_to_tid, device)

            m16 = predict_m1v3_maps(m1_v3, imgs_c, device)
            m16_rot = np.stack([make_rot90_16x16_control(m16[:, 0], BASE_SEED + 72000 + sc_i * 100 + (s // CHUNK)), m16[:, 1]], axis=1)
            dp_v3 = project_m1v3_to_r4_14x14(m16[:, 0])
            dp_v3_rot = project_m1v3_to_r4_14x14(m16_rot[:, 0])
            L_v3, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10, M1V3_ATTN_START, dp_v3, M1V3_ATTN_START, M1V3_A_ATTN, M1V3_A_POOL, sorted_to_tid, device)
            L_v3r, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10, M1V3_ATTN_START, dp_v3_rot, M1V3_ATTN_START, M1V3_A_ATTN, M1V3_A_POOL, sorted_to_tid, device)
            del pre10

            rl, re = compute_interior_exterior_risks(m16, bx64)
            sc_d["L_r4"][s:e] = L_r4.astype(np.float16)
            sc_d["L_r4_m1v2"][s:e] = L_v2.astype(np.float16)
            sc_d["L_r4_m1v3"][s:e] = L_v3.astype(np.float16)
            sc_d["L_r4_m1v3_rot"][s:e] = L_v3r.astype(np.float16)
            sc_d["r_loc"][s:e] = rl
            sc_d["r_ext"][s:e] = re

            # Precompute shared frozen blocks[0..13] h14 ONCE across all 3 seeds -> 9x faster bit-exact Phase 4!
            mv_ref = vit_models[SEEDS[0]].to(device)
            h14_r4 = precompute_vit_h14(mv_ref, imgs_c, bx64, device)
            h14_fix = precompute_vit_h14(mv_ref, imgs_c, bx64_fix, device)
            mv_ref.cpu()

            for sd in SEEDS:
                m_no = res18_models[sd]["A1_Res18_NoM1"].to(device)
                sc_d[f"s{sd}_L_res18_nom1"][s:e] = eval_local_res18(m_no, imgs_c, bx56, m16, bp_mask_56, device).astype(np.float16)
                m_no.cpu()

                m_c = res18_models[sd]["A2_Res18_M1v3"].to(device)
                sc_d[f"s{sd}_L_res18_m1v3"][s:e] = eval_local_res18(m_c, imgs_c, bx56, m16, bp_mask_56, device).astype(np.float16)
                m_c.cpu()

                m_v = vit_models[sd].to(device)
                lv_m1, lv_no, lv_rt = eval_local_vit_from_h14_multi(m_v, h14_r4, bx64, m16, m16_rot, device)
                sc_d[f"s{sd}_L_vit_m1v3"][s:e] = lv_m1.astype(np.float16)
                sc_d[f"s{sd}_L_vit_nom1"][s:e] = lv_no.astype(np.float16)
                sc_d[f"s{sd}_L_vit_rot90"][s:e] = lv_rt.astype(np.float16)
                sc_d[f"s{sd}_L_vit_fixctr"][s:e] = eval_local_vit_from_h14(m_v, h14_fix, bx64_fix, m16, device, True).astype(np.float16)
                m_v.cpu()
            del h14_r4, h14_fix
            torch.cuda.empty_cache()

        np.savez_compressed(cp, **sc_d)
        logits_cache[sc] = {k: v.astype(np.float32) for k, v in sc_d.items()}
        print(
            f"  Evaluated & cached FULL {sc:8s} ({N:5d} chips, {time.time()-t_sc:.1f}s) | "
            f"R4={(sc_d['L_r4'].argmax(1)==pack['lbls']).mean()*100:.2f}% "
            f"M1v2={(sc_d['L_r4_m1v2'].argmax(1)==pack['lbls']).mean()*100:.2f}% "
            f"M1v3={(sc_d['L_r4_m1v3'].argmax(1)==pack['lbls']).mean()*100:.2f}% | "
            f"Solo(NoM1/R18/ViT)={np.mean([(sc_d[f's{sd}_L_res18_nom1'].argmax(1)==pack['lbls']).mean() for sd in SEEDS])*100:.2f}/"
            f"{np.mean([(sc_d[f's{sd}_L_res18_m1v3'].argmax(1)==pack['lbls']).mean() for sd in SEEDS])*100:.2f}/"
            f"{np.mean([(sc_d[f's{sd}_L_vit_m1v3'].argmax(1)==pack['lbls']).mean() for sd in SEEDS])*100:.2f}%",
            flush=True,
        )

    # Assemble all predictions from cached frozen logits using PURE-SOURCE-LOCKED Tail params
    global_anchors = ["Lean_R4", "Global_R4_M1v2", "Global_R4_M1v3", "Global_R4_M1v3_Rot90"]
    arm_3s_keys = [
        "Solo_Res18_NoM1", "Solo_Res18_M1v3",
        "Solo_ViT_FixCtr64", "Solo_ViT_NoM1", "Solo_ViT_Rot90", "Solo_ViT_M1v3",
        "Tail2_Res18_NoM1_CalSt", "Tail2_Res18_M1v3_RawSt", "Tail2_Res18_M1v3_CalSt", "Tail2_Res18_M1v3_RelGate",
        "Tail2_ViT_FixCtr64_RelGate", "Tail2_ViT_M1v3_RawSt", "Tail2_ViT_M1v3_CalSt", "Tail2_ViT_M1v3_RelRisk", "Tail2_ViT_M1v3_RelGate",
        "Tail3_Tri_OnLeanR4_RelGate", "Tail3_Tri_RawStatic", "Tail3_Tri_CalStatic", "Tail3_Tri_RelRiskOnly", "Tail3_Tri_RelGate",
    ]
    preds_glob = {ak: {} for ak in global_anchors}
    preds_3s = {sd: {ak: {} for ak in arm_3s_keys} for sd in SEEDS}
    rloc_by_sc = {}

    c2r = tail_lock["two_branch"]["2br_Res18"]
    c2v = tail_lock["two_branch"]["2br_ViT"]
    c3 = tail_lock["three_branch"]

    for sc in ("factory", "urban", "woodland"):
        lc = logits_cache[sc]
        Lg0, Lg2, Lg3, Lg3r = lc["L_r4"], lc["L_r4_m1v2"], lc["L_r4_m1v3"], lc["L_r4_m1v3_rot"]
        re, rl = lc["r_ext"], lc["r_loc"]
        rloc_by_sc[sc] = rl
        preds_glob["Lean_R4"][sc] = Lg0.argmax(1)
        preds_glob["Global_R4_M1v2"][sc] = Lg2.argmax(1)
        preds_glob["Global_R4_M1v3"][sc] = Lg3.argmax(1)
        preds_glob["Global_R4_M1v3_Rot90"][sc] = Lg3r.argmax(1)

        for sd in SEEDS:
            Lc0 = lc[f"s{sd}_L_res18_nom1"]
            Lc = lc[f"s{sd}_L_res18_m1v3"]
            Lv = lc[f"s{sd}_L_vit_m1v3"]
            Lv_no = lc[f"s{sd}_L_vit_nom1"]
            Lv_rot = lc[f"s{sd}_L_vit_rot90"]
            Lv_fix = lc[f"s{sd}_L_vit_fixctr"]

            preds_3s[sd]["Solo_Res18_NoM1"][sc] = Lc0.argmax(1)
            preds_3s[sd]["Solo_Res18_M1v3"][sc] = Lc.argmax(1)
            preds_3s[sd]["Solo_ViT_FixCtr64"][sc] = Lv_fix.argmax(1)
            preds_3s[sd]["Solo_ViT_NoM1"][sc] = Lv_no.argmax(1)
            preds_3s[sd]["Solo_ViT_Rot90"][sc] = Lv_rot.argmax(1)
            preds_3s[sd]["Solo_ViT_M1v3"][sc] = Lv.argmax(1)

            preds_3s[sd]["Tail2_Res18_NoM1_CalSt"][sc] = fuse_2branch_relgate(Lg3, Lc0, re, rl, T_g, T_c, c2r["CalStatic"]["alpha0"], 0.0, 0.0, True).argmax(1)
            preds_3s[sd]["Tail2_Res18_M1v3_RawSt"][sc] = fuse_2branch_relgate(Lg3, Lc, re, rl, T_g, T_c, c2r["RawStatic"]["alpha0"], 0.0, 0.0, False).argmax(1)
            preds_3s[sd]["Tail2_Res18_M1v3_CalSt"][sc] = fuse_2branch_relgate(Lg3, Lc, re, rl, T_g, T_c, c2r["CalStatic"]["alpha0"], 0.0, 0.0, True).argmax(1)
            preds_3s[sd]["Tail2_Res18_M1v3_RelGate"][sc] = fuse_2branch_relgate(Lg3, Lc, re, rl, T_g, T_c, c2r["RelGate"]["alpha0"], c2r["RelGate"]["beta_r"], c2r["RelGate"]["beta_u"], True).argmax(1)

            preds_3s[sd]["Tail2_ViT_FixCtr64_RelGate"][sc] = fuse_2branch_relgate(Lg3, Lv_fix, re, rl, T_g, T_v, c2v["RelGate"]["alpha0"], c2v["RelGate"]["beta_r"], c2v["RelGate"]["beta_u"], True).argmax(1)
            preds_3s[sd]["Tail2_ViT_M1v3_RawSt"][sc] = fuse_2branch_relgate(Lg3, Lv, re, rl, T_g, T_v, c2v["RawStatic"]["alpha0"], 0.0, 0.0, False).argmax(1)
            preds_3s[sd]["Tail2_ViT_M1v3_CalSt"][sc] = fuse_2branch_relgate(Lg3, Lv, re, rl, T_g, T_v, c2v["CalStatic"]["alpha0"], 0.0, 0.0, True).argmax(1)
            preds_3s[sd]["Tail2_ViT_M1v3_RelRisk"][sc] = fuse_2branch_relgate(Lg3, Lv, re, rl, T_g, T_v, c2v["RelRiskOnly"]["alpha0"], c2v["RelRiskOnly"]["beta_r"], 0.0, True).argmax(1)
            preds_3s[sd]["Tail2_ViT_M1v3_RelGate"][sc] = fuse_2branch_relgate(Lg3, Lv, re, rl, T_g, T_v, c2v["RelGate"]["alpha0"], c2v["RelGate"]["beta_r"], c2v["RelGate"]["beta_u"], True).argmax(1)

            preds_3s[sd]["Tail3_Tri_OnLeanR4_RelGate"][sc] = fuse_3branch_relgate(Lg0, Lc, Lv, re, rl, T_g, T_c, T_v, c3["RelGate"]["a_c"], c3["RelGate"]["a_v"], c3["RelGate"]["beta_r"], c3["RelGate"]["beta_u"], True).argmax(1)
            preds_3s[sd]["Tail3_Tri_RawStatic"][sc] = fuse_3branch_relgate(Lg3, Lc, Lv, re, rl, T_g, T_c, T_v, c3["RawStatic"]["a_c"], c3["RawStatic"]["a_v"], 0.0, 0.0, False).argmax(1)
            preds_3s[sd]["Tail3_Tri_CalStatic"][sc] = fuse_3branch_relgate(Lg3, Lc, Lv, re, rl, T_g, T_c, T_v, c3["CalStatic"]["a_c"], c3["CalStatic"]["a_v"], 0.0, 0.0, True).argmax(1)
            preds_3s[sd]["Tail3_Tri_RelRiskOnly"][sc] = fuse_3branch_relgate(Lg3, Lc, Lv, re, rl, T_g, T_c, T_v, c3["RelRiskOnly"]["a_c"], c3["RelRiskOnly"]["a_v"], c3["RelRiskOnly"]["beta_r"], 0.0, True).argmax(1)
            preds_3s[sd]["Tail3_Tri_RelGate"][sc] = fuse_3branch_relgate(Lg3, Lc, Lv, re, rl, T_g, T_c, T_v, c3["RelGate"]["a_c"], c3["RelGate"]["a_v"], c3["RelGate"]["beta_r"], c3["RelGate"]["beta_u"], True).argmax(1)

    def score_suite(scene_packs: dict, pg: dict, p3: dict, title: str):
        print(f"\n--- {title} ---", flush=True)
        res = {"global_anchors": {}, "mean_3seed_arms": {}, "per_seed": {}, "contrasts_3seed": {}, "smallcar_sink_3seed": {}}
        for ak in global_anchors:
            row = {sc: s2b.score_predictions(pg[ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
            row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
            row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
            row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(pg[ak], scene_packs, cls_to_idx)
            res["global_anchors"][ak] = row
            print(
                f"  {ak:28s} | F={row['factory']['top1']*100:5.2f} U={row['urban']['top1']*100:5.2f} W={row['woodland']['top1']*100:5.2f} | "
                f"Mean3={row['mean_3scene_top1']*100:5.2f}% | F_Sm={row['smallcar_sink']['factory']['smallcar_recall']*100:4.1f} U_Sm={row['smallcar_sink']['urban']['smallcar_recall']*100:4.1f} U_X3={row['smallcar_sink']['urban']['pred_x3000_frac']*100:4.1f}%",
                flush=True,
            )

        for sd in SEEDS:
            res["per_seed"][str(sd)] = {}
            for ak in arm_3s_keys:
                row = {sc: s2b.score_predictions(p3[sd][ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
                row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
                row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
                row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(p3[sd][ak], scene_packs, cls_to_idx)
                res["per_seed"][str(sd)][ak] = row

        for ak in arm_3s_keys:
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
            sc_sm = {}
            for sc in ("factory", "urban", "woodland"):
                sc_sm[sc] = {km: round(float(np.mean([res["per_seed"][str(sd)][ak]["smallcar_sink"][sc][km] for sd in SEEDS])), 5) for km in ("smallcar_recall", "smallcar_as_largetruck_frac", "pred_x3000_frac", "pred_hawtai_frac")}
            sc_sm["mean_3scene_smallcar_recall"] = round(float(np.mean([sc_sm[s]["smallcar_recall"] for s in ("factory", "urban", "woodland")])), 5)
            res["smallcar_sink_3seed"][ak] = sc_sm
            print(
                f"  {ak:28s} | F={by_sc['factory']['mean']*100:5.2f}±{by_sc['factory']['sd']*100:.2f} "
                f"U={by_sc['urban']['mean']*100:5.2f}±{by_sc['urban']['sd']*100:.2f} "
                f"W={by_sc['woodland']['mean']*100:5.2f}±{by_sc['woodland']['sd']*100:.2f} | "
                f"Mean3={res['mean_3seed_arms'][ak]['mean_3scene_top1']*100:5.2f}±{res['mean_3seed_arms'][ak]['sd_3scene_top1']*100:.2f}% | "
                f"F_Sm={sc_sm['factory']['smallcar_recall']*100:4.1f} U_Sm={sc_sm['urban']['smallcar_recall']*100:4.1f} U_X3={sc_sm['urban']['pred_x3000_frac']*100:4.1f}%",
                flush=True,
            )

        c_specs = [
            ("FullTri_RelGate_minus_LeanR4", [p3[sd]["Tail3_Tri_RelGate"] for sd in SEEDS], [pg["Lean_R4"] for _ in SEEDS]),
            ("FullTri_RelGate_minus_GlobalM1v3", [p3[sd]["Tail3_Tri_RelGate"] for sd in SEEDS], [pg["Global_R4_M1v3"] for _ in SEEDS]),
            ("FullTri_RelGate_minus_OnLeanR4", [p3[sd]["Tail3_Tri_RelGate"] for sd in SEEDS], [p3[sd]["Tail3_Tri_OnLeanR4_RelGate"] for sd in SEEDS]),
            ("Global_M1v3_minus_LeanR4", [pg["Global_R4_M1v3"] for _ in SEEDS], [pg["Lean_R4"] for _ in SEEDS]),
            ("Global_M1v3_minus_M1v2", [pg["Global_R4_M1v3"] for _ in SEEDS], [pg["Global_R4_M1v2"] for _ in SEEDS]),
            ("Global_M1v3_minus_Rot90", [pg["Global_R4_M1v3"] for _ in SEEDS], [pg["Global_R4_M1v3_Rot90"] for _ in SEEDS]),
            ("Solo_Res18_M1v3_minus_NoM1", [p3[sd]["Solo_Res18_M1v3"] for sd in SEEDS], [p3[sd]["Solo_Res18_NoM1"] for sd in SEEDS]),
            ("Tail2_Res18_M1v3_minus_NoM1", [p3[sd]["Tail2_Res18_M1v3_CalSt"] for sd in SEEDS], [p3[sd]["Tail2_Res18_NoM1_CalSt"] for sd in SEEDS]),
            ("Solo_ViT_R4Loc_minus_FixCtr", [p3[sd]["Solo_ViT_M1v3"] for sd in SEEDS], [p3[sd]["Solo_ViT_FixCtr64"] for sd in SEEDS]),
            ("Solo_ViT_M1v3_minus_NoM1", [p3[sd]["Solo_ViT_M1v3"] for sd in SEEDS], [p3[sd]["Solo_ViT_NoM1"] for sd in SEEDS]),
            ("Solo_ViT_M1v3_minus_Rot90", [p3[sd]["Solo_ViT_M1v3"] for sd in SEEDS], [p3[sd]["Solo_ViT_Rot90"] for sd in SEEDS]),
            ("Tail2_ViT_R4Loc_minus_FixCtr", [p3[sd]["Tail2_ViT_M1v3_RelGate"] for sd in SEEDS], [p3[sd]["Tail2_ViT_FixCtr64_RelGate"] for sd in SEEDS]),
            ("Tail2_ViT_RelGate_minus_RawSt", [p3[sd]["Tail2_ViT_M1v3_RelGate"] for sd in SEEDS], [p3[sd]["Tail2_ViT_M1v3_RawSt"] for sd in SEEDS]),
            ("Tail2_ViT_RelGate_minus_CalSt", [p3[sd]["Tail2_ViT_M1v3_RelGate"] for sd in SEEDS], [p3[sd]["Tail2_ViT_M1v3_CalSt"] for sd in SEEDS]),
            ("Tail3_RelGate_minus_RawStatic", [p3[sd]["Tail3_Tri_RelGate"] for sd in SEEDS], [p3[sd]["Tail3_Tri_RawStatic"] for sd in SEEDS]),
            ("Tail3_RelGate_minus_CalStatic", [p3[sd]["Tail3_Tri_RelGate"] for sd in SEEDS], [p3[sd]["Tail3_Tri_CalStatic"] for sd in SEEDS]),
            ("Tail3_RelGate_minus_RelRiskOnly", [p3[sd]["Tail3_Tri_RelGate"] for sd in SEEDS], [p3[sd]["Tail3_Tri_RelRiskOnly"] for sd in SEEDS]),
        ]
        print(f"\n  3-Seed Paired Contrasts ({title}, Acq-Grouped 95% CI):", flush=True)
        for ci, (cn, la, lb) in enumerate(c_specs):
            cr = s3a.paired_3seed_scene_contrast(la, lb, scene_packs, BASE_SEED + 900 + ci)
            res["contrasts_3seed"][cn] = cr
            print(
                f"    {cn:34s}: {cr['mean_3scene_diff']*100:+6.2f}pp [{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] | "
                f"F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
                flush=True,
            )
        return res

    res_77k = score_suite(full_scenes, preds_glob, preds_3s, "FULL 77,791 REAL TARGET CHIPS (Stage 6)")

    sub12_scenes = {sc: {k: full_scenes[sc][k][subset_12k_idx[sc]] for k in ("lbls", "acqs", "pols", "deps", "cnames")} for sc in ("factory", "urban", "woodland")}
    pg_12 = {ak: {sc: preds_glob[ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in global_anchors}
    p3_12 = {sd: {ak: {sc: preds_3s[sd][ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in arm_3s_keys} for sd in SEEDS}
    res_12k = score_suite(sub12_scenes, pg_12, p3_12, "EXACT 12,047 R4 PARITY SUBSET (Stage 6)")

    # HH Polarization Subset & Per-Depression Breakdown (for IEEE paper tables!)
    print("\n--- HH Polarization Subset & Per-Depression Slices (77,791 Chips) ---", flush=True)
    hh_res = {}
    dep_res = {}
    for ak, is_3s in [("Lean_R4", False), ("Global_R4_M1v3", False), ("Tail2_Res18_M1v3_RelGate", True), ("Tail2_ViT_M1v3_RelGate", True), ("Tail3_Tri_CalStatic", True), ("Tail3_Tri_RelGate", True)]:
        hh_sc = {}
        dep_sc = {}
        for sc in ("factory", "urban", "woodland"):
            pols = np.array(full_scenes[sc]["pols"])
            deps = np.array(full_scenes[sc]["deps"])
            y = full_scenes[sc]["lbls"]
            m_hh = (pols == "HH")
            if is_3s:
                hh_sc[sc] = round(float(np.mean([(preds_3s[sd][ak][sc][m_hh] == y[m_hh]).mean() for sd in SEEDS])), 6)
                dep_sc[sc] = {str(dv): round(float(np.mean([(preds_3s[sd][ak][sc][deps == dv] == y[deps == dv]).mean() for sd in SEEDS])), 6) for dv in sorted(set(deps))}
            else:
                hh_sc[sc] = round(float((preds_glob[ak][sc][m_hh] == y[m_hh]).mean()), 6)
                dep_sc[sc] = {str(dv): round(float((preds_glob[ak][sc][deps == dv] == y[deps == dv]).mean()), 6) for dv in sorted(set(deps))}
        hh_sc["mean3"] = round(float(np.mean([hh_sc[s] for s in ("factory", "urban", "woodland")])), 6)
        hh_res[ak] = hh_sc
        dep_res[ak] = dep_sc
        print(f"  [HH] {ak:26s}: F={hh_sc['factory']*100:5.2f} U={hh_sc['urban']*100:5.2f} W={hh_sc['woodland']*100:5.2f} | Mean3={hh_sc['mean3']*100:5.2f}%", flush=True)

    # Rescue vs Harm by Local M1_v3 Visibility Terciles
    print("\n--- Rescue vs Harm by Local M1_v3 Visibility Terciles (Full 77,791 Chips) ---", flush=True)
    rh_res = {}
    for tk in ("Tail2_Res18_M1v3_CalSt", "Tail2_Res18_M1v3_RelGate", "Tail2_ViT_M1v3_CalSt", "Tail2_ViT_M1v3_RelGate", "Tail3_Tri_RawStatic", "Tail3_Tri_CalStatic", "Tail3_Tri_RelRiskOnly", "Tail3_Tri_RelGate"):
        rh_res[tk] = s5.rescue_vs_harm_by_visibility(preds_glob["Global_R4_M1v3"], [preds_3s[sd][tk] for sd in SEEDS], rloc_by_sc, full_scenes)
        ov = rh_res[tk]["overall"]
        t_cl = rh_res[tk]["by_visibility_tercile"]["clear_low_risk"]
        t_md = rh_res[tk]["by_visibility_tercile"]["moderate_risk"]
        t_hi = rh_res[tk]["by_visibility_tercile"]["corrupted_high_risk"]
        print(
            f"  {tk:26s} | Overall: +{ov['mean3_rescue_pp']:.2f} / -{ov['mean3_harm_pp']:.2f} (Net {ov['mean3_net_pp']:+.2f}pp, R/H={ov['mean3_rescue_to_harm_ratio']:.2f}) | "
            f"Clear={t_cl['mean3_net_pp']:+.2f} (H={t_cl['mean3_harm_pp']:.2f}) | Mod={t_md['mean3_net_pp']:+.2f} (H={t_md['mean3_harm_pp']:.2f}) | Corrupt={t_hi['mean3_net_pp']:+.2f} (H={t_hi['mean3_harm_pp']:.2f})",
            flush=True,
        )

    # Anti-Shortcut Background-Graying + Real-Target +/-20px Off-Center Stress (3,600 Chips)
    print("\n--- Anti-Shortcut Background-Graying & +/-20px Off-Center Stress (3,600 Chips) ---", flush=True)
    sub36 = {sc: s2b.stratified_subset_indices(full_scenes[sc], 1200, BASE_SEED + 1500 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}
    bg_gray = {ak: {"full": [], "box": [], "bg": []} for ak in ("Global_R4_M1v3", "Solo_ViT_M1v3", "Tail3_Tri_RelGate")}
    sh20 = {ak: [] for ak in ("Lean_R4", "Global_R4_M1v3", "Tail2_ViT_FixCtr64_RelGate", "Tail3_Tri_RelGate")}

    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        idx = sub36[sc]
        imgs_s = full_scenes[sc]["imgs"][idx]
        boxes_s = full_scenes[sc]["boxes"][idx]
        lbls_s = full_scenes[sc]["lbls"][idx]
        N = len(idx)
        bo = np.empty_like(imgs_s)
        bg = np.empty_like(imgs_s)
        sh_imgs = np.empty_like(imgs_s)
        rng_sh = np.random.default_rng(BASE_SEED + 2500 + sc_i)
        for i in range(N):
            med = int(round(float(np.median(imgs_s[i]))))
            x1, y1, x2, y2 = boxes_s[i]
            b1 = np.full((128, 128), med, dtype=np.uint8)
            b1[y1:y2, x1:x2] = imgs_s[i, y1:y2, x1:x2]
            bo[i] = b1
            b2 = imgs_s[i].copy()
            b2[y1:y2, x1:x2] = med
            bg[i] = b2
            sdy = int(rng_sh.choice([-20, 20]))
            sdx = int(rng_sh.choice([-20, 20]))
            sh_imgs[i] = np.roll(np.roll(imgs_s[i], sdy, axis=0), sdx, axis=1)

        bg_gray["Global_R4_M1v3"]["full"].append(float((preds_glob["Global_R4_M1v3"][sc][idx] == lbls_s).mean()))
        bg_gray["Solo_ViT_M1v3"]["full"].append(float(np.mean([(preds_3s[sd]["Solo_ViT_M1v3"][sc][idx] == lbls_s).mean() for sd in SEEDS])))
        bg_gray["Tail3_Tri_RelGate"]["full"].append(float(np.mean([(preds_3s[sd]["Tail3_Tri_RelGate"][sc][idx] == lbls_s).mean() for sd in SEEDS])))

        for mk, arr_m in [("box", bo), ("bg", bg), ("sh20", sh_imgs)]:
            A24_m, L_r4_m, pre10_m = s4a.run_lean_r4_pass1(r4_enc, arr_m, bp_mask_224, sorted_to_tid, device, cache_block=M1V3_ATTN_START)
            px_m, py_m, _, _ = s4a.attn_to_peak_shift(A24_m)
            bx56_m = peaks_to_boxes(px_m, py_m, CROP56)
            bx64_m = peaks_to_boxes(px_m, py_m, CROP64)
            bx64_fx = np.tile(np.array(fixed_box(63.5, 63.5, CROP64), dtype=np.int32), (N, 1))
            m16_m = predict_m1v3_maps(m1_v3, arr_m, device)
            dp_m = project_m1v3_to_r4_14x14(m16_m[:, 0])
            L_gm, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10_m, M1V3_ATTN_START, dp_m, M1V3_ATTN_START, M1V3_A_ATTN, M1V3_A_POOL, sorted_to_tid, device)
            del pre10_m
            rl_m, re_m = compute_interior_exterior_risks(m16_m, bx64_m)

            s_v, s_t3, s_fx = [], [], []
            for sd in SEEDS:
                mc = res18_models[sd]["A2_Res18_M1v3"].to(device)
                mv = vit_models[sd].to(device)
                Lc_m = eval_local_res18(mc, arr_m, bx56_m, m16_m, bp_mask_56, device)
                Lv_m = eval_local_vit(mv, arr_m, bx64_m, m16_m, device, True)
                s_v.append(float((Lv_m.argmax(1) == lbls_s).mean()))
                s_t3.append(float((fuse_3branch_relgate(L_gm, Lc_m, Lv_m, re_m, rl_m, T_g, T_c, T_v, c3["RelGate"]["a_c"], c3["RelGate"]["a_v"], c3["RelGate"]["beta_r"], c3["RelGate"]["beta_u"], True).argmax(1) == lbls_s).mean()))
                if mk == "sh20":
                    Lv_fx = eval_local_vit(mv, arr_m, bx64_fx, m16_m, device, True)
                    s_fx.append(float((fuse_2branch_relgate(L_gm, Lv_fx, re_m, rl_m, T_g, T_v, c2v["RelGate"]["alpha0"], c2v["RelGate"]["beta_r"], c2v["RelGate"]["beta_u"], True).argmax(1) == lbls_s).mean()))
                mc.cpu(); mv.cpu()

            if mk in ("box", "bg"):
                bg_gray["Global_R4_M1v3"][mk].append(float((L_gm.argmax(1) == lbls_s).mean()))
                bg_gray["Solo_ViT_M1v3"][mk].append(float(np.mean(s_v)))
                bg_gray["Tail3_Tri_RelGate"][mk].append(float(np.mean(s_t3)))
            else:
                sh20["Lean_R4"].append(float((L_r4_m.argmax(1) == lbls_s).mean()))
                sh20["Global_R4_M1v3"].append(float((L_gm.argmax(1) == lbls_s).mean()))
                sh20["Tail2_ViT_FixCtr64_RelGate"].append(float(np.mean(s_fx)))
                sh20["Tail3_Tri_RelGate"].append(float(np.mean(s_t3)))
        torch.cuda.empty_cache()

    bg_gray_summary = {ak: {"full_mean3": round(float(np.mean(v["full"])), 6), "box_only_mean3": round(float(np.mean(v["box"])), 6), "bg_only_mean3": round(float(np.mean(v["bg"])), 6)} for ak, v in bg_gray.items()}
    sh20_summary = {ak: {"mean3": round(float(np.mean(v)), 6), "by_scene": [round(float(x), 6) for x in v]} for ak, v in sh20.items()}
    for ak, v in bg_gray_summary.items():
        print(f"  [Bg-Gray] {ak:22s}: Full={v['full_mean3']*100:.2f}% | Box-Only={v['box_only_mean3']*100:.2f}% | Bg-Only={v['bg_only_mean3']*100:.2f}%", flush=True)
    print(
        f"  [±20px Stress] R4={sh20_summary['Lean_R4']['mean3']*100:.2f}% -> G+M1v3={sh20_summary['Global_R4_M1v3']['mean3']*100:.2f}% | "
        f"FixCtr64={sh20_summary['Tail2_ViT_FixCtr64_RelGate']['mean3']*100:.2f}% | Full3Stage={sh20_summary['Tail3_Tri_RelGate']['mean3']*100:.2f}%",
        flush=True,
    )

    # Save 12 high-impact qualitative rescue examples (4/scene: Global R4 wrong -> Stage 6 right, including SmallCar->X3000!)
    qual_pack = {}
    sd0 = SEEDS[0]
    for sc in ("factory", "urban", "woodland"):
        y = full_scenes[sc]["lbls"]
        p_r4 = preds_glob["Lean_R4"][sc]
        p_s6 = preds_3s[sd0]["Tail3_Tri_RelGate"][sc]
        cnames_arr = np.array(full_scenes[sc]["cnames"])
        resc_idx = np.where((p_r4 != y) & (p_s6 == y))[0]
        # Prefer SmallCar rescues first if present
        sm_resc = [i for i in resc_idx if cnames_arr[i] in s2b.SMALL_CAR_ZERO_GROUP]
        pick = (sm_resc[:2] + [int(i) for i in resc_idx if i not in sm_resc[:2]])[:4]
        pick = np.array(pick, dtype=np.int64)
        imgs_q = full_scenes[sc]["imgs"][pick]
        A24_q, _, _ = s4a.run_lean_r4_pass1(r4_enc, imgs_q, bp_mask_224, sorted_to_tid, device, cache_block=24)
        px_q, py_q, _, _ = s4a.attn_to_peak_shift(A24_q)
        m16_q = predict_m1v3_maps(m1_v3, imgs_q, device)
        qual_pack[f"{sc}_imgs"] = imgs_q
        qual_pack[f"{sc}_boxes_gt"] = full_scenes[sc]["boxes"][pick]
        qual_pack[f"{sc}_a24"] = A24_q.astype(np.float32)
        qual_pack[f"{sc}_peaks"] = np.stack([px_q, py_q], axis=-1).astype(np.float32)
        qual_pack[f"{sc}_m1v3"] = m16_q
        qual_pack[f"{sc}_y"] = y[pick]
        qual_pack[f"{sc}_pred_r4"] = p_r4[pick]
        qual_pack[f"{sc}_pred_s6"] = p_s6[pick]
    np.savez_compressed(OUT_DIR / "qualitative_examples_stage6.npz", **qual_pack)

    # Inference latency & parameter profile (RTX 4060, B=64 warmup + timed)
    dummy_u8 = full_scenes["woodland"]["imgs"][:64]
    mc0 = res18_models[sd0]["A2_Res18_M1v3"].to(device).eval()
    mv0 = vit_models[sd0].to(device).eval()
    torch.cuda.synchronize()
    # Warmup
    A24_w, _, pre_w = s4a.run_lean_r4_pass1(r4_enc, dummy_u8, bp_mask_224, sorted_to_tid, device, cache_block=10)
    px_w, py_w, _, _ = s4a.attn_to_peak_shift(A24_w)
    m16_w = predict_m1v3_maps(m1_v3, dummy_u8, device)
    _ = eval_local_res18(mc0, dummy_u8, peaks_to_boxes(px_w, py_w, CROP56), m16_w, bp_mask_56, device)
    _ = eval_local_vit(mv0, dummy_u8, peaks_to_boxes(px_w, py_w, CROP64), m16_w, device, True)
    torch.cuda.synchronize()

    t_m = {}
    t1 = time.perf_counter()
    for _ in range(5):
        A24_w, _, pre_w = s4a.run_lean_r4_pass1(r4_enc, dummy_u8, bp_mask_224, sorted_to_tid, device, cache_block=10)
    torch.cuda.synchronize()
    t_m["r4_pass1_ms_per_chip"] = round((time.perf_counter() - t1) * 1000.0 / (5 * 64), 3)

    t1 = time.perf_counter()
    for _ in range(10):
        m16_w = predict_m1v3_maps(m1_v3, dummy_u8, device)
    torch.cuda.synchronize()
    t_m["m1_v3_ms_per_chip"] = round((time.perf_counter() - t1) * 1000.0 / (10 * 64), 3)

    dp_w = project_m1v3_to_r4_14x14(m16_w[:, 0])
    t1 = time.perf_counter()
    for _ in range(5):
        _ = s4a.forward_lean_r4_from_cache(r4_enc, pre_w, 10, dp_w, 10, M1V3_A_ATTN, M1V3_A_POOL, sorted_to_tid, device)
    torch.cuda.synchronize()
    t_m["r4_pass2_m1_ms_per_chip"] = round((time.perf_counter() - t1) * 1000.0 / (5 * 64), 3)

    bx56_w, bx64_w = peaks_to_boxes(px_w, py_w, CROP56), peaks_to_boxes(px_w, py_w, CROP64)
    t1 = time.perf_counter()
    for _ in range(10):
        _ = eval_local_res18(mc0, dummy_u8, bx56_w, m16_w, bp_mask_56, device)
    torch.cuda.synchronize()
    t_m["local_res18_ms_per_chip"] = round((time.perf_counter() - t1) * 1000.0 / (10 * 64), 3)

    t1 = time.perf_counter()
    for _ in range(5):
        _ = eval_local_vit(mv0, dummy_u8, bx64_w, m16_w, device, True)
    torch.cuda.synchronize()
    t_m["local_vit_ms_per_chip"] = round((time.perf_counter() - t1) * 1000.0 / (5 * 64), 3)

    t_m["total_full_3stage_ms_per_chip"] = round(sum(t_m.values()), 3)
    t_m["params_M"] = {
        "Lean_R4": round(sum(p.numel() for p in r4_enc.parameters()) / 1e6, 2),
        "M1_v3": round(sum(p.numel() for p in m1_v3.parameters()) / 1e6, 2),
        "LocalRes18_SIPC": round(sum(p.numel() for p in mc0.parameters()) / 1e6, 2),
        "LocalViT_SIPC_total": round(sum(p.numel() for p in mv0.parameters()) / 1e6, 2),
        "LocalViT_SIPC_trainable": round(sum(p.numel() for p in mv0.parameters() if p.requires_grad) / 1e6, 2),
    }
    mc0.cpu(); mv0.cpu()

    report = {
        "meta": {
            "stage": "Stage 6 — Paper-Complete Physics-Guided Three-Stage Zero-Box SAR ATR",
            "evaluation_status_label": "Frozen Re-Evaluation on Previously Evaluated EOC_scene Target Benchmark (M1_v3, all 9 local models, and RelGate-Tail frozen at target_reads==0; zero target training or tuning)",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "r4_checkpoint_sha256": r4_sha,
            "saratrx_pretrain_sha256": pretrain_sha,
            "pre_target_freeze_manifest_sha256": pre_man_sha,
            "seeds": SEEDS,
            "m1_v3_meta": m1_v3_meta,
            "m1_v3_r4_lock": p1_lock,
            "locked_tail_params": tail_lock,
            "source_access_pre_target": source_access_pre_target,
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
        "phase0_unit_tests": unit_res,
        "phase1_step1_oracle_closure": step1_closure,
        "phase3_pure_source_master_test": src_test_res,
        "target_full_77791": res_77k,
        "target_subset_12047": res_12k,
        "target_hh_subset_77791": hh_res,
        "target_per_depression_77791": dep_res,
        "rescue_vs_harm_77791": rh_res,
        "anti_shortcut_bg_graying_3600": bg_gray_summary,
        "offcenter_20px_stress_3600": sh20_summary,
        "complexity_and_latency_rtx4060": t_m,
    }
    rep_p = OUT_DIR / "stage6_paper_complete_report.json"
    d.save_json(rep_p, report)
    fig_p = OUT_DIR / "fig_stage6_paper_complete.png"
    make_stage6_figure(report, fig_p)

    print("\n" + "=" * 78)
    print(f"STAGE 6 COMPLETE in {(time.time()-t_start)/60:.1f} min! Report -> {rep_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
