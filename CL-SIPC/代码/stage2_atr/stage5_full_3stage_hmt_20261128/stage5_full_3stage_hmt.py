#!/usr/bin/env python3
"""
Stage 5: Complete 3-Stage Architecture (R4 Head -> Risk-Aware & Counterfactual-Adversarial
         Local Middle -> Reliability-Gated Global+Local Tail) + 3-Step Causal Adjudication.

Implements ALL 3 sequential adjudication steps (2026-11-28 review) strictly under
Single 8-bit Chip, Zero-Box, Source-Only (total_target_reads == 0 through Steps 1, 3-train,
and Tail fusion lock; unified read-only frozen re-evaluation on EOC_scene 77,791 + 12,047):

  Phase 0 (Mandatory Pre-Flight Unit Tests):
    - Exact 56x56 local crop <-> M1 original-grid 7x7 risk co-alignment impulse test
    - Exact Gradient Reversal Layer (GRL) backward sign & magnitude test (+5 * -0.4 == -2.0)
    - Bit-identical initial_model_digest across L1 / L2 / L3 per seed (fixing R11 RNG audit finding)

  Step 1 (Pure-Source Ceiling Diagnosis — target_reads == 0):
    - On frozen Lean R4 (attn_start=10, a_rev_attn=3.00, a_rev_pool=11.20) and exact same
      master_test panels (Panel A, Panel B 0/±16px, Unseen Panel C 0/±16px), replaces M1's
      predicted reversal map with EXACT ground-truth cellwise Oracle f_rev from (y0, y1).
    - Directly measures remaining ceiling inside M1 vs how the classifier uses M1!

  Step 3-Train (3 Paired Seeds x 3 Controlled Arms = 9 Frozen Local Specialists, target_reads == 0):
    - Architecture: LocalSIPCNet (HighRes-ResNet18 with 4 anti-AGC local channels on 56x56 -> 112x112
      + M1 original-grid 7x7 risk-weighted spatial attention pooling).
    - Shared-Coordinate Counterfactual Pairing (CRITICAL reviewer rule):
      * Each pure-source training chip uses ONE shared 56x56 crop coordinate extracted by frozen
        R4 blk24 on the clean chip (+ shared ±8 px crop jitter identical across paired views!).
      * View 1 & View 2 are the EXACT SAME vehicle at the EXACT SAME 56x56 coordinates with
        independent randomly assigned interference domain_id in {0:clean, 1:diffuse, 2:dir_std,
        3:hard_wall, 4:real_bg} (Panel C oblique walls remain 100% SEALED UNSEEN!).
      * Because domain_id is strictly independent of vehicle class y, P(y|domain) == P(y)
        identically — completely preventing R11-style class-prior domain shortcutting!
    - 3 Bit-Identical Paired Arms per Seed (SEEDS = [20261128, 20261129, 20261130], 18 epochs):
      * L1_CE           : Vehicle classification CE with M1 risk-weighted spatial pooling.
      * L2_PairInv      : L1 + Visibility-Weighted Same-Part Feature & Logit Consistency
                          weighted by m_clear(k) = (1 - p_rev1(k)) * (1 - p_rev2(k)) so ONLY
                          still-clear vehicle parts are pulled together!
      * L3_PairInv_CDAN : L2 + Conditional Domain Adversarial (CDAN + GRL on local vehicle
                          representation ONLY; frozen M1 never receives adversarial gradient!).

  Phase 3 (Pure-Source Reliability-Gated Tail Lock — target_reads == 0):
    - Global branch = Stage 4A proven Frozen Lean R4 + Fixed-Window M1 (preserving +0.90 pp gain!).
    - Tail fusion: z_tail(x) = z_norm(L_glob) + alpha_0 * exp(-gamma * r_loc(x)) * z_norm(L_loc),
      where r_loc(x) = mean(p_rev_local) + 0.5 * mean(p_tie_local) inside the 56x56 crop.
    - Locks (alpha_0*, gamma*) AND Static-Tail (alpha_static*, gamma=0) strictly on pure-source
      master_val (Clean + Panel A + Panel B + Panel B ±16px; Panel C 100% sealed out!).

  Step 2 & Step 3 Frozen Real Target Re-Evaluation (ALL 77,791 Chips + 12,047 Subset, Per-Scene Cached):
    - Step 2 Ladder: Lean_R4 -> Global(R4+FixedM1) -> Global+FixedCenter56 -> Global+R4Loc56 (Static)
      -> Global+R4Loc56 (M1-Gated Tail), plus Solo Local accuracy.
    - Step 3 Ladder (3 paired seeds on identical R4Loc56 crops): L1_CE vs L2_PairInv vs L3_PairInv_CDAN
      (exact paired L3 - L2 CDAN gain & L2 - L1 PairInv gain!).
    - Reviewer's Highlighted Diagnostic: Exact Rescue (Global Wrong -> Tail Right) vs Harm
      (Global Right -> Tail Wrong) stratified by Local M1 Visibility Terciles (Clear / Moderate / Corrupted),
      comparing Static Tail vs M1-Gated Tail!
    - Anti-Shortcut Background-Graying (3,600 chips) + Publication 4-Panel Figure + Markdown Report!

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage5_full_3stage_hmt_20261128\
"""

import copy
import hashlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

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
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

for _p in (STAGE4A_DIR, STAGE3A_DIR, STAGE2F_DIR, STAGE2E_DIR, STAGE2D_DIR, STAGE2C_DIR, STAGE2_DIR, SARATRX_ROOT):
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
import stage4a_lean_r4_dynamic_m1 as s4a  # noqa: E402

BASE_SEED = 20261128
SEEDS = [20261128, 20261129, 20261130]
LOCAL_ARMS = ["L1_CE", "L2_PairInv", "L3_PairInv_CDAN"]

CROP_SIZE = 56
LOCAL_IMG_SIZE = 112
EPOCHS = 18
BATCH_SIZE = 64
LR_LOCAL = 8e-4
WD_LOCAL = 2e-4
EMA_DECAY = 0.995
JITTER_PX = 8
N_DOMAINS = 5  # 0:clean/AGC, 1:diffuse, 2:dir_std, 3:hard_wall, 4:real_bg
LAMBDA_PART = 0.50
LAMBDA_KL = 0.35
LAMBDA_CDAN_MAX = 0.25
N_BOOT = 2000

# Stage 4A frozen pure-source-locked global R4+M1 parameters (strictly inherited, zero retuning!)
R4_ATTN_START = 10
R4_A_REV_ATTN = 3.00
R4_A_REV_POOL = 11.20

VALID_FULL = np.ones((128, 128), dtype=bool)
RAND_SHIFTS = np.array([2, 3, 4, 5, 6], dtype=np.int64)


# =============================================================================
# GRADIENT REVERSAL LAYER (EXACT DANN/CDAN) + UNIT TEST
# =============================================================================
class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


# =============================================================================
# 56x56 CROP EXTRACTION + EXACT ORIGINAL-COORDINATE M1 8x8 -> 7x7 RISK SAMPLING
# =============================================================================
def fixed_box_56(px: float, py: float) -> tuple[int, int, int, int]:
    """Exact analysis_f fixed_box_around(px, py, 56), strictly inside [0, 128)."""
    half = CROP_SIZE // 2
    x0 = max(0, min(128 - CROP_SIZE, int(round(px)) - half))
    y0 = max(0, min(128 - CROP_SIZE, int(round(py)) - half))
    return x0, y0, x0 + CROP_SIZE, y0 + CROP_SIZE


def peaks_to_boxes56(px_arr: np.ndarray, py_arr: np.ndarray) -> np.ndarray:
    N = len(px_arr)
    out = np.empty((N, 4), dtype=np.int32)
    for i in range(N):
        out[i] = fixed_box_56(float(px_arr[i]), float(py_arr[i]))
    return out


def sample_m1_to_crop_7x7(m1_8x8_2ch: torch.Tensor, boxes_56: torch.Tensor) -> torch.Tensor:
    """
    Samples M1's original-coordinate 8x8 risk tensor (B, 2, 8, 8) = [p_rev, p_tie] covering
    [16:112, 16:112] strictly at the 7x7 cell centers of each chip's 56x56 crop [x0, y0, x1, y1]!
      y_orig(r) = y0 + (r + 0.5) * (56 / 7) = y0 + 8*r + 4
      x_orig(c) = x0 + (c + 0.5) * (56 / 7) = x0 + 8*c + 4
    Returns: (B, 2, 7, 7) float32 aligned pixel-for-pixel with LocalSIPCNet's 7x7 layer4 map!
    """
    B = m1_8x8_2ch.shape[0]
    dev = m1_8x8_2ch.device
    offs = (torch.arange(7, device=dev, dtype=torch.float32) + 0.5) * (float(CROP_SIZE) / 7.0)  # (7,)
    x0 = boxes_56[:, 0].float().view(B, 1, 1)
    y0 = boxes_56[:, 1].float().view(B, 1, 1)
    xs = x0 + offs.view(1, 1, 7).expand(B, 7, 7)
    ys = y0 + offs.view(1, 7, 1).expand(B, 7, 7)
    gx = 2.0 * ((xs - 16.0) / 96.0) - 1.0
    gy = 2.0 * ((ys - 16.0) / 96.0) - 1.0
    grid = torch.stack([gx, gy], dim=-1)  # (B, 7, 7, 2)
    return F.grid_sample(m1_8x8_2ch.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


def make_bp_mask_56(device: torch.device) -> torch.Tensor:
    cr = cc = CROP_SIZE // 2
    y, x = torch.meshgrid(torch.arange(CROP_SIZE, device=device), torch.arange(CROP_SIZE, device=device), indexing="ij")
    dist = torch.sqrt((y - cr).float() ** 2 + (x - cc).float() ** 2)
    # Match physical mesoscale band (0.04..0.55 of 56px half-width -> 3.6..50 px wavelength)
    return ((dist / float(cr) > 0.04) & (dist / float(cr) < 0.55)).float().view(1, 1, CROP_SIZE, CROP_SIZE)


def extract_crops_56_u8(imgs_u8: np.ndarray, boxes_56: np.ndarray) -> np.ndarray:
    N = len(imgs_u8)
    out = np.empty((N, CROP_SIZE, CROP_SIZE), dtype=np.uint8)
    for i in range(N):
        x0, y0, x1, y1 = int(boxes_56[i, 0]), int(boxes_56[i, 1]), int(boxes_56[i, 2]), int(boxes_56[i, 3])
        out[i] = imgs_u8[i, y0:y1, x0:x1]
    return out


def build_anti_agc_4ch_local(crops_u8: torch.Tensor, bp_mask_56: torch.Tensor) -> torch.Tensor:
    """
    Constructs 4 strictly-local anti-8bit-AGC input channels on the 56x56 crop, then upsamples to 112x112:
      Ch 0: raw_01 = u8 / 255.0 (original intensity)
      Ch 1: local log-contrast = log(1 + 255*raw) - avg_11x11(log(1 + 255*raw))  [analytically AGC-gain invariant!]
      Ch 2: local mesoscale band-pass (FreqPrep on 56x56, standardized per crop)
      Ch 3: local log-gradient magnitude ||grad log(1 + 255*raw)||_2 (monotone-gain invariant edges!)
    ZERO global chip statistics (cannot be hijacked by outside 255 building wall!).
    """
    raw01 = crops_u8.float().unsqueeze(1) / 255.0  # (B, 1, 56, 56)
    log_x = torch.log1p(raw01 * 255.0)
    loc_mean = F.avg_pool2d(log_x, kernel_size=11, stride=1, padding=5)
    loc_lc = (log_x - loc_mean) / 1.5  # ~O(1)

    # Local band-pass
    f = torch.fft.fft2(raw01.float())
    bp = torch.fft.ifft2(torch.fft.ifftshift(torch.fft.fftshift(f, dim=(-2, -1)) * bp_mask_56, dim=(-2, -1))).real
    bp_sd = bp.flatten(1).std(dim=1, keepdim=True).clamp_min(1e-4).view(-1, 1, 1, 1)
    bp_n = (bp / bp_sd).clamp(-4.0, 4.0) / 2.0

    # Local log-gradient magnitude
    dy = F.pad(log_x[:, :, 1:, :] - log_x[:, :, :-1, :], (0, 0, 0, 1))
    dx = F.pad(log_x[:, :, :, 1:] - log_x[:, :, :, :-1], (0, 1, 0, 0))
    grad = torch.sqrt(dx * dx + dy * dy + 1e-6) / 1.5

    x4 = torch.cat([raw01, loc_lc, bp_n, grad], dim=1)  # (B, 4, 56, 56)
    return F.interpolate(x4, size=(LOCAL_IMG_SIZE, LOCAL_IMG_SIZE), mode="bilinear", align_corners=False)


# =============================================================================
# LOCAL SIPC + CDAN NETWORK (HighRes-ResNet18 + M1 7x7 Risk-Weighted Pooling)
# =============================================================================
class LocalSIPCNet(nn.Module):
    """
    High-Resolution Local Specialist on R4-localized 56x56 crops (upsampled to 112x112):
      - Backbone: HighRes-ResNet18 (conv1 3x3 s=2, maxpool=Identity -> layer4 spatial map 7x7x512!)
      - Risk-Aware Spatial Attention Pooling: fuses visual importance score with M1 original-grid
        (p_rev_7x7, p_tie_7x7) sampled strictly at the 7x7 crop coordinates!
      - Conditional Domain Discriminator (CDAN): fixed randomized multilinear projection of
        (GRL(h_loc), stopgrad(softmax(logits))) -> 5 counterfactual interference domains.
        Active ONLY in Arm L3; NEVER backpropagates into frozen M1!
    """

    def __init__(self, num_classes: int = 40, n_domains: int = N_DOMAINS, rand_dim: int = 256):
        super().__init__()
        bb = tvm.resnet18(weights=None)
        bb.conv1 = nn.Conv2d(4, 64, kernel_size=3, stride=2, padding=1, bias=False)
        bb.maxpool = nn.Identity()
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu)
        self.layer1 = bb.layer1  # 56x56
        self.layer2 = bb.layer2  # 28x28
        self.layer3 = bb.layer3  # 14x14
        self.layer4 = bb.layer4  # 7x7, 512 ch

        self.vis_attn = nn.Sequential(
            nn.Conv2d(512, 64, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        # Positive risk suppression scalars initialized to healthy active prior (2.0, 0.5)
        self.u_rev = nn.Parameter(torch.tensor(math.log(math.expm1(2.0)), dtype=torch.float32))
        self.u_tie = nn.Parameter(torch.tensor(math.log(math.expm1(0.5)), dtype=torch.float32))

        self.head_norm = nn.LayerNorm(512)
        self.head_drop = nn.Dropout(0.30)
        self.classifier = nn.Linear(512, num_classes)

        # CDAN randomized multilinear map (fixed orthogonal-like random buffers, seeded cleanly!)
        self.register_buffer("R_f", torch.randn(512, rand_dim) / math.sqrt(512.0))
        self.register_buffer("R_g", torch.randn(num_classes, rand_dim) / math.sqrt(num_classes))
        self.dom_disc = nn.Sequential(
            nn.Linear(rand_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, n_domains),
        )

    def forward(self, x4_112: torch.Tensor, risk_7x7: torch.Tensor, grl_lambda: float = 0.0):
        """
        x4_112   : (B, 4, 112, 112)
        risk_7x7 : (B, 2, 7, 7) = [p_rev_local, p_tie_local] in original-grid alignment
        """
        f = self.stem(x4_112)
        f = self.layer1(f)
        f = self.layer2(f)
        f = self.layer3(f)
        f_sp = self.layer4(f)  # (B, 512, 7, 7)

        # Zero-mean centered risk inside the 7x7 crop
        p_rev = risk_7x7[:, 0].reshape(-1, 49)
        p_tie = risk_7x7[:, 1].reshape(-1, 49)
        dp_rev = p_rev - p_rev.mean(dim=1, keepdim=True)
        dp_tie = p_tie - p_tie.mean(dim=1, keepdim=True)

        s_vis = self.vis_attn(f_sp).reshape(-1, 49)
        a_rev = F.softplus(self.u_rev)
        a_tie = F.softplus(self.u_tie)
        w = torch.softmax(s_vis - a_rev * dp_rev - a_tie * dp_tie, dim=1)  # (B, 49)

        f_flat = f_sp.flatten(2)  # (B, 512, 49)
        h_loc = torch.bmm(f_flat, w.unsqueeze(-1)).squeeze(-1)  # (B, 512)
        h_norm = self.head_norm(h_loc)
        logits = self.classifier(self.head_drop(h_norm))

        dom_logits = None
        if grl_lambda > 0.0:
            p_hat = torch.softmax(logits.float(), dim=1).detach()
            h_rev = grad_reverse(h_norm.float(), grl_lambda)
            z_cdan = (h_rev @ self.R_f) * (p_hat @ self.R_g)
            dom_logits = self.dom_disc(z_cdan)

        return logits, f_sp, h_norm, dom_logits


def model_state_digest(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        v = model.state_dict()[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(v.tobytes())
    return h.hexdigest()


# =============================================================================
# PHASE 0: MANDATORY PRE-FLIGHT UNIT TESTS (RISK CO-ALIGNMENT, GRL SIGN, INIT DIGEST)
# =============================================================================
def run_stage5_unit_tests(device: torch.device) -> dict:
    print("\n" + "=" * 78)
    print("PHASE 0: MANDATORY UNIT TESTS (56x56 RISK CO-ALIGNMENT, GRL SIGN, BIT-EXACT INIT)")
    print("=" * 78, flush=True)

    # 1. GRL exact backward sign test (exact R11 audit verification: +5 * -0.4 == -2.0!)
    x_t = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
    y_t = grad_reverse(x_t, 0.4)
    y_t.backward(torch.full_like(x_t, 5.0))
    grl_grad = x_t.grad.detach().cpu().numpy()
    assert np.allclose(grl_grad, -2.0, atol=1e-6), f"GRL sign failed: {grl_grad}"
    print(f"  [PASS 1] GRL backward sign test (+5.0 * -0.4 == {grl_grad[0]:.4f})", flush=True)

    # 2. Exact 56x56 crop <-> M1 8x8 -> 7x7 risk co-alignment impulse test across 16 random crops
    rng = np.random.default_rng(BASE_SEED)
    max_err_px = 0.0
    for _ in range(16):
        px = float(rng.uniform(32.0, 96.0))
        py = float(rng.uniform(32.0, 96.0))
        x0, y0, x1, y1 = fixed_box_56(px, py)
        # Pick an interior M1 cell (rc, cc in [1..6]) whose center sits strictly inside [x0+4, x1-4] x [y0+4, y1-4]
        valid_c = [c for c in range(1, 7) if (x0 + 4 <= 16 + c * 12 + 6 <= x1 - 4)]
        valid_r = [r for r in range(1, 7) if (y0 + 4 <= 16 + r * 12 + 6 <= y1 - 4)]
        rc = int(rng.choice(valid_r))
        cc = int(rng.choice(valid_c))
        m1_8 = torch.zeros(1, 2, 8, 8, device=device)
        m1_8[0, 0, rc, cc] = 1.0
        box_t = torch.tensor([[x0, y0, x1, y1]], device=device)
        r7 = sample_m1_to_crop_7x7(m1_8, box_t)[0, 0].cpu().numpy()
        rr, cc7 = divmod(int(np.argmax(r7)), 7)
        y_pred = y0 + (rr + 0.5) * (56.0 / 7.0)
        x_pred = x0 + (cc7 + 0.5) * (56.0 / 7.0)
        err = math.hypot(y_pred - (16 + rc * 12 + 6.0), x_pred - (16 + cc * 12 + 6.0))
        max_err_px = max(max_err_px, err)
        assert err <= 6.5, f"56x56 risk sampling misaligned: err={err:.2f}px (rc={rc},cc={cc},box={(x0,y0,x1,y1)})"
    print(f"  [PASS 2] 56x56 crop <-> M1 7x7 risk co-alignment (16 random boxes): max_err = {max_err_px:.2f} px (<= 1 cell)", flush=True)

    # 3. Bit-identical init digest check across separate calls with same seed
    torch.manual_seed(BASE_SEED)
    m_a = LocalSIPCNet()
    torch.manual_seed(BASE_SEED)
    m_b = LocalSIPCNet()
    da, db = model_state_digest(m_a), model_state_digest(m_b)
    assert da == db, "Init digest mismatch!"
    print(f"  [PASS 3] Bit-identical LocalSIPCNet init digest verified ({da[:16]}...)", flush=True)

    return {"grl_test_grad": float(grl_grad[0]), "max_risk_coalignment_err_px": round(max_err_px, 3), "init_digest_sample": da[:16]}


# =============================================================================
# FULL M1 INFERENCE (RETURNING BOTH 8x8 p_rev AND 8x8 p_tie!)
# =============================================================================
@torch.no_grad()
def compute_m1_fixed_maps_full(imgs_u8: np.ndarray, m1_bank: dict, device: torch.device, seed: int) -> dict:
    """
    Computes M1_MLP_v2 on the canonical unclipped [16:112, 16:112] grid in original chip coordinates:
      Returns:
        - 'Ea_rev' : (N, 64) float32
        - 'LG_rev' : (N, 64) float32
        - 'Ea_tie' : (N, 64) float32
        - 'm1_2ch' : (N, 2, 8, 8) float16 = [Ea_rev, Ea_tie] for fast 7x7 crop sampling!
    """
    N = len(imgs_u8)
    rng = np.random.default_rng(seed)
    rsh = rng.choice(RAND_SHIFTS, size=(N, 2))
    lg_a = ea_a = gt_a = None
    for i in range(N):
        lg, ea, _, gt = s3a.extract_m1_obs_fast(imgs_u8[i], VALID_FULL, int(rsh[i, 0]), int(rsh[i, 1]))
        if lg_a is None:
            lg_a = np.empty((N, *lg.shape), dtype=np.float32)
            ea_a = np.empty((N, *ea.shape), dtype=np.float32)
            gt_a = np.empty((N, *gt.shape), dtype=np.float32)
        lg_a[i], ea_a[i], gt_a[i] = lg, ea, gt

    norm = m1_bank["norm"]
    x = torch.from_numpy(((lg_a.reshape(-1, lg_a.shape[-1]) - norm["lg"][0]) / norm["lg"][1]).astype(np.float32)).to(device)
    ea_t = torch.from_numpy(((ea_a.reshape(-1, ea_a.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    a_t = torch.from_numpy(((gt_a.reshape(-1, gt_a.shape[-1]) - norm["gate"][0]) / norm["gate"][1]).astype(np.float32)).to(device)
    z_e, z_a = torch.zeros_like(ea_t), torch.zeros_like(a_t)

    def run_3(m_k: str, e_in: torch.Tensor, g_in: torch.Tensor):
        m = m1_bank["models"][m_k]
        T = m1_bank["meta"][m_k]["temperature"]
        ps = []
        for s in range(0, len(x), 16384):
            e = min(len(x), s + 16384)
            ps.append(torch.softmax(m(x[s:e], e_in[s:e], g_in[s:e]) / T, dim=1).cpu().numpy())
        return np.concatenate(ps, axis=0).reshape(N, 64, 3).astype(np.float32)

    p_ea = run_3("Ea", ea_t, a_t)
    p_lg = run_3("LG", z_e, z_a)
    ea_rev = p_ea[:, :, 1]
    ea_tie = p_ea[:, :, 2]
    lg_rev = p_lg[:, :, 1]
    m1_2ch = np.stack([ea_rev.reshape(N, 8, 8), ea_tie.reshape(N, 8, 8)], axis=1).astype(np.float16)
    return {"Ea_rev": ea_rev, "LG_rev": lg_rev, "Ea_tie": ea_tie, "m1_2ch": m1_2ch}


# =============================================================================
# STEP 1: PURE-SOURCE ORACLE vs M1 CEILING ON FROZEN LEAN R4 (target_reads == 0!)
# =============================================================================
def run_step1_oracle_vs_m1_ceiling(
    test_pack: dict,
    r4_enc: nn.Module,
    m1_bank: dict,
    bp_mask_224: torch.Tensor,
    sorted_to_tid: np.ndarray,
    device: torch.device,
) -> dict:
    """
    Step 1 Adjudication: On identical frozen Lean R4, identical fixed window, and identical
    pure-source-locked (attn_start=10, a_rev_attn=3.0, a_rev_pool=11.2), compares:
      - Lean_R4 (0 bias)
      - R4 + Fixed M1_LG
      - R4 + Fixed M1_Ea
      - R4 + Exact Ground-Truth Cellwise Oracle f_rev from (y0, y1)
      - R4 + Oracle_Rot90 (equal-strength spatial control)
    Answers: How much ceiling remains inside M1 itself under the current R4 interface?
    """
    print("\n" + "=" * 78)
    print("STEP 1: PURE-SOURCE ORACLE vs M1 CEILING ON FROZEN LEAN R4 (target_reads == 0)")
    print("=" * 78, flush=True)
    specs = [
        ("panel_a_sh0", "panel_a_std", 0, 311000),
        ("panel_b_sh0", "panel_b_hard_dir", 0, 312000),
        ("panel_b_sh16", "panel_b_hard_dir", 16, 313000),
        ("panel_c_sh0", "panel_c_unseen", 0, 314000),
        ("panel_c_sh16", "panel_c_unseen", 16, 315000),
    ]
    out = {}
    n_k = len(test_pack["keys"])
    N = n_k * 4
    z0 = np.zeros(N, dtype=np.int64)
    usable_d = [i for i in range(n_k) if test_pack["usable_donor"][i]]
    all_acqs = [k[1:] for k in test_pack["keys"]]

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
                    y1 = s2c.native_coherent_perturb(
                        y0, fam, rng,
                        test_pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
                        test_pack["boxes"][d_ki] if d_ki >= 0 else None,
                        False, use_agc,
                    )
                elif ptype == "panel_b_hard_dir":
                    y1 = s2d.native_hard_localized_directional(y0, rng, use_agc)
                else:
                    y1 = s2e.native_unseen_panel_c(y0, test_pack["tifs"][d_ki, pi], test_pack["boxes"][d_ki], rng, use_agc)

                if sh > 0:
                    sdy = sh if (rng.random() < 0.5) else -sh
                    sdx = sh if (rng.random() < 0.5) else -sh
                    y0_s = np.roll(np.roll(y0, sdy, axis=0), sdx, axis=1)
                    y1_s = np.roll(np.roll(y1, sdy, axis=0), sdx, axis=1)
                else:
                    y0_s, y1_s = y0, y1
                imgs_y0[pos], imgs_y1[pos] = y0_s, y1_s
                lbls[pos] = test_pack["lbls"][ki]
                acqs.append(acq_s)
                pos += 1

        # Exact ground-truth cellwise Oracle f_rev from (imgs_y0, imgs_y1)
        f_rev_ora = np.empty((N, 64), dtype=np.float32)
        for i in range(N):
            a_c = d.cell_array(imgs_y0[i]).astype(int)
            b_c = d.cell_array(imgs_y1[i]).astype(int)
            d0 = a_c[:, d.PAIR_I] - a_c[:, d.PAIR_J]
            d1 = b_c[:, d.PAIR_I] - b_c[:, d.PAIR_J]
            f_rev_ora[i] = ((np.sign(d0) * np.sign(d1)) == -1).mean(axis=1).astype(np.float32)
        f_rev_rot, _ = s2d.make_displaced_controls(f_rev_ora, BASE_SEED + soff + 99)

        cm = compute_m1_fixed_maps_full(imgs_y1, m1_bank, device, BASE_SEED + soff + 10)
        _, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, imgs_y1, bp_mask_224, sorted_to_tid, device, cache_block=R4_ATTN_START)

        lgs = {"Lean_R4": L_r4}
        for ak, rv in [("M1_LG", cm["LG_rev"]), ("M1_Ea", cm["Ea_rev"]), ("Oracle_f_rev", f_rev_ora), ("Oracle_Rot90", f_rev_rot)]:
            dp = s4a.project_and_center_rev_maps(rv, z0, z0)
            lgs[ak], _ = s4a.forward_lean_r4_from_cache(
                r4_enc, pre10, R4_ATTN_START, dp, R4_ATTN_START, R4_A_REV_ATTN, R4_A_REV_POOL, sorted_to_tid, device
            )
        acqs_arr = np.array(acqs)
        top1s = {ak: round(float((v.argmax(1) == lbls).mean()), 6) for ak, v in lgs.items()}
        c_ea = s2d.paired_contrast_full(lgs["M1_Ea"], lgs["Lean_R4"], lbls, acqs_arr, BASE_SEED + 1)
        c_ora = s2d.paired_contrast_full(lgs["Oracle_f_rev"], lgs["Lean_R4"], lbls, acqs_arr, BASE_SEED + 2)
        c_gap = s2d.paired_contrast_full(lgs["Oracle_f_rev"], lgs["M1_Ea"], lbls, acqs_arr, BASE_SEED + 3)
        capture = round(c_ea["acc_diff"]["diff"] / max(c_ora["acc_diff"]["diff"], 1e-6), 4) if c_ora["acc_diff"]["diff"] > 0.002 else None

        out[pname] = {
            "top1": top1s,
            "M1_Ea_minus_LeanR4": c_ea,
            "Oracle_minus_LeanR4": c_ora,
            "Oracle_minus_M1_Ea": c_gap,
            "m1_oracle_capture_ratio": capture,
        }
        print(
            f"  [Step 1 {pname:12s}] R4={top1s['Lean_R4']*100:5.2f}% | M1_LG={top1s['M1_LG']*100:5.2f}% M1_Ea={top1s['M1_Ea']*100:5.2f}% "
            f"| Oracle={top1s['Oracle_f_rev']*100:5.2f}% (Rot90={top1s['Oracle_Rot90']*100:5.2f}%) | "
            f"M1_Ea-R4={c_ea['acc_diff']['diff']*100:+5.2f}pp | Ora-R4={c_ora['acc_diff']['diff']*100:+5.2f}pp | "
            f"Remaining(Ora-M1)={c_gap['acc_diff']['diff']*100:+5.2f}pp [{c_gap['acc_diff']['ci95_lo']*100:+5.2f},{c_gap['acc_diff']['ci95_hi']*100:+5.2f}]",
            flush=True,
        )
        del pre10, lgs
        torch.cuda.empty_cache()

    assert d.base.AUDIT.target_reads == 0
    return out


# =============================================================================
# SHARED-COORDINATE PAIRED COUNTERFACTUAL STREAM FOR LOCAL SPECIALIST TRAINING
# =============================================================================
def perturb_single_domain(
    y0: np.ndarray,
    dom_id: int,
    rng: np.random.Generator,
    donor_u8: np.ndarray,
    donor_box: tuple,
) -> np.ndarray:
    """Apply exact interference family dom_id in {0:clean/AGC, 1:diffuse, 2:dir_std, 3:hard_wall, 4:real_bg}."""
    use_agc = bool(rng.random() < 0.55)
    if dom_id == 0:
        return s2c.native_coherent_perturb(y0, "diffuse", rng, None, None, True, use_agc)
    elif dom_id == 1:
        A = np.power(np.maximum(y0.astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
        S = A * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
        sc_s = max(float(np.percentile(A, 95)), 0.05)
        sig = float(np.exp(rng.uniform(math.log(0.06), math.log(0.85)))) * sc_s
        N_f = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) * (sig / math.sqrt(2.0))
        I_amp = np.abs(S + np.exp(1j * rng.uniform(0, 2 * math.pi)) * N_f)
        if use_agc:
            den = max(float(np.percentile(I_amp, rng.uniform(98.5, 99.95))), 1e-6)
            return np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), rng.uniform(0.75, 1.05))), 0, 255).astype(np.uint8)
        return np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), 0.88)), 0, 255).astype(np.uint8)
    elif dom_id == 2:
        return s2c.native_coherent_perturb(y0, "directional", rng, None, None, False, use_agc)
    elif dom_id == 3:
        return s2d.native_hard_localized_directional(y0, rng, use_agc)
    elif dom_id == 4:
        A = np.power(np.maximum(y0.astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
        S = A * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
        sc_s = max(float(np.percentile(A, 95)), 0.05)
        x1, y1b, x2, y2b = donor_box
        strips = [
            (y1b - 6, donor_u8[: max(0, y1b - 6), :]),
            (128 - y2b - 7, donor_u8[min(128, y2b + 7) :, :]),
            (x1 - 6, donor_u8[:, : max(0, x1 - 6)]),
            (128 - x2 - 7, donor_u8[:, min(128, x2 + 7) :]),
        ]
        cands = [st for w, st in strips if w >= 12]
        st = cands[int(rng.integers(len(cands)))]
        tiled = np.pad(st, ((128, 128), (128, 128)), mode="reflect")
        ry, rx = int(rng.integers(0, tiled.shape[0] - 127)), int(rng.integers(0, tiled.shape[1] - 127))
        B_amp = np.power(np.maximum(tiled[ry : ry + 128, rx : rx + 128].astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
        b_sc = max(float(np.percentile(B_amp, 95)), 0.03)
        alpha_bg = float(np.exp(rng.uniform(math.log(0.12), math.log(1.30))))
        N_f = (B_amp * (alpha_bg * sc_s / b_sc)) * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
        I_amp = np.abs(S + np.exp(1j * rng.uniform(0, 2 * math.pi)) * N_f)
        if use_agc:
            den = max(float(np.percentile(I_amp, rng.uniform(98.5, 99.95))), 1e-6)
            return np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), rng.uniform(0.75, 1.05))), 0, 255).astype(np.uint8)
        return np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), 0.88)), 0, 255).astype(np.uint8)
    raise ValueError(dom_id)


def materialize_paired_local_epoch(
    tr_pack: dict,
    clean_peaks_xy: np.ndarray,
    clean_m1_2ch: np.ndarray,
    m1_bank: dict,
    device: torch.device,
    ep_seed: int,
) -> dict:
    """
    Generates ONE bit-identical epoch of shared-coordinate counterfactual pairs for ALL 3 arms:
      - View 1: clean native source chip (dom1 = 0, precomputed M1!) with 50% pure clean / 50% mild AGC
        (wait: to keep domain_id strictly balanced and clean M1 precomputed, View 1 = exact clean chip
        (dom1 = 0) with precomputed clean_m1_2ch -> ZERO extra M1 compute for View 1, and View 2 =
        independent random domain dom2 in {0:AGC-clean, 1:diffuse, 2:dir_std, 3:hard_wall, 4:real_bg}
        at the EXACT SAME shared 56x56 crop coordinate (with shared ±8 px jitter around clean R4 blk24 peak!)!).
      -Wait: if View 1 is always dom=0 and View 2 is in {1,2,3,4} (equal 25% each, plus 15% dom=0 AGC),
        then across the concatenated pair batch (2*B), EVERY vehicle class appears equally in ALL 5 domains
        (P(y|dom) == P(y) identically!!), AND View 1 provides a clean high-visibility anchor while View 2
        provides the exact perturbed counterpart at the IDENTICAL shared 56x56 spatial coordinates!
    """
    rng = np.random.default_rng(ep_seed)
    n_k = len(tr_pack["keys"])
    N = n_k * 4
    order = rng.permutation(N)
    usable_d = [i for i in range(n_k) if tr_pack["usable_donor"][i]]
    acqs = [k[1:] for k in tr_pack["keys"]]

    crops1 = np.empty((N, CROP_SIZE, CROP_SIZE), dtype=np.uint8)
    crops2 = np.empty((N, CROP_SIZE, CROP_SIZE), dtype=np.uint8)
    imgs2_full = np.empty((N, 128, 128), dtype=np.uint8)
    boxes_shared = np.empty((N, 4), dtype=np.int32)
    lbls = np.empty(N, dtype=np.int64)
    dom1 = np.zeros(N, dtype=np.int64)
    dom2 = np.empty(N, dtype=np.int64)
    m1_v1 = np.empty((N, 2, 8, 8), dtype=np.float16)

    for pos, idx_flat in enumerate(order):
        ki, pi = divmod(int(idx_flat), 4)
        y0 = tr_pack["tifs"][ki, pi]
        # Shared 56x56 crop coordinate anchored on clean R4 blk24 peak + shared ±8px localization jitter!
        px0, py0 = float(clean_peaks_xy[idx_flat, 0]), float(clean_peaks_xy[idx_flat, 1])
        jdx = int(rng.integers(-JITTER_PX, JITTER_PX + 1))
        jdy = int(rng.integers(-JITTER_PX, JITTER_PX + 1))
        x0, y0_b, x1, y1_b = fixed_box_56(px0 + jdx, py0 + jdy)
        boxes_shared[pos] = (x0, y0_b, x1, y1_b)

        # Independent random interference domain for View 2 (strictly independent of class y!)
        u = float(rng.random())
        if u < 0.12:
            d2 = 0  # pure AGC/gamma clean twin
        elif u < 0.34:
            d2 = 1  # diffuse
        elif u < 0.56:
            d2 = 2  # dir_std
        elif u < 0.78:
            d2 = 3  # hard_wall (Panel B family; Panel C oblique walls NEVER in training!)
        else:
            d2 = 4  # real_bg

        d_ki = -1
        if d2 == 4:
            while True:
                cand = usable_d[int(rng.integers(len(usable_d)))]
                if acqs[cand] != acqs[ki]:
                    d_ki = cand
                    break

        y2 = perturb_single_domain(
            y0, d2, rng,
            tr_pack["tifs"][d_ki, pi] if d_ki >= 0 else None,
            tr_pack["boxes"][d_ki] if d_ki >= 0 else None,
        )
        imgs2_full[pos] = y2
        crops1[pos] = y0[y0_b:y1_b, x0:x1]
        crops2[pos] = y2[y0_b:y1_b, x0:x1]
        lbls[pos] = tr_pack["lbls"][ki]
        dom2[pos] = d2
        m1_v1[pos] = clean_m1_2ch[idx_flat]

    # Compute M1 original-grid 8x8 risk maps ONCE for View 2 (shared identically across L1, L2, L3!)
    m1_v2 = compute_m1_fixed_maps_full(imgs2_full, m1_bank, device, ep_seed + 77)["m1_2ch"]
    pix_sha = hashlib.sha256(crops1.tobytes() + crops2.tobytes() + boxes_shared.tobytes()).hexdigest()
    return {
        "crops1": crops1,
        "crops2": crops2,
        "boxes": boxes_shared,
        "lbls": lbls,
        "dom1": dom1,
        "dom2": dom2,
        "m1_v1": m1_v1,
        "m1_v2": m1_v2,
        "pix_sha": pix_sha,
    }


def train_local_one_epoch(
    model: LocalSIPCNet,
    ema_m: LocalSIPCNet,
    opt,
    sched,
    ep_pack: dict,
    arm_name: str,
    grl_lambda: float,
    bp_mask_56: torch.Tensor,
    device: torch.device,
) -> dict:
    model.train()
    N = len(ep_pack["lbls"])
    tot_ce, tot_part, tot_dom, steps = 0.0, 0.0, 0.0, 0
    use_pair = arm_name in ("L2_PairInv", "L3_PairInv_CDAN")
    use_cdan = arm_name == "L3_PairInv_CDAN"

    for s in range(0, N, BATCH_SIZE):
        e = min(N, s + BATCH_SIZE)
        if e - s < 2:
            continue
        c1 = torch.from_numpy(ep_pack["crops1"][s:e]).to(device, non_blocking=True)
        c2 = torch.from_numpy(ep_pack["crops2"][s:e]).to(device, non_blocking=True)
        bx = torch.from_numpy(ep_pack["boxes"][s:e]).to(device, non_blocking=True)
        yb = torch.from_numpy(ep_pack["lbls"][s:e]).to(device, non_blocking=True)
        d1 = torch.from_numpy(ep_pack["dom1"][s:e]).to(device, non_blocking=True)
        d2 = torch.from_numpy(ep_pack["dom2"][s:e]).to(device, non_blocking=True)
        m1 = torch.from_numpy(ep_pack["m1_v1"][s:e]).to(device, non_blocking=True)
        m2 = torch.from_numpy(ep_pack["m1_v2"][s:e]).to(device, non_blocking=True)

        x1 = build_anti_agc_4ch_local(c1, bp_mask_56)
        x2 = build_anti_agc_4ch_local(c2, bp_mask_56)
        r1 = sample_m1_to_crop_7x7(m1, bx)  # (B, 2, 7, 7)
        r2 = sample_m1_to_crop_7x7(m2, bx)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg1, fsp1, _, dom1_lg = model(x1, r1, grl_lambda=(grl_lambda if use_cdan else 0.0))
            lg2, fsp2, _, dom2_lg = model(x2, r2, grl_lambda=(grl_lambda if use_cdan else 0.0))

            loss_ce = 0.5 * (
                F.cross_entropy(lg1, yb, label_smoothing=0.08) + F.cross_entropy(lg2, yb, label_smoothing=0.08)
            )
            loss = loss_ce

            l_p_val = 0.0
            if use_pair:
                # Visibility-weighted same-part cosine invariance: ONLY still-clear parts match!
                m_clear = ((1.0 - r1[:, 0]) * (1.0 - r2[:, 0])).clamp(0.0, 1.0)  # (B, 7, 7)
                f1_n = F.normalize(fsp1.float(), dim=1)
                f2_n = F.normalize(fsp2.float(), dim=1)
                cos_sp = (f1_n * f2_n).sum(dim=1)  # (B, 7, 7)
                loss_part = ((1.0 - cos_sp) * m_clear).sum() / m_clear.sum().clamp_min(1.0)

                # Visibility-weighted logit consistency (clean view1 -> perturbed view2)
                w_vis = (1.0 - r2[:, 0].mean(dim=(1, 2))).clamp(0.1, 1.0)
                p1_t = F.softmax(lg1.float().detach() / 1.5, dim=1)
                lp2_t = F.log_softmax(lg2.float() / 1.5, dim=1)
                kl_per = F.kl_div(lp2_t, p1_t, reduction="none").sum(dim=1)
                loss_kl = (kl_per * w_vis).mean()

                loss = loss + LAMBDA_PART * loss_part + LAMBDA_KL * loss_kl
                l_p_val = float((LAMBDA_PART * loss_part + LAMBDA_KL * loss_kl).item())

            l_d_val = 0.0
            if use_cdan and dom1_lg is not None:
                loss_dom = 0.5 * (F.cross_entropy(dom1_lg, d1) + F.cross_entropy(dom2_lg, d2))
                loss = loss + loss_dom
                l_d_val = float(loss_dom.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        s2c.update_ema_trainable(ema_m, model, EMA_DECAY)
        tot_ce += float(loss_ce.item())
        tot_part += l_p_val
        tot_dom += l_d_val
        steps += 1
    return {"ce": round(tot_ce / max(1, steps), 4), "pair": round(tot_part / max(1, steps), 4), "dom": round(tot_dom / max(1, steps), 4)}


@torch.no_grad()
def eval_local_logits_and_rloc(
    model: LocalSIPCNet,
    imgs_u8: np.ndarray,
    boxes_56: np.ndarray,
    m1_2ch: np.ndarray,
    bp_mask_56: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs frozen LocalSIPCNet on 56x56 crops + M1 7x7 risk, returning (logits (N,40), r_loc (N,))."""
    model.eval()
    N = len(imgs_u8)
    crops = extract_crops_56_u8(imgs_u8, boxes_56)
    logits = np.empty((N, 40), dtype=np.float32)
    r_loc = np.empty(N, dtype=np.float32)

    for s in range(0, N, 256):
        e = min(N, s + 256)
        cb = torch.from_numpy(crops[s:e]).to(device, non_blocking=True)
        bx = torch.from_numpy(boxes_56[s:e]).to(device, non_blocking=True)
        mb = torch.from_numpy(m1_2ch[s:e]).to(device, non_blocking=True)
        x4 = build_anti_agc_4ch_local(cb, bp_mask_56)
        r7 = sample_m1_to_crop_7x7(mb, bx)
        r_loc[s:e] = (r7[:, 0].mean(dim=(1, 2)) + 0.5 * r7[:, 1].mean(dim=(1, 2))).cpu().numpy()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg, _, _, _ = model(x4, r7, grl_lambda=0.0)
        logits[s:e] = lg.float().cpu().numpy()
    return logits, r_loc


def znorm_logits(L: np.ndarray) -> np.ndarray:
    return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-6)


def fuse_tail_logits(L_glob: np.ndarray, L_loc: np.ndarray, r_loc: np.ndarray, alpha0: float, gamma: float) -> np.ndarray:
    zg = znorm_logits(L_glob)
    zl = znorm_logits(L_loc)
    w = (alpha0 * np.exp(-gamma * r_loc))[:, None].astype(np.float32)
    return zg + w * zl


# =============================================================================
# RESCUE VS HARM DIAGNOSTIC STRATIFIED BY LOCAL M1 VISIBILITY TERCILES
# =============================================================================
def rescue_vs_harm_by_visibility(
    pred_glob: dict,
    pred_tail_list: list[dict],
    r_loc_by_scene: dict,
    scene_packs: dict,
) -> dict:
    """
    Reviewer's #1 diagnostic:
      - Rescue rate: Global Wrong -> Tail Right (as % of total chips and % of global errors)
      - Harm rate  : Global Right -> Tail Wrong (as % of total chips and % of global correct)
      - Net gain   : Rescue - Harm
    Stratified by Local M1 Visibility Terciles (Clear = lowest 1/3 r_loc, Moderate = mid 1/3, Corrupted = top 1/3)!
    """
    out = {"overall": {}, "by_visibility_tercile": {}}
    n_seeds = len(pred_tail_list)

    def calc_for_mask(masks_sc: dict):
        by_sc = {}
        for sc in ("factory", "urban", "woodland"):
            m = masks_sc[sc]
            lb = scene_packs[sc]["lbls"][m]
            g_ok = pred_glob[sc][m] == lb
            resc_s, harm_s, net_s = [], [], []
            for si in range(n_seeds):
                t_ok = pred_tail_list[si][sc][m] == lb
                resc = float(((~g_ok) & t_ok).mean())
                harm = float((g_ok & (~t_ok)).mean())
                resc_s.append(resc)
                harm_s.append(harm)
                net_s.append(resc - harm)
            by_sc[sc] = {
                "n": int(m.sum()),
                "global_acc": round(float(g_ok.mean()), 5),
                "rescue_rate": round(float(np.mean(resc_s)), 5),
                "harm_rate": round(float(np.mean(harm_s)), 5),
                "net_gain": round(float(np.mean(net_s)), 5),
                "rescue_to_harm_ratio": round(float(np.mean(resc_s) / max(np.mean(harm_s), 1e-6)), 3),
            }
        m3_r = float(np.mean([by_sc[s]["rescue_rate"] for s in ("factory", "urban", "woodland")]))
        m3_h = float(np.mean([by_sc[s]["harm_rate"] for s in ("factory", "urban", "woodland")]))
        return {
            "n_total": int(sum(by_sc[s]["n"] for s in ("factory", "urban", "woodland"))),
            "mean3_rescue_pp": round(m3_r * 100, 3),
            "mean3_harm_pp": round(m3_h * 100, 3),
            "mean3_net_pp": round((m3_r - m3_h) * 100, 3),
            "mean3_rescue_to_harm_ratio": round(m3_r / max(m3_h, 1e-6), 3),
            "by_scene": by_sc,
        }

    out["overall"] = calc_for_mask({sc: np.ones(len(scene_packs[sc]["lbls"]), dtype=bool) for sc in ("factory", "urban", "woodland")})
    q33 = {sc: float(np.percentile(r_loc_by_scene[sc], 33.33)) for sc in ("factory", "urban", "woodland")}
    q67 = {sc: float(np.percentile(r_loc_by_scene[sc], 66.67)) for sc in ("factory", "urban", "woodland")}
    for tname, fn in [
        ("clear_low_risk", lambda sc: r_loc_by_scene[sc] <= q33[sc]),
        ("moderate_risk", lambda sc: (r_loc_by_scene[sc] > q33[sc]) & (r_loc_by_scene[sc] <= q67[sc])),
        ("corrupted_high_risk", lambda sc: r_loc_by_scene[sc] > q67[sc]),
    ]:
        out["by_visibility_tercile"][tname] = calc_for_mask({sc: fn(sc) for sc in ("factory", "urban", "woodland")})
    return out


# =============================================================================
# PUBLICATION FIGURE (4 PANELS)
# =============================================================================
def make_stage5_figure(report: dict, out_path: Path):
    plt.rcParams.update({
        "font.size": 8.3,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.6), dpi=180)
    fig.subplots_adjust(wspace=0.27, hspace=0.35, top=0.91, bottom=0.07, left=0.07, right=0.98)
    fig.suptitle(
        "Stage 5: Complete 3-Stage Architecture (R4 Head → Risk-Aware & CDAN Local Middle → Reliability-Gated Tail)",
        fontsize=11.6,
        fontweight="bold",
        y=0.965,
    )

    # Panel A: Step 1 Pure-Source Oracle vs M1 Ceiling on Frozen Lean R4
    ax = axes[0, 0]
    s1 = report["step1_pure_source_oracle_ceiling"]
    pkeys = ["panel_a_sh0", "panel_b_sh0", "panel_b_sh16", "panel_c_sh0", "panel_c_sh16"]
    plbls = ["Panel A\n0 px", "Panel B\n0 px", "Panel B\n±16 px", "Panel C\n0 px", "Panel C\n±16 px"]
    x = np.arange(len(pkeys))
    w = 0.20
    for j, (ak, lbl, col) in enumerate([
        ("Lean_R4", "Lean R4", "#6c757d"),
        ("M1_LG", "R4 + M1_LG", "#457b9d"),
        ("M1_Ea", "R4 + M1_Ea", "#1d3557"),
        ("Oracle_f_rev", "R4 + Oracle f_rev", "#2a9d8f"),
    ]):
        vs = [s1[p]["top1"][ak] * 100 for p in pkeys]
        ax.bar(x + (j - 1.5) * w, vs, width=w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Pure-Source master_test Top-1 (%)")
    ax.set_title("A. Step 1: Oracle f_rev vs M1 Ceiling on Frozen Lean R4")
    ax.legend(loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Step 2 & Step 3 Full 77,791 Target Ladder (3-Seed Mean ± SD)
    ax = axes[0, 1]
    t77 = report["step2_step3_target_full_77791"]
    l_specs = [
        ("Lean_R4", "Lean R4", False),
        ("Global_R4_FixedM1", "Global\nR4+M1", False),
        ("Tail_FixCtr56_L3_Gated", "Global +\nFixCtr56", True),
        ("Tail_R4Loc56_L1_Gated", "Global +\nR4Loc L1", True),
        ("Tail_R4Loc56_L2_Gated", "Global +\nL2 PairInv", True),
        ("Tail_R4Loc56_L3_Static", "Global +\nL3 Static", True),
        ("Tail_R4Loc56_L3_Gated", "Full 3-Stage\nL3 Gated", True),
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
    ax.plot(xb, mv, color="#111111", marker="D", ms=4.8, lw=1.8, label="3-Scene Mean", zorder=5)
    for xi, mval in enumerate(mv):
        ax.text(xi, max(fv[xi], uv[xi], wv[xi], mval) + 0.8, f"{mval:.2f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in l_specs], fontsize=6.9)
    ax.set_ylim(0, max(max(fv), max(uv), max(wv)) * 1.18)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("B. Full 77,791 Target Ladder (Step 2 Loc + Step 3 CDAN, 3 Seeds)")
    ax.legend(loc="lower right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Paired 3-Seed Contrasts on Full 77,791 Chips (Acq-Grouped 95% CI)
    ax = axes[1, 0]
    tc = t77["contrasts_3seed"]
    cl = [
        ("Full3Stage_minus_LeanR4", "Full 3-Stage − Lean R4"),
        ("Full3Stage_minus_GlobalR4M1", "Full 3-Stage − Global(R4+M1)"),
        ("R4Loc_minus_FixCtr_L3", "Step 2 Loc: R4Loc56 − FixCtr56"),
        ("L2_PairInv_minus_L1_CE", "Step 3a: L2 PairInv − L1 CE"),
        ("L3_CDAN_minus_L2_PairInv", "Step 3b (CDAN): L3 − L2 PairInv"),
        ("GatedTail_minus_StaticTail_L3", "Tail Gate: M1-Gated − Static"),
        ("SoloLocal_R4Loc_minus_FixCtr", "Solo Local: R4Loc56 − FixCtr56"),
        ("SoloLocal_L3_minus_L2", "Solo Local CDAN: L3 − L2"),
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
            ax.text(tc[k]["mean_3scene_ci95_lo"] * 100 - 0.08, yi, f"{dv:+.2f}pp", va="center", ha="right", fontsize=7.2, fontweight="bold")
        else:
            ax.text(tc[k]["mean_3scene_ci95_hi"] * 100 + 0.08, yi, f"{dv:+.2f}pp", va="center", ha="left", fontsize=7.2, fontweight="bold")
    pad_lo = min(-1.0, min(tc[k]["mean_3scene_ci95_lo"] * 100 for k, _ in cl) - 0.9)
    pad_hi = max(1.5, max(tc[k]["mean_3scene_ci95_hi"] * 100 for k, _ in cl) + 1.1)
    ax.set_xlim(pad_lo, pad_hi)
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in cl], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("3-Seed Mean 3-Scene ΔTop-1 (pp, Acq-Grouped 95% CI)")
    ax.set_title("C. Full 77,791 Paired Causal Contrasts (Steps 2 & 3)")
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Rescue vs Harm Breakdown by Local M1 Visibility Terciles (Static vs M1-Gated Tail!)
    ax = axes[1, 1]
    rh_st = report["rescue_vs_harm_77791"]["Tail_R4Loc56_L3_Static"]["by_visibility_tercile"]
    rh_gt = report["rescue_vs_harm_77791"]["Tail_R4Loc56_L3_Gated"]["by_visibility_tercile"]
    tks = ["clear_low_risk", "moderate_risk", "corrupted_high_risk"]
    tlbls = ["Clear Local\n(Low Risk)", "Moderate\nRisk", "Corrupted Local\n(High Risk)"]
    xd = np.arange(3)
    w = 0.19
    ax.bar(xd - 1.5 * w, [rh_st[t]["mean3_rescue_pp"] for t in tks], width=w, color="#8ecae6", label="Static: Rescue (+)")
    ax.bar(xd - 0.5 * w, [-rh_st[t]["mean3_harm_pp"] for t in tks], width=w, color="#ffb703", label="Static: Harm (−)")
    ax.bar(xd + 0.5 * w, [rh_gt[t]["mean3_rescue_pp"] for t in tks], width=w, color="#2a9d8f", label="M1-Gated: Rescue (+)")
    ax.bar(xd + 1.5 * w, [-rh_gt[t]["mean3_harm_pp"] for t in tks], width=w, color="#e63946", label="M1-Gated: Harm (−)")
    ax.axhline(0.0, color="#222222", lw=1.0)
    for xi, tk in enumerate(tks):
        nst = rh_st[tk]["mean3_net_pp"]
        ngt = rh_gt[tk]["mean3_net_pp"]
        top_y = max(rh_st[tk]["mean3_rescue_pp"], rh_gt[tk]["mean3_rescue_pp"]) + 0.35
        ax.text(xi, top_y, f"Net: St={nst:+.2f} / Gt={ngt:+.2f}pp", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(tlbls)
    ax.set_ylabel("3-Scene Mean Chip Fraction: +Rescue / −Harm (pp)")
    ax.set_title("D. Rescue vs Harm by Local M1 Visibility (Static vs M1-Gated Tail)")
    ax.legend(loc="lower left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 5 figure -> {out_path}", flush=True)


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
    print("STAGE 5: FULL 3-STAGE ARCHITECTURE (R4 HEAD -> RISK/CDAN LOCAL -> GATED TAIL)")
    print(f"Device: {torch.cuda.get_device_name(0)} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # PHASE 0: Pre-flight unit tests
    unit_res = run_stage5_unit_tests(device)

    # Load pure-source master split, frozen Lean R4, and frozen M1_MLP_v2
    ms = d.base.build_master_split(np.random.default_rng(20261127))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    sorted_to_tid = s4a.build_sorted_to_tid(ms, cls_names)
    tif_splits = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    r4_enc, r4_sha = s4a.load_frozen_lean_r4(device)
    m1_bank = s2f.load_frozen_m1_bank(STAGE2E_DIR / "M1_MLP_v2", device)
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)
    bp_mask_56 = make_bp_mask_56(device)

    # =========================================================================
    # STEP 1: PURE-SOURCE ORACLE vs M1 CEILING ON FROZEN LEAN R4 (target_reads == 0)
    # =========================================================================
    step1_p = OUT_DIR / "step1_oracle_ceiling.json"
    if step1_p.exists():
        step1_res = json.loads(step1_p.read_text(encoding="utf-8"))
        print("\n[RESUME] Loaded cached step1_oracle_ceiling.json", flush=True)
    else:
        step1_res = run_step1_oracle_vs_m1_ceiling(tif_splits["test"], r4_enc, m1_bank, bp_mask_224, sorted_to_tid, device)
        d.save_json(step1_p, step1_res)

    # =========================================================================
    # PREPARE PURE-SOURCE R4 CLEAN PEAKS & VAL/TEST PANELS (target_reads == 0)
    # =========================================================================
    print("\nPrecomputing clean R4 blk24 peaks & M1 maps on master_train + pure-source val/test panels...", flush=True)
    tr_imgs_flat = tif_splits["train"]["tifs"].reshape(-1, 128, 128)
    A24_tr, _, _ = s4a.run_lean_r4_pass1(r4_enc, tr_imgs_flat, bp_mask_224, sorted_to_tid, device, cache_block=24)
    px_tr, py_tr, _, _ = s4a.attn_to_peak_shift(A24_tr)
    clean_peaks_tr = np.stack([px_tr, py_tr], axis=-1).astype(np.float32)
    clean_m1_tr = compute_m1_fixed_maps_full(tr_imgs_flat, m1_bank, device, BASE_SEED + 100)["m1_2ch"]
    del A24_tr

    # Build pure-source master_val (Clean / A / B 0px / B ±16px) & master_test (+ Unseen Panel C 0/±16px!)
    def build_panel_with_r4_m1(pack: dict, ptype: str, sh: int, soff: int) -> dict:
        pk = s4a.build_source_panel_with_shift(pack, ptype, sh, soff)
        N = len(pk["lbls"])
        z0 = np.zeros(N, dtype=np.int64)
        A24, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, pk["imgs"], bp_mask_224, sorted_to_tid, device, cache_block=R4_ATTN_START)
        px, py, _, _ = s4a.attn_to_peak_shift(A24)
        cm = compute_m1_fixed_maps_full(pk["imgs"], m1_bank, device, BASE_SEED + soff + 5)
        dp_ea = s4a.project_and_center_rev_maps(cm["Ea_rev"], z0, z0)
        L_r4_m1, _ = s4a.forward_lean_r4_from_cache(
            r4_enc, pre10, R4_ATTN_START, dp_ea, R4_ATTN_START, R4_A_REV_ATTN, R4_A_REV_POOL, sorted_to_tid, device
        )
        del pre10
        bx_r4 = peaks_to_boxes56(px, py)
        bx_fix = np.tile(np.array(fixed_box_56(63.5, 63.5), dtype=np.int32), (N, 1))
        return {
            "imgs": pk["imgs"],
            "lbls": pk["lbls"],
            "acqs": pk["acqs"],
            "L_r4": L_r4,
            "L_r4_m1": L_r4_m1,
            "boxes_r4": bx_r4,
            "boxes_fix": bx_fix,
            "m1_2ch": cm["m1_2ch"],
        }

    val_panels = {
        "clean": build_panel_with_r4_m1(tif_splits["val"], "clean", 0, 321000),
        "panel_a": build_panel_with_r4_m1(tif_splits["val"], "panel_a_std", 0, 322000),
        "panel_b_sh0": build_panel_with_r4_m1(tif_splits["val"], "panel_b_hard_dir", 0, 323000),
        "panel_b_sh16": build_panel_with_r4_m1(tif_splits["val"], "panel_b_hard_dir", 16, 324000),
    }
    test_panels = {
        "clean": build_panel_with_r4_m1(tif_splits["test"], "clean", 0, 331000),
        "panel_a": build_panel_with_r4_m1(tif_splits["test"], "panel_a_std", 0, 332000),
        "panel_b_sh0": build_panel_with_r4_m1(tif_splits["test"], "panel_b_hard_dir", 0, 333000),
        "panel_b_sh16": build_panel_with_r4_m1(tif_splits["test"], "panel_b_hard_dir", 16, 334000),
        "panel_c_sh0": build_panel_with_r4_m1(tif_splits["test"], "panel_c_unseen", 0, 335000),
        "panel_c_sh16": build_panel_with_r4_m1(tif_splits["test"], "panel_c_unseen", 16, 336000),
    }
    assert d.base.AUDIT.target_reads == 0

    # =========================================================================
    # STEP 3-TRAIN: 3 SEEDS x 3 ARMS PURE-SOURCE LOCAL SPECIALIST TRAINING (target_reads == 0)
    # =========================================================================
    n_tr = len(tr_imgs_flat)
    steps_per_ep = n_tr // BATCH_SIZE + (1 if (n_tr % BATCH_SIZE) >= 2 else 0)
    seed_manifests = []

    for si, sd in enumerate(SEEDS):
        man_p = OUT_DIR / f"seed{sd}_local_manifest.json"
        if man_p.exists():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            all_ok = all(
                (OUT_DIR / f"seed{sd}_{an}.pt").exists()
                and d.sha(OUT_DIR / f"seed{sd}_{an}.pt") == man["checkpoint_hashes"][an]
                for an in LOCAL_ARMS
            )
            if all_ok:
                print(f"\n[RESUME] Seed {sd} ({si+1}/{len(SEEDS)}) already frozen & SHA-256 verified -> skipping!", flush=True)
                seed_manifests.append(man)
                continue

        t_sd = time.time()
        print("\n" + "=" * 78)
        print(f"STEP 3-TRAIN — SEED {sd} ({si+1}/{len(SEEDS)}): 3-Arm LocalSIPCNet (L1_CE / L2_PairInv / L3_CDAN)")
        print(f"  Pure source ONLY | Shared clean R4 blk24 56x56 coords | target_reads={d.base.AUDIT.target_reads}")
        print("=" * 78, flush=True)

        # Bit-identical initial weights across ALL 3 arms within seed (verified by SHA-256!)
        states = {}
        init_digests = {}
        for an in LOCAL_ARMS:
            torch.manual_seed(sd)
            m = LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
            init_digests[an] = model_state_digest(m)
            em = copy.deepcopy(m)
            opt = torch.optim.AdamW(m.parameters(), lr=LR_LOCAL, weight_decay=WD_LOCAL)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps_per_ep, eta_min=LR_LOCAL * 0.02)
            states[an] = {
                "m": m,
                "em": em,
                "opt": opt,
                "sched": sched,
                "best": -1.0,
                "best_ep": 0,
                "ckpt": OUT_DIR / f"seed{sd}_{an}.pt",
                "hist": [],
            }
        assert len(set(init_digests.values())) == 1, f"Init digest mismatch across arms: {init_digests}"
        print(f"  [INIT PARITY OK] All 3 arms share bit-exact init digest = {init_digests['L1_CE'][:16]}...", flush=True)

        ep_pix_hashes = []
        for ep in range(1, EPOCHS + 1):
            te0 = time.time()
            ep_pack = materialize_paired_local_epoch(
                tif_splits["train"], clean_peaks_tr, clean_m1_tr, m1_bank, device, sd * 100 + 6000 + ep
            )
            ep_pix_hashes.append(ep_pack["pix_sha"])
            t_gen = time.time() - te0

            # Smooth DANN GRL schedule (0 -> LAMBDA_CDAN_MAX)
            prog = float(ep - 1) / float(max(1, EPOCHS - 1))
            grl_lam = LAMBDA_CDAN_MAX * (2.0 / (1.0 + math.exp(-8.0 * prog)) - 1.0)

            for an in LOCAL_ARMS:
                st = states[an]
                st["m"].to(device)
                st["em"].to(device)
                s3a.mv_opt(st["opt"], device)
                logs = train_local_one_epoch(st["m"], st["em"], st["opt"], st["sched"], ep_pack, an, grl_lam, bp_mask_56, device)
                if ep in (6, 10, 14, 16, 17, 18):
                    vaccs = {}
                    for pk_n, vp in val_panels.items():
                        lg_v, _ = eval_local_logits_and_rloc(st["em"], vp["imgs"], vp["boxes_r4"], vp["m1_2ch"], bp_mask_56, device)
                        vaccs[pk_n] = float((lg_v.argmax(1) == vp["lbls"]).mean())
                    obj = float(np.mean(list(vaccs.values())))
                    st["hist"].append({"ep": ep, **logs, "val_obj": round(obj, 5), "val_by_panel": {k: round(v, 5) for k, v in vaccs.items()}})
                    if obj > st["best"]:
                        st["best"], st["best_ep"] = obj, ep
                        torch.save(
                            {
                                "state_dict": {k: v.cpu() for k, v in st["em"].state_dict().items()},
                                "seed": sd,
                                "arm": an,
                                "epoch": ep,
                                "val_obj": round(obj, 6),
                                "alpha_rev": round(float(F.softplus(st["em"].u_rev).item()), 4),
                                "alpha_tie": round(float(F.softplus(st["em"].u_tie).item()), 4),
                            },
                            st["ckpt"],
                        )
                st["m"].cpu()
                st["em"].cpu()
                s3a.mv_opt(st["opt"], torch.device("cpu"))
                torch.cuda.empty_cache()

            if ep in (1, 6, 10, 14, 18):
                if states["L1_CE"]["hist"]:
                    msg = " | ".join(f"{an}:{states[an]['hist'][-1]['val_obj']*100:.2f}%" for an in LOCAL_ARMS)
                else:
                    msg = f"ep1 CE={logs['ce']:.3f}"
                print(f"  [Seed {sd} ep {ep:2d}/{EPOCHS}] gen={t_gen:.1f}s tot={time.time()-te0:.1f}s grl={grl_lam:.3f} | {msg}", flush=True)

        ckpt_hashes = {an: d.sha(states[an]["ckpt"]) for an in LOCAL_ARMS}
        tr_meta = {an: {"best_ep": states[an]["best_ep"], "best_val_obj": round(states[an]["best"], 6), "hist": states[an]["hist"]} for an in LOCAL_ARMS}
        del states
        torch.cuda.empty_cache()

        assert d.base.AUDIT.target_reads == 0
        man = {
            "seed": sd,
            "init_digest": init_digests["L1_CE"],
            "checkpoint_hashes": ckpt_hashes,
            "epoch_pixel_hashes": ep_pix_hashes,
            "training_summary": tr_meta,
            "elapsed_sec": round(time.time() - t_sd, 1),
        }
        d.save_json(man_p, man)
        seed_manifests.append(man)
        print(f"  [FROZEN SEED {sd}] All 3 local models hashed in {(time.time()-t_sd)/60:.1f} min (target_reads=0).", flush=True)

    # =========================================================================
    # PHASE 3: PURE-SOURCE RELIABILITY-GATED TAIL FUSION LOCK (master_val ONLY, target_reads == 0)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 3: PURE-SOURCE RELIABILITY-GATED TAIL FUSION LOCK (master_val ONLY, target_reads == 0)")
    print("=" * 78, flush=True)

    # Load all 9 frozen local models
    local_models = {}
    for sd in SEEDS:
        local_models[sd] = {}
        for an in LOCAL_ARMS:
            ck = torch.load(OUT_DIR / f"seed{sd}_{an}.pt", map_location="cpu", weights_only=False)
            m = LocalSIPCNet(num_classes=40, n_domains=N_DOMAINS)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            local_models[sd][an] = m

    # Evaluate L3 on pure-source master_val across all 3 seeds to lock ONE universal (alpha_static*, alpha0*, gamma*)
    val_l3_logits = {pk_n: [] for pk_n in val_panels}
    val_rloc = {}
    for pk_n, vp in val_panels.items():
        for sd in SEEDS:
            ml = local_models[sd]["L3_PairInv_CDAN"].to(device)
            lg_l, rl = eval_local_logits_and_rloc(ml, vp["imgs"], vp["boxes_r4"], vp["m1_2ch"], bp_mask_56, device)
            ml.cpu()
            val_l3_logits[pk_n].append(lg_l)
            val_rloc[pk_n] = rl
        torch.cuda.empty_cache()

    ALPHA_GRID = [0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.00, 1.25]
    GAMMA_GRID = [0.0, 1.0, 2.0, 3.5, 5.0, 7.5]

    best_static = (-1.0, 0.35)
    best_gated = (-1.0, 0.50, 2.0)
    tail_grid_rows = []
    # Lock on equal-weight of non-memorized stressed val panels (panel_b_sh0 + panel_b_sh16,
    # where R4 is in realistic 50%-64% regime & r_loc spans [0.05, 0.65] cleanly), guarded so
    # mild panel_a never drops more than 1.0 pp vs Global R4+M1! (100% pure source, target_reads==0!)
    r4m1_val_a = float((val_panels["panel_a"]["L_r4_m1"].argmax(1) == val_panels["panel_a"]["lbls"]).mean())
    for a0 in ALPHA_GRID:
        for gm in GAMMA_GRID:
            p_accs = {}
            for pk_n, vp in val_panels.items():
                s_accs = [float((fuse_tail_logits(vp["L_r4_m1"], lg_l, val_rloc[pk_n], a0, gm).argmax(1) == vp["lbls"]).mean()) for lg_l in val_l3_logits[pk_n]]
                p_accs[pk_n] = float(np.mean(s_accs))
            obj_val = 0.5 * (p_accs["panel_b_sh0"] + p_accs["panel_b_sh16"])
            guard_ok = (p_accs["panel_a"] >= r4m1_val_a - 0.010)
            tail_grid_rows.append({"alpha0": a0, "gamma": gm, "stress_val_top1": round(obj_val, 6), "guard_ok": guard_ok, "by_panel": {k: round(v, 5) for k, v in p_accs.items()}})
            if guard_ok and gm == 0.0 and obj_val > best_static[0] + 1e-9:
                best_static = (obj_val, a0)
            if guard_ok and gm > 0.0 and obj_val > best_gated[0] + 1e-9:
                best_gated = (obj_val, a0, gm)

    alpha_static_star = float(best_static[1])
    alpha_gated_star = float(best_gated[1])
    gamma_gated_star = float(best_gated[2])
    print(
        f"  [LOCKED TAIL PARAMS] Static: alpha*={alpha_static_star:.2f} (val={best_static[0]*100:.2f}%) | "
        f"M1-Gated: alpha0*={alpha_gated_star:.2f}, gamma*={gamma_gated_star:.2f} (val={best_gated[0]*100:.2f}%)",
        flush=True,
    )

    # Pure-source master_test summary (Clean, A, B 0/16, Unseen Panel C 0/16!)
    src_test_summary = {}
    for pk_n, tp in test_panels.items():
        r4_acc = float((tp["L_r4"].argmax(1) == tp["lbls"]).mean())
        r4m1_acc = float((tp["L_r4_m1"].argmax(1) == tp["lbls"]).mean())
        arm_accs = {"Lean_R4": round(r4_acc, 6), "Global_R4_FixedM1": round(r4m1_acc, 6)}
        for an in LOCAL_ARMS:
            solo_r4, tail_st, tail_gt = [], [], []
            for sd in SEEDS:
                ml = local_models[sd][an].to(device)
                lg_l, rl = eval_local_logits_and_rloc(ml, tp["imgs"], tp["boxes_r4"], tp["m1_2ch"], bp_mask_56, device)
                ml.cpu()
                solo_r4.append(float((lg_l.argmax(1) == tp["lbls"]).mean()))
                tail_st.append(float((fuse_tail_logits(tp["L_r4_m1"], lg_l, rl, alpha_static_star, 0.0).argmax(1) == tp["lbls"]).mean()))
                tail_gt.append(float((fuse_tail_logits(tp["L_r4_m1"], lg_l, rl, alpha_gated_star, gamma_gated_star).argmax(1) == tp["lbls"]).mean()))
            arm_accs[f"Solo_{an}"] = round(float(np.mean(solo_r4)), 6)
            arm_accs[f"Tail_{an}_Static"] = round(float(np.mean(tail_st)), 6)
            arm_accs[f"Tail_{an}_Gated"] = round(float(np.mean(tail_gt)), 6)
        src_test_summary[pk_n] = arm_accs
        print(
            f"  [SrcTest {pk_n:12s}] R4={r4_acc*100:5.2f}% R4+M1={r4m1_acc*100:5.2f}% | "
            f"Solo(L1/L2/L3)={arm_accs['Solo_L1_CE']*100:4.1f}/{arm_accs['Solo_L2_PairInv']*100:4.1f}/{arm_accs['Solo_L3_PairInv_CDAN']*100:4.1f}% | "
            f"GatedTail(L1/L2/L3)={arm_accs['Tail_L1_CE_Gated']*100:5.2f}/{arm_accs['Tail_L2_PairInv_Gated']*100:5.2f}/{arm_accs['Tail_L3_PairInv_CDAN_Gated']*100:5.2f}%",
            flush=True,
        )

    source_access_pre_target = d.base.AUDIT.summary()
    assert source_access_pre_target["total_target_reads"] == 0, "TARGET LEAK BEFORE PHASE 4!"

    pre_target_man = {
        "unit_tests": unit_res,
        "seeds": SEEDS,
        "all9_local_checkpoint_hashes": {str(m["seed"]): m["checkpoint_hashes"] for m in seed_manifests},
        "init_digests": {str(m["seed"]): m["init_digest"] for m in seed_manifests},
        "locked_tail_params": {
            "static_alpha": alpha_static_star,
            "gated_alpha0": alpha_gated_star,
            "gated_gamma": gamma_gated_star,
            "val_static_mean4": round(best_static[0], 6),
            "val_gated_mean4": round(best_gated[0], 6),
            "grid_rows": tail_grid_rows,
        },
        "pure_source_master_test": src_test_summary,
        "source_access_pre_target": source_access_pre_target,
    }
    pre_man_p = OUT_DIR / "all9_pre_target_freeze_manifest.json"
    d.save_json(pre_man_p, pre_target_man)
    pre_man_sha = d.sha(pre_man_p)
    print(f"\n[ALL 9 LOCAL MODELS + TAIL GATE FROZEN] sha={pre_man_sha[:16]}... | total_target_reads=0", flush=True)

    # Free source RAM before loading full 77,791 real target chips
    del tif_splits, tr_imgs_flat, clean_peaks_tr, clean_m1_tr, val_panels, test_panels, val_l3_logits
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 4: STEP 2 & STEP 3 FROZEN REAL TARGET RE-EVALUATION (ALL 77,791 CHIPS!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 4: FROZEN RE-EVALUATION ON PREVIOUSLY EVALUATED EOC_scene (77,791 CHIPS)")
    print("  All 9 local models + Tail gate frozen at target_reads==0; zero target tuning.")
    print("=" * 78, flush=True)

    full_scenes = {
        "factory": s2b.load_full_scene(EOC_ROOT / "test_factory", cls_to_idx, "factory"),
        "urban": s2b.load_full_scene(EOC_ROOT / "test_urban", cls_to_idx, "urban"),
        "woodland": s2b.load_full_scene(EOC_ROOT / "test_woodland", cls_to_idx, "woodland"),
    }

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

    # Prediction containers
    global_anchors = ["Lean_R4", "Global_R4_FixedM1", "Global_R4_FixedM1_LG"]
    arm_3s_keys = [
        "Solo_FixCtr56_L3",
        "Solo_R4Loc56_L1",
        "Solo_R4Loc56_L2",
        "Solo_R4Loc56_L3",
        "Tail_FixCtr56_L3_Static",
        "Tail_FixCtr56_L3_Gated",
        "Tail_R4Loc56_L1_Static",
        "Tail_R4Loc56_L1_Gated",
        "Tail_R4Loc56_L2_Static",
        "Tail_R4Loc56_L2_Gated",
        "Tail_R4Loc56_L3_Static",
        "Tail_R4Loc56_L3_Gated",
        "Tail_OnLeanR4_R4Loc56_L3_Gated",
    ]
    preds_glob = {ak: {} for ak in global_anchors}
    preds_3s = {sd: {ak: {} for ak in arm_3s_keys} for sd in SEEDS}
    rloc_r4_by_scene = {}

    CHUNK = 4096
    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        cache_p = OUT_DIR / f"cache_stage5_preds_{sc}.npz"
        pack = full_scenes[sc]
        N = len(pack["lbls"])
        if cache_p.exists():
            z = np.load(cache_p)
            for ak in global_anchors:
                preds_glob[ak][sc] = z[ak]
            for sd in SEEDS:
                for ak in arm_3s_keys:
                    preds_3s[sd][ak][sc] = z[f"s{sd}_{ak}"]
            rloc_r4_by_scene[sc] = z["rloc_r4"]
            print(f"  [CACHE HIT] Loaded {cache_p.name} ({N} chips)", flush=True)
            continue

        t_sc = time.time()
        for ak in global_anchors:
            preds_glob[ak][sc] = np.empty(N, dtype=np.int64)
        for sd in SEEDS:
            for ak in arm_3s_keys:
                preds_3s[sd][ak][sc] = np.empty(N, dtype=np.int64)
        rloc_r4_by_scene[sc] = np.empty(N, dtype=np.float32)

        for s in range(0, N, CHUNK):
            e = min(N, s + CHUNK)
            nc = e - s
            imgs_c = pack["imgs"][s:e]
            z0 = np.zeros(nc, dtype=np.int64)

            # Global R4 Pass 1 + Fixed M1 (Ea & LG)
            A24, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, imgs_c, bp_mask_224, sorted_to_tid, device, cache_block=R4_ATTN_START)
            px, py, _, _ = s4a.attn_to_peak_shift(A24)
            bx_r4 = peaks_to_boxes56(px, py)
            bx_fix = np.tile(np.array(fixed_box_56(63.5, 63.5), dtype=np.int32), (nc, 1))

            cm = compute_m1_fixed_maps_full(imgs_c, m1_bank, device, BASE_SEED + 70000 + sc_i * 100 + (s // CHUNK))
            dp_ea = s4a.project_and_center_rev_maps(cm["Ea_rev"], z0, z0)
            dp_lg = s4a.project_and_center_rev_maps(cm["LG_rev"], z0, z0)
            L_r4_m1, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10, R4_ATTN_START, dp_ea, R4_ATTN_START, R4_A_REV_ATTN, R4_A_REV_POOL, sorted_to_tid, device)
            L_r4_lg, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10, R4_ATTN_START, dp_lg, R4_ATTN_START, R4_A_REV_ATTN, R4_A_REV_POOL, sorted_to_tid, device)
            del pre10

            preds_glob["Lean_R4"][sc][s:e] = L_r4.argmax(1)
            preds_glob["Global_R4_FixedM1"][sc][s:e] = L_r4_m1.argmax(1)
            preds_glob["Global_R4_FixedM1_LG"][sc][s:e] = L_r4_lg.argmax(1)

            # Local 9 models across 3 seeds
            for sd in SEEDS:
                for an, short in [("L1_CE", "L1"), ("L2_PairInv", "L2"), ("L3_PairInv_CDAN", "L3")]:
                    ml = local_models[sd][an].to(device)
                    lg_r4, rl_r4 = eval_local_logits_and_rloc(ml, imgs_c, bx_r4, cm["m1_2ch"], bp_mask_56, device)
                    preds_3s[sd][f"Solo_R4Loc56_{short}"][sc][s:e] = lg_r4.argmax(1)
                    preds_3s[sd][f"Tail_R4Loc56_{short}_Static"][sc][s:e] = fuse_tail_logits(L_r4_m1, lg_r4, rl_r4, alpha_static_star, 0.0).argmax(1)
                    preds_3s[sd][f"Tail_R4Loc56_{short}_Gated"][sc][s:e] = fuse_tail_logits(L_r4_m1, lg_r4, rl_r4, alpha_gated_star, gamma_gated_star).argmax(1)
                    if short == "L3":
                        rloc_r4_by_scene[sc][s:e] = rl_r4
                        preds_3s[sd]["Tail_OnLeanR4_R4Loc56_L3_Gated"][sc][s:e] = fuse_tail_logits(L_r4, lg_r4, rl_r4, alpha_gated_star, gamma_gated_star).argmax(1)
                        lg_fx, rl_fx = eval_local_logits_and_rloc(ml, imgs_c, bx_fix, cm["m1_2ch"], bp_mask_56, device)
                        preds_3s[sd]["Solo_FixCtr56_L3"][sc][s:e] = lg_fx.argmax(1)
                        preds_3s[sd]["Tail_FixCtr56_L3_Static"][sc][s:e] = fuse_tail_logits(L_r4_m1, lg_fx, rl_fx, alpha_static_star, 0.0).argmax(1)
                        preds_3s[sd]["Tail_FixCtr56_L3_Gated"][sc][s:e] = fuse_tail_logits(L_r4_m1, lg_fx, rl_fx, alpha_gated_star, gamma_gated_star).argmax(1)
                    ml.cpu()
            torch.cuda.empty_cache()

        save_d = {"rloc_r4": rloc_r4_by_scene[sc]}
        for ak in global_anchors:
            save_d[ak] = preds_glob[ak][sc]
        for sd in SEEDS:
            for ak in arm_3s_keys:
                save_d[f"s{sd}_{ak}"] = preds_3s[sd][ak][sc]
        np.savez_compressed(cache_p, **save_d)
        print(
            f"  Evaluated & cached FULL {sc:8s} ({N:5d} chips, {time.time()-t_sc:.1f}s) | "
            f"R4={(preds_glob['Lean_R4'][sc]==pack['lbls']).mean()*100:.2f}% "
            f"R4+M1={(preds_glob['Global_R4_FixedM1'][sc]==pack['lbls']).mean()*100:.2f}% | "
            f"SoloL3={np.mean([(preds_3s[sd]['Solo_R4Loc56_L3'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% | "
            f"FixCtr56={np.mean([(preds_3s[sd]['Tail_FixCtr56_L3_Gated'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% "
            f"R4Loc(L1/L2/L3)={np.mean([(preds_3s[sd]['Tail_R4Loc56_L1_Gated'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}/"
            f"{np.mean([(preds_3s[sd]['Tail_R4Loc56_L2_Gated'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}/"
            f"{np.mean([(preds_3s[sd]['Tail_R4Loc56_L3_Gated'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}%",
            flush=True,
        )

    # Score Full 77,791 & Exact 12,047 R4 parity subset
    def score_stage5_suite(scene_packs: dict, pg: dict, p3: dict, title: str):
        print(f"\n--- {title} ---", flush=True)
        res = {"global_anchors": {}, "mean_3seed_arms": {}, "per_seed": {}, "contrasts_3seed": {}, "smallcar_sink_3seed": {}}
        for ak in global_anchors:
            row = {sc: s2b.score_predictions(pg[ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
            row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
            row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
            row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(pg[ak], scene_packs, cls_to_idx)
            res["global_anchors"][ak] = row
            print(
                f"  {ak:32s} | F={row['factory']['top1']*100:5.2f}% U={row['urban']['top1']*100:5.2f}% W={row['woodland']['top1']*100:5.2f}% | "
                f"Mean3={row['mean_3scene_top1']*100:5.2f}% | SmCar={row['smallcar_sink']['mean_3scene_smallcar_recall']*100:4.2f}% U_X3={row['smallcar_sink']['urban']['pred_x3000_frac']*100:4.1f}%",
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
                sc_sm[sc] = {
                    km: round(float(np.mean([res["per_seed"][str(sd)][ak]["smallcar_sink"][sc][km] for sd in SEEDS])), 5)
                    for km in ("smallcar_recall", "smallcar_as_largetruck_frac", "pred_x3000_frac", "pred_hawtai_frac")
                }
            sc_sm["mean_3scene_smallcar_recall"] = round(float(np.mean([sc_sm[s]["smallcar_recall"] for s in ("factory", "urban", "woodland")])), 5)
            res["smallcar_sink_3seed"][ak] = sc_sm
            print(
                f"  {ak:32s} | F={by_sc['factory']['mean']*100:5.2f}±{by_sc['factory']['sd']*100:.2f} "
                f"U={by_sc['urban']['mean']*100:5.2f}±{by_sc['urban']['sd']*100:.2f} "
                f"W={by_sc['woodland']['mean']*100:5.2f}±{by_sc['woodland']['sd']*100:.2f} | "
                f"Mean3={res['mean_3seed_arms'][ak]['mean_3scene_top1']*100:5.2f}±{res['mean_3seed_arms'][ak]['sd_3scene_top1']*100:.2f}% | "
                f"SmCar={sc_sm['mean_3scene_smallcar_recall']*100:4.2f}% U_X3={sc_sm['urban']['pred_x3000_frac']*100:4.1f}%",
                flush=True,
            )

        c_specs = [
            ("Full3Stage_minus_LeanR4", [p3[sd]["Tail_R4Loc56_L3_Gated"] for sd in SEEDS], [pg["Lean_R4"] for _ in SEEDS]),
            ("Full3Stage_minus_GlobalR4M1", [p3[sd]["Tail_R4Loc56_L3_Gated"] for sd in SEEDS], [pg["Global_R4_FixedM1"] for _ in SEEDS]),
            ("FixCtr56_minus_GlobalR4M1", [p3[sd]["Tail_FixCtr56_L3_Gated"] for sd in SEEDS], [pg["Global_R4_FixedM1"] for _ in SEEDS]),
            ("R4Loc_minus_FixCtr_L3", [p3[sd]["Tail_R4Loc56_L3_Gated"] for sd in SEEDS], [p3[sd]["Tail_FixCtr56_L3_Gated"] for sd in SEEDS]),
            ("L2_PairInv_minus_L1_CE", [p3[sd]["Tail_R4Loc56_L2_Gated"] for sd in SEEDS], [p3[sd]["Tail_R4Loc56_L1_Gated"] for sd in SEEDS]),
            ("L3_CDAN_minus_L2_PairInv", [p3[sd]["Tail_R4Loc56_L3_Gated"] for sd in SEEDS], [p3[sd]["Tail_R4Loc56_L2_Gated"] for sd in SEEDS]),
            ("L3_CDAN_minus_L1_CE", [p3[sd]["Tail_R4Loc56_L3_Gated"] for sd in SEEDS], [p3[sd]["Tail_R4Loc56_L1_Gated"] for sd in SEEDS]),
            ("GatedTail_minus_StaticTail_L3", [p3[sd]["Tail_R4Loc56_L3_Gated"] for sd in SEEDS], [p3[sd]["Tail_R4Loc56_L3_Static"] for sd in SEEDS]),
            ("SoloLocal_R4Loc_minus_FixCtr", [p3[sd]["Solo_R4Loc56_L3"] for sd in SEEDS], [p3[sd]["Solo_FixCtr56_L3"] for sd in SEEDS]),
            ("SoloLocal_L2_minus_L1", [p3[sd]["Solo_R4Loc56_L2"] for sd in SEEDS], [p3[sd]["Solo_R4Loc56_L1"] for sd in SEEDS]),
            ("SoloLocal_L3_minus_L2", [p3[sd]["Solo_R4Loc56_L3"] for sd in SEEDS], [p3[sd]["Solo_R4Loc56_L2"] for sd in SEEDS]),
        ]
        print(f"\n  3-Seed Paired Contrasts ({title}, Acq-Grouped 95% CI):", flush=True)
        for ci, (cn, la, lb) in enumerate(c_specs):
            cr = s3a.paired_3seed_scene_contrast(la, lb, scene_packs, BASE_SEED + 900 + ci)
            res["contrasts_3seed"][cn] = cr
            ps_str = ", ".join(f"{x*100:+.2f}" for x in cr["per_seed_mean3_diffs"])
            print(
                f"    {cn:32s}: {cr['mean_3scene_diff']*100:+6.2f}pp [{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] "
                f"(seeds: {ps_str}) | F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
                flush=True,
            )
        return res

    res_77k = score_stage5_suite(full_scenes, preds_glob, preds_3s, "FULL 77,791 REAL TARGET CHIPS (Stage 5 Full 3-Stage)")

    sub12_scenes = {sc: {k: full_scenes[sc][k][subset_12k_idx[sc]] for k in ("lbls", "acqs", "pols", "deps", "cnames")} for sc in ("factory", "urban", "woodland")}
    pg_12 = {ak: {sc: preds_glob[ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in global_anchors}
    p3_12 = {sd: {ak: {sc: preds_3s[sd][ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in arm_3s_keys} for sd in SEEDS}
    res_12k = score_stage5_suite(sub12_scenes, pg_12, p3_12, "EXACT 12,047 R4 PARITY SUBSET (Stage 5 Full 3-Stage)")

    # Reviewer's #1 Diagnostic: Rescue vs Harm stratified by Local M1 Visibility Terciles!
    print("\n--- Rescue vs Harm Breakdown by Local M1 Visibility Terciles (Full 77,791 Chips) ---", flush=True)
    rh_res = {}
    for tk in ("Tail_FixCtr56_L3_Gated", "Tail_R4Loc56_L1_Gated", "Tail_R4Loc56_L2_Gated", "Tail_R4Loc56_L3_Static", "Tail_R4Loc56_L3_Gated"):
        rh_res[tk] = rescue_vs_harm_by_visibility(
            preds_glob["Global_R4_FixedM1"],
            [preds_3s[sd][tk] for sd in SEEDS],
            rloc_r4_by_scene,
            full_scenes,
        )
        ov = rh_res[tk]["overall"]
        t_cl = rh_res[tk]["by_visibility_tercile"]["clear_low_risk"]
        t_md = rh_res[tk]["by_visibility_tercile"]["moderate_risk"]
        t_hi = rh_res[tk]["by_visibility_tercile"]["corrupted_high_risk"]
        print(
            f"  {tk:26s} | Overall: +{ov['mean3_rescue_pp']:.2f} / -{ov['mean3_harm_pp']:.2f} (Net {ov['mean3_net_pp']:+.2f}pp, R/H={ov['mean3_rescue_to_harm_ratio']:.2f}) | "
            f"Clear={t_cl['mean3_net_pp']:+.2f}pp (H={t_cl['mean3_harm_pp']:.2f}) | "
            f"Mod={t_md['mean3_net_pp']:+.2f}pp (H={t_md['mean3_harm_pp']:.2f}) | "
            f"Corrupt={t_hi['mean3_net_pp']:+.2f}pp (H={t_hi['mean3_harm_pp']:.2f})",
            flush=True,
        )

    # Anti-Shortcut Background-Graying Audit (3,600 chips: 1,200/scene)
    print("\n--- Anti-Shortcut Background-Graying Audit (3,600 Chips) ---", flush=True)
    sub36 = {sc: s2b.stratified_subset_indices(full_scenes[sc], 1200, BASE_SEED + 1500 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}
    bg_gray = {ak: {"full": [], "box": [], "bg": []} for ak in ("Global_R4_FixedM1", "Solo_R4Loc56_L3", "Tail_R4Loc56_L3_Gated")}
    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        idx = sub36[sc]
        imgs_s = full_scenes[sc]["imgs"][idx]
        boxes_s = full_scenes[sc]["boxes"][idx]
        lbls_s = full_scenes[sc]["lbls"][idx]
        N = len(idx)
        z0 = np.zeros(N, dtype=np.int64)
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

        bg_gray["Global_R4_FixedM1"]["full"].append(float((preds_glob["Global_R4_FixedM1"][sc][idx] == lbls_s).mean()))
        bg_gray["Solo_R4Loc56_L3"]["full"].append(float(np.mean([(preds_3s[sd]["Solo_R4Loc56_L3"][sc][idx] == lbls_s).mean() for sd in SEEDS])))
        bg_gray["Tail_R4Loc56_L3_Gated"]["full"].append(float(np.mean([(preds_3s[sd]["Tail_R4Loc56_L3_Gated"][sc][idx] == lbls_s).mean() for sd in SEEDS])))

        for mk, arr_m in [("box", bo), ("bg", bg)]:
            A24_m, _, pre10_m = s4a.run_lean_r4_pass1(r4_enc, arr_m, bp_mask_224, sorted_to_tid, device, cache_block=R4_ATTN_START)
            px_m, py_m, _, _ = s4a.attn_to_peak_shift(A24_m)
            bx_m = peaks_to_boxes56(px_m, py_m)
            cm_m = compute_m1_fixed_maps_full(arr_m, m1_bank, device, BASE_SEED + 1900 + sc_i)
            dp_m = s4a.project_and_center_rev_maps(cm_m["Ea_rev"], z0, z0)
            L_gm, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10_m, R4_ATTN_START, dp_m, R4_ATTN_START, R4_A_REV_ATTN, R4_A_REV_POOL, sorted_to_tid, device)
            del pre10_m
            bg_gray["Global_R4_FixedM1"][mk].append(float((L_gm.argmax(1) == lbls_s).mean()))
            s_solo, s_tail = [], []
            for sd in SEEDS:
                ml = local_models[sd]["L3_PairInv_CDAN"].to(device)
                lg_l, rl_l = eval_local_logits_and_rloc(ml, arr_m, bx_m, cm_m["m1_2ch"], bp_mask_56, device)
                ml.cpu()
                s_solo.append(float((lg_l.argmax(1) == lbls_s).mean()))
                s_tail.append(float((fuse_tail_logits(L_gm, lg_l, rl_l, alpha_gated_star, gamma_gated_star).argmax(1) == lbls_s).mean()))
            bg_gray["Solo_R4Loc56_L3"][mk].append(float(np.mean(s_solo)))
            bg_gray["Tail_R4Loc56_L3_Gated"][mk].append(float(np.mean(s_tail)))
        torch.cuda.empty_cache()

    bg_gray_summary = {
        ak: {
            "full_mean_3scene": round(float(np.mean(v["full"])), 6),
            "box_only_mean_3scene": round(float(np.mean(v["box"])), 6),
            "bg_only_mean_3scene": round(float(np.mean(v["bg"])), 6),
        }
        for ak, v in bg_gray.items()
    }
    for ak, v in bg_gray_summary.items():
        print(f"  [Bg-Gray 3-Seed] {ak:24s}: Full={v['full_mean_3scene']*100:.2f}% | Box-Only={v['box_only_mean_3scene']*100:.2f}% | Bg-Only={v['bg_only_mean_3scene']*100:.2f}%", flush=True)

    # Save final JSON + 4-panel publication figure
    report = {
        "meta": {
            "stage": "Stage 5 — Complete 3-Stage Architecture (R4 Head -> Risk-Aware & CDAN Local Middle -> Reliability-Gated Tail)",
            "evaluation_status_label": "Frozen Re-Evaluation on Previously Evaluated EOC_scene Target Benchmark (all 9 local models + Tail gate frozen at target_reads==0; zero target training or tuning)",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "r4_checkpoint_sha256": r4_sha,
            "pre_target_freeze_manifest_sha256": pre_man_sha,
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "crop_size": CROP_SIZE,
            "locked_tail_params": pre_target_man["locked_tail_params"],
            "source_access_pre_target": source_access_pre_target,
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
        "phase0_unit_tests": unit_res,
        "step1_pure_source_oracle_ceiling": step1_res,
        "phase3_pure_source_master_test": src_test_summary,
        "phase3_per_seed_training": {str(m["seed"]): {"init_digest": m["init_digest"], "checkpoint_hashes": m["checkpoint_hashes"], "training_summary": m["training_summary"]} for m in seed_manifests},
        "step2_step3_target_full_77791": res_77k,
        "step2_step3_target_subset_12047": res_12k,
        "rescue_vs_harm_77791": rh_res,
        "anti_shortcut_bg_graying_3600": bg_gray_summary,
    }

    rep_p = OUT_DIR / "stage5_full_3stage_hmt_report.json"
    d.save_json(rep_p, report)
    fig_p = OUT_DIR / "fig_stage5_full_3stage_hmt.png"
    make_stage5_figure(report, fig_p)

    print("\n" + "=" * 78)
    print(f"STAGE 5 COMPLETE in {(time.time()-t_start)/60:.1f} min! Report -> {rep_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
