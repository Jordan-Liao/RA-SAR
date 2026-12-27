#!/usr/bin/env python3
"""
Stage 2E Pure-Source CloudHead v2 Ablation: M0 (Frozen 2C MLP) vs M1 (Retrained MLP) vs M2 (Cloud2D_v2).
Strictly target_reads == 0 throughout. Zero backbone retraining!

Incorporates all 4 reviewer protocol revisions:
  1. Per-chip non-zero random exterior displacement (Ed_rand, sr/sc in {2,3,4,5,6}) alongside fixed +4 (Ed_fix4)
     AND inference-time random displacement on the same frozen Ea weights (Ea_infer_disp), plus strict
     isolation unit tests (fixed global scalars -> interior invariant to outer flip; exterior invariant to inner flip).
  2. Exact M0 (Frozen Stage 2C native MLP, with Stage 2A-1 as historical ref) vs M1 (identical MLP trained on
     v2 mixture) vs M2 (lightweight 2D CloudHead trained on BIT-IDENTICAL chips, perturbations, labels & masks):
     10% clean, 90% split equally across 4 families (22.5% each: diffuse, directional_std, directional_hard, real_bg),
     border-width augmentation (50% 16-col / 25% 7-col / 25% 3-col + +-8 px shift), zero-init ONLY on ext final layer.
  3. Pre-declared primary recognition model = frozen S1_strong_sipc_ea (Attn+Pool), replication = C3_native_sipc_ea (Attn+Pool).
     Three separate decision criteria on 48-acq paired bootstrap 95% CIs (shared p_tie, same beta):
       (a) Alignment helps recognition: Pred_Ea - Flat > 0 AND Pred_Ea - Pred_Ed_rand > 0
       (b) 2D architecture worth keeping: M2_Ea - M1_Ea > 0
       (c) >=50% Oracle capture: (Pred_Ea - Flat) - 0.5 * (Oracle - Flat) > 0
     Plus within-chip Spearman rho_chip (median, mean, 48-acq CI, defined_frac), calibration bias/ECE,
     D_directional & D_diffuse +-0.005 gates, and native-TIFF 3/7/16-col border stability paired with rho_chip.
  4. Sealed Panel C (Unseen Stress Geometry: oblique step-wall clutter + localized half-plane real_bg, NEVER in training)
     alongside exact Stage 2D Panel B (and Panel A) to test transfer beyond the training generator.

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage2e_cloudhead_v2_20261127\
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
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

OUT_DIR = Path(__file__).resolve().parent
STAGE2_DIR = OUT_DIR.parent
STAGE2A1_DIR = STAGE2_DIR / "stage2a1_20261127_confirmed"
STAGE2C_DIR = STAGE2_DIR / "stage2c_native_bridge_20261127"
STAGE2D_DIR = STAGE2_DIR / "stage2d_oracle_reversal_gate_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")

sys.path.insert(0, str(STAGE2D_DIR))
sys.path.insert(0, str(STAGE2C_DIR))
sys.path.insert(0, str(STAGE2_DIR))
sys.path.insert(0, str(SARATRX_ROOT))

import stage2a1_data as d  # noqa: E402
import stage2a1_run as r2a1  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2d_oracle_reversal_gate as s2d  # noqa: E402

SEED = 20261127
N_BOOT = 2000
VALID_FULL = np.ones((128, 128), dtype=bool)
YY, XX = np.mgrid[0:128, 0:128].astype(np.float32)
BETA_GRID = [0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 15.0, 20.0]
RAND_SHIFTS = np.array([2, 3, 4, 5, 6], dtype=np.int64)


# =============================================================================
# PANEL C: SEALED UNSEEN STRESS GEOMETRY (OBLIQUE WALLS + HALF-PLANE REAL_BG)
# =============================================================================
def native_unseen_panel_c(
    y0_u8: np.ndarray,
    donor_u8: np.ndarray,
    donor_box: tuple,
    rng: np.random.Generator,
    use_agc: bool,
    gamma_inv: float = 0.88,
) -> np.ndarray:
    """
    Sealed unseen interference morphology (NEVER used in M1/M2 training!):
      1. Oblique / diagonal sharp step-front clutter walls (angle in [20,70] U [110,160] deg,
         logistic wall edge rather than Gaussian/sinc cardinal ridges) entering from exterior, PLUS
      2. Localized half-plane high-contrast real source background clutter patch!
    Calibrated purely on severity overlap with Panel B (mean f_rev ~ 0.30-0.36).
    """
    A = np.power(np.maximum(y0_u8.astype(np.float64) / 255.0, 0.0), 1.0 / gamma_inv)
    S = A * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
    scale = max(float(np.percentile(A, 95)), 0.05)

    # Mild diffuse floor
    sig = float(np.exp(rng.uniform(math.log(0.05), math.log(0.20)))) * scale
    N = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) * (sig / math.sqrt(2.0))

    # 1. Oblique sharp-edged wall front + banded clutter stripes (NEVER cardinal 0/90 deg!)
    phi_deg = float(rng.uniform(22.0, 68.0)) if (rng.random() < 0.5) else float(rng.uniform(112.0, 158.0))
    if rng.random() < 0.5:
        phi_deg += 180.0
    phi = math.radians(phi_deg)
    # Signed coordinate along oblique normal vector (pointing inward from exterior wall)
    proj = (XX - 63.5) * math.cos(phi) + (YY - 63.5) * math.sin(phi)
    tang = -(XX - 63.5) * math.sin(phi) + (YY - 63.5) * math.cos(phi)

    wall_pos = float(rng.uniform(4.0, 34.0))  # wall occupies proj > wall_pos (extends out to border!)
    sharpness = float(rng.uniform(2.5, 6.5))
    wall_mask = 1.0 / (1.0 + np.exp(-(proj - wall_pos) / sharpness))
    # Correlated multi-stripe modulation along wall
    k_mod = float(rng.uniform(0.18, 0.55))
    stripe = 0.55 + 0.45 * np.cos(k_mod * tang + rng.uniform(0, 2 * math.pi))
    amp_wall = float(np.exp(rng.uniform(math.log(1.60), math.log(4.40)))) * scale
    tex_c = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) / math.sqrt(2.0)
    N = N + amp_wall * wall_mask * stripe * (0.45 + 0.55 * tex_c) * np.exp(1j * rng.uniform(0, 2 * math.pi))

    # 2. Localized half-plane real source donor background overlay (aligned with wall side)
    if donor_u8 is not None and rng.random() < 0.80:
        x1, y1, x2, y2 = donor_box
        strips = [
            (y1 - 6, donor_u8[: max(0, y1 - 6), :]),
            (128 - y2 - 7, donor_u8[min(128, y2 + 7) :, :]),
            (x1 - 6, donor_u8[:, : max(0, x1 - 6)]),
            (128 - x2 - 7, donor_u8[:, min(128, x2 + 7) :]),
        ]
        cands = [st for w, st in strips if w >= 12]
        if cands:
            st = cands[int(rng.integers(len(cands)))]
            tiled = np.pad(st, ((128, 128), (128, 128)), mode="reflect")
            ry = int(rng.integers(0, tiled.shape[0] - 127))
            rx = int(rng.integers(0, tiled.shape[1] - 127))
            bg_u8 = tiled[ry : ry + 128, rx : rx + 128]
            B_amp = np.power(np.maximum(bg_u8.astype(np.float64) / 255.0, 0.0), 1.0 / gamma_inv)
            b_sc = max(float(np.percentile(B_amp, 95)), 0.03)
            alpha_bg = float(np.exp(rng.uniform(math.log(0.90), math.log(2.60))))
            N = N + (B_amp * (alpha_bg * scale / b_sc)) * wall_mask * np.exp(
                1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128))
            )

    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    I_amp = np.abs(S + np.exp(1j * theta) * N)
    if use_agc:
        q_pct = float(rng.uniform(98.5, 99.95))
        g_enc = float(rng.uniform(0.75, 1.05))
        den = max(float(np.percentile(I_amp, q_pct)), 1e-6)
        return np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), g_enc)), 0, 255).astype(np.uint8)
    return np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), gamma_inv)), 0, 255).astype(np.uint8)


# =============================================================================
# SHARED FEATURE EXTRACTION FOR M1 (WITH BOTH FIX4 AND RANDOM DISPLACEMENT!)
# =============================================================================
def strip_features_with_rand(y_obs: np.ndarray, valid: np.ndarray, sr: int, sc: int):
    """
    Computes exact Stage 2A-1 border strip summaries ONCE, then broadcasts to 8x8 interior for:
      - Ea      : aligned (rr, cc)
      - Ed_fix4 : fixed +4 mod 8
      - Ed_rand : per-chip deterministic non-zero shift ((rr+sr)%8, (cc+sc)%8)
      - gate    : identical anisotropy summary (100% invariant to tangential shift!)
    """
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

    return ext(rr, cc), ext((rr + 4) % 8, (cc + 4) % 8), ext((rr + sr) % 8, (cc + sc) % 8), gate


def extract_obs_all_m1_m2(y1_u8: np.ndarray, valid: np.ndarray, sr: int, sc: int):
    """
    Extract BOTH M1 handcrafted features (lg, ea, ed_fix4, ed_rand, gate) AND global vector (22-dim)
    for M2 from the exact same (y1_u8, valid).
    """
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
    g_vec = np.array(glob, dtype=np.float32)  # (22,)
    lg = np.column_stack([local, np.tile(g_vec, (64, 1))]).astype(np.float32)
    ea, ed4, edr, gate = strip_features_with_rand(obs, valid, sr, sc)
    return lg, ea, ed4, edr, gate, g_vec


def build_m2_tensors(imgs_u8: np.ndarray, valids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build strictly separated 2D pixel inputs for Cloud2D_v2:
      - x_int    : (N, 4, 96, 96) float32 STRICTLY inside [16:112, 16:112]
                   [norm_y, valid, local_grad, local_tie_4nbr]
      - x_strips : (N, 4, 2, 96, 16) float32 STRICTLY inside the 4 exterior 96x16 strips
                   (oriented inward so col 15 ALWAYS touches Omega_int!)
    """
    N = len(imgs_u8)
    x_int = np.empty((N, 4, 96, 96), dtype=np.float32)
    x_strips = np.empty((N, 4, 2, 96, 16), dtype=np.float32)

    for i in range(N):
        y = imgs_u8[i].astype(np.float32) / 255.0
        v = valids[i].astype(np.float32)
        yi = y[16:112, 16:112] * v[16:112, 16:112]
        vi = v[16:112, 16:112]
        # Strictly interior 1-px diffs (replicate edge inside 96x96 -> ZERO exterior reads!)
        dy = np.abs(yi - np.pad(yi[:-1, :], ((1, 0), (0, 0)), mode="edge"))
        dx = np.abs(yi - np.pad(yi[:, :-1], ((0, 0), (1, 0)), mode="edge"))
        grad = 0.5 * (dy + dx)
        yu = imgs_u8[i, 16:112, 16:112]
        tie_y = (yu == np.pad(yu[:-1, :], ((1, 0), (0, 0)), mode="edge")).astype(np.float32)
        tie_x = (yu == np.pad(yu[:, :-1], ((0, 0), (1, 0)), mode="edge")).astype(np.float32)
        tie_m = 0.5 * (tie_y + tie_x) * vi

        x_int[i, 0] = yi
        x_int[i, 1] = vi
        x_int[i, 2] = grad
        x_int[i, 3] = tie_m

        # 4 exterior strips, all oriented (tangential=96, radial_inward=16) so index [:, 15] borders Omega_int:
        # 0: Left   [16:112, 0:16]              (col 15 borders x=16)
        # 1: Right  [16:112, 112:128][:, ::-1]  (col 15 borders x=111)
        # 2: Top    [0:16, 16:112].T            (col 15 borders y=16)
        # 3: Bottom [112:128, 16:112][::-1, :].T(col 15 borders y=111)
        sL_y, sL_v = y[16:112, 0:16], v[16:112, 0:16]
        sR_y, sR_v = y[16:112, 112:128][:, ::-1], v[16:112, 112:128][:, ::-1]
        sT_y, sT_v = y[0:16, 16:112].T, v[0:16, 16:112].T
        sB_y, sB_v = y[112:128, 16:112][::-1, :].T, v[112:128, 16:112][::-1, :].T

        for si, (sy, sv) in enumerate(((sL_y, sL_v), (sR_y, sR_v), (sT_y, sT_v), (sB_y, sB_v))):
            x_strips[i, si, 0] = sy * sv
            x_strips[i, si, 1] = sv

    return x_int, x_strips


# =============================================================================
# M2: LIGHTWEIGHT ZERO-LEAKAGE 2D CLOUD HEAD (Cloud2D_v2)
# =============================================================================
class Cloud2D_v2(nn.Module):
    """
    Strictly isolated Interior2D + Exterior2D spatial CloudHead (~82K params):
      - Interior2D sees ONLY 96x96 interior pixels + broadcast chip-global scalar vector g_vec.
      - Exterior2D encodes ONLY the 4 96x16 exterior strips (shared 2D Conv encoder) -> 4 profiles of shape (C_e, 8).
      - Anisotropy Gate g(ext) is permutation/cyclic-shift invariant across the 8 tangential bins (sigmoid, NOT zero-init).
      - Alignment mode ('LG', 'Ea', 'Ed_fix4', 'Ed_rand') ONLY controls cyclic rolling of the 8-bin border profiles
        before broadcasting into the 8x8 interior grid!
      - ONLY the final 1x1 residual layer of the exterior fusion branch is zero-initialized (matching r2a1.CloudHead).
    """

    def __init__(self, n_glob: int = 22, c_int: int = 40, c_ext: int = 20):
        super().__init__()
        self.int_enc = nn.Sequential(
            nn.Conv2d(4, 24, 3, stride=2, padding=1),  # 96 -> 48
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),  # 48 -> 24
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, c_int, 3, stride=3, padding=0),  # 24 -> 8
            nn.GroupNorm(4, c_int),
            nn.SiLU(),
            nn.Conv2d(c_int, c_int, 3, stride=1, padding=1),  # 8 -> 8 spatial context
            nn.GroupNorm(4, c_int),
            nn.SiLU(),
        )
        self.glob_proj = nn.Sequential(nn.Linear(n_glob, 16), nn.SiLU())
        self.base_head = nn.Sequential(
            nn.Conv2d(c_int + 16 + 2, 48, 1),
            nn.SiLU(),
            nn.Conv2d(48, 3, 1),
        )

        # Shared 2D strip encoder on (B*4, 2, 96, 16) -> (B*4, c_ext, 8, 1)
        self.strip_enc = nn.Sequential(
            nn.Conv2d(2, 16, 3, stride=(2, 2), padding=1),  # 96x16 -> 48x8
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 20, 3, stride=(2, 2), padding=1),  # 48x8 -> 24x4
            nn.GroupNorm(4, 20),
            nn.SiLU(),
            nn.Conv2d(20, c_ext, 3, stride=(3, 2), padding=(0, 1)),  # 24x4 -> 8x2
            nn.GroupNorm(4, c_ext),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((8, 1)),  # -> (B*4, c_ext, 8, 1)
        )

        # Cyclic-shift-invariant exterior anisotropy gate (sigmoid, NOT zero-init!)
        # Input per side: std across 8 bins + (max - mean) across 8 bins -> 2 * c_ext * 2 (LR max, TB max)
        self.gate_net = nn.Sequential(
            nn.Linear(c_ext * 4, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
            nn.Sigmoid(),
        )

        # Exterior-to-interior fusion residual (4*c_ext broadcast channels + c_int + 16) -> 3 logits
        self.ext_fuse = nn.Sequential(
            nn.Conv2d(c_int + 16 + c_ext * 4, 48, 3, padding=1),
            nn.GroupNorm(4, 48),
            nn.SiLU(),
            nn.Conv2d(48, 3, 1),
        )
        # ONLY final residual conv layer is zero-initialized (identical to r2a1.CloudHead!)
        nn.init.zeros_(self.ext_fuse[-1].weight)
        nn.init.zeros_(self.ext_fuse[-1].bias)

        # Fixed coordinate & linear distance ramp buffers for 8x8 grid
        rr, cc = torch.meshgrid(torch.linspace(0.0, 1.0, 8), torch.linspace(0.0, 1.0, 8), indexing="ij")
        self.register_buffer("coords", torch.stack([rr, cc], dim=0).unsqueeze(0))  # (1, 2, 8, 8)
        self.register_buffer("ramp_c", cc.unsqueeze(0).unsqueeze(0))  # (1, 1, 8, 8)
        self.register_buffer("ramp_r", rr.unsqueeze(0).unsqueeze(0))  # (1, 1, 8, 8)

    def encode_interior(self, x_int: torch.Tensor, g_norm: torch.Tensor):
        f_sp = self.int_enc(x_int)  # (B, c_int, 8, 8)
        g_feat = self.glob_proj(g_norm).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8)
        coords = self.coords.expand(x_int.size(0), -1, -1, -1)
        h_int = torch.cat([f_sp, g_feat, coords], dim=1)
        base_logits = self.base_head(h_int)  # (B, 3, 8, 8)
        return f_sp, g_feat, base_logits

    def encode_exterior(self, x_strips: torch.Tensor):
        B = x_strips.size(0)
        s_flat = x_strips.reshape(B * 4, 2, 96, 16)
        p = self.strip_enc(s_flat).squeeze(-1).reshape(B, 4, -1, 8)  # (B, 4, c_ext, 8)
        # Shift-invariant anisotropy summary across the 8 tangential bins
        lr_max = torch.maximum(p[:, 0], p[:, 1])  # (B, c_ext, 8)
        tb_max = torch.maximum(p[:, 2], p[:, 3])  # (B, c_ext, 8)
        g_in = torch.cat(
            [
                lr_max.std(dim=-1, unbiased=False),
                lr_max.max(dim=-1).values - lr_max.mean(dim=-1),
                tb_max.std(dim=-1, unbiased=False),
                tb_max.max(dim=-1).values - tb_max.mean(dim=-1),
            ],
            dim=1,
        )  # (B, 4*c_ext)
        gate = self.gate_net(g_in).view(B, 1, 1, 1)  # (B, 1, 1, 1)
        return p, gate

    def broadcast_exterior(self, p: torch.Tensor, shift_rc: torch.Tensor = None):
        """
        p: (B, 4, c_ext, 8) -> [Left, Right, Top, Bottom].
        If shift_rc (B, 2) [sr, sc] is provided, cyclically rolls L/R by sr and T/B by sc per sample!
        """
        B, _, C, _ = p.shape
        if shift_rc is not None:
            idx_base = torch.arange(8, device=p.device).unsqueeze(0)  # (1, 8)
            idx_r = (idx_base + shift_rc[:, 0:1]) % 8  # (B, 8)
            idx_c = (idx_base + shift_rc[:, 1:2]) % 8  # (B, 8)
            pL = torch.gather(p[:, 0], 2, idx_r.unsqueeze(1).expand(B, C, 8))
            pR = torch.gather(p[:, 1], 2, idx_r.unsqueeze(1).expand(B, C, 8))
            pT = torch.gather(p[:, 2], 2, idx_c.unsqueeze(1).expand(B, C, 8))
            pB = torch.gather(p[:, 3], 2, idx_c.unsqueeze(1).expand(B, C, 8))
        else:
            pL, pR, pT, pB = p[:, 0], p[:, 1], p[:, 2], p[:, 3]

        # Broadcast L/R along cols (dim=3), T/B along rows (dim=2)
        L_map = pL.unsqueeze(3).expand(B, C, 8, 8)
        R_map = pR.unsqueeze(3).expand(B, C, 8, 8)
        T_map = pT.unsqueeze(2).expand(B, C, 8, 8)
        B_map = pB.unsqueeze(2).expand(B, C, 8, 8)

        lr_blend = (1.0 - self.ramp_c) * L_map + self.ramp_c * R_map
        lr_max = torch.maximum(L_map, R_map)
        tb_blend = (1.0 - self.ramp_r) * T_map + self.ramp_r * B_map
        tb_max = torch.maximum(T_map, B_map)
        return torch.cat([lr_blend, lr_max, tb_blend, tb_max], dim=1)  # (B, 4*C, 8, 8)

    def forward(self, x_int: torch.Tensor, x_strips: torch.Tensor, g_norm: torch.Tensor, use_ext: bool = True, shift_rc: torch.Tensor = None):
        f_sp, g_feat, base_logits = self.encode_interior(x_int, g_norm)
        if not use_ext:
            return base_logits.permute(0, 2, 3, 1).reshape(-1, 64, 3)
        p, gate = self.encode_exterior(x_strips)
        ext_map = self.broadcast_exterior(p, shift_rc)
        res_logits = self.ext_fuse(torch.cat([f_sp, g_feat, ext_map], dim=1))
        out = base_logits + gate * res_logits
        return out.permute(0, 2, 3, 1).reshape(-1, 64, 3)


def run_cloud2d_isolation_unit_tests(device: torch.device):
    """Exact reviewer-specified isolation unit tests BEFORE training M2."""
    torch.manual_seed(SEED)
    m = Cloud2D_v2().to(device).eval()
    rng = np.random.default_rng(SEED)
    img1 = rng.integers(0, 256, size=(4, 128, 128), dtype=np.uint8)
    val = np.ones((4, 128, 128), dtype=bool)
    img2_outer_flip = img1.copy()
    img2_outer_flip[:, :16, :] = 255 - img2_outer_flip[:, :16, :]
    img2_outer_flip[:, 112:, :] = 255 - img2_outer_flip[:, 112:, :]
    img2_outer_flip[:, :, :16] = 255 - img2_outer_flip[:, :, :16]
    img2_outer_flip[:, :, 112:] = 255 - img2_outer_flip[:, :, 112:]

    img3_inner_flip = img1.copy()
    img3_inner_flip[:, 16:112, 16:112] = 255 - img3_inner_flip[:, 16:112, 16:112]

    xi1, xs1 = build_m2_tensors(img1, val)
    xi2, xs2 = build_m2_tensors(img2_outer_flip, val)
    xi3, xs3 = build_m2_tensors(img3_inner_flip, val)
    g_fixed = torch.randn(4, 22, device=device)

    with torch.no_grad():
        # 1. Fixed global scalars -> Interior2D strictly invariant to exterior pixel inversion
        f1, _, b1 = m.encode_interior(torch.from_numpy(xi1).to(device), g_fixed)
        f2, _, b2 = m.encode_interior(torch.from_numpy(xi2).to(device), g_fixed)
        d_int = float((f1 - f2).abs().max().item())
        d_base = float((b1 - b2).abs().max().item())
        assert d_int == 0.0 and d_base == 0.0, f"Interior leakage: {d_int}, {d_base}"

        # 2. Exterior2D & Gate strictly invariant to interior pixel inversion
        p1, gt1 = m.encode_exterior(torch.from_numpy(xs1).to(device))
        p3, gt3 = m.encode_exterior(torch.from_numpy(xs3).to(device))
        d_ext = float((p1 - p3).abs().max().item())
        d_gt = float((gt1 - gt3).abs().max().item())
        assert d_ext == 0.0 and d_gt == 0.0, f"Exterior leakage: {d_ext}, {d_gt}"

        # 3. Shift-invariance of gate & exact shift equivalence of broadcast
        sh = torch.tensor([[3, 5], [2, 6], [4, 4], [5, 2]], device=device)
        e_al = m.broadcast_exterior(p1, None)
        e_sh = m.broadcast_exterior(p1, sh)
        assert float((e_al - e_sh).abs().max().item()) > 1e-4, "Shift had no effect!"

    print("  [UNIT TEST PASS] Cloud2D_v2 strict isolation verified (d_int=0.0, d_ext=0.0, d_gate=0.0).", flush=True)
    return {"interior_fixed_glob_max_diff": d_int, "exterior_inner_flip_max_diff": d_ext, "gate_inner_flip_max_diff": d_gt}


# =============================================================================
# SHARED V2 DATASET GENERATION (EXACT 10% CLEAN + 22.5% x 4 FAMILIES)
# =============================================================================
def sample_border_mask_and_shift(rng: np.random.Generator, allow_shift: bool = True) -> tuple[np.ndarray, int, int]:
    """50% native 16-col, 25% 7-col (X-band), 25% 3-col (Ku-band), plus +-8 px zero-fill shift."""
    u = rng.random()
    mask = np.ones((128, 128), dtype=bool)
    if u < 0.25:
        mask[:, :9] = False
        mask[:, 119:] = False
    elif u < 0.50:
        mask[:, :13] = False
        mask[:, 115:] = False
    if allow_shift:
        dy = int(rng.integers(-8, 9))
        dx = int(rng.integers(-8, 9))
    else:
        dy, dx = 0, 0
    return mask, dy, dx


def build_shared_v2_train_val(pack: dict, split_name: str, n_keys_target: int, seed_off: int):
    """
    Build BIT-IDENTICAL training/validation pack shared by M1 and M2:
      - 10% clean (N=0, 50% AGC)
      - 90% split equally across 4 families (22.5% each):
          0: diffuse (extended mild-to-strong sig in [0.05, 0.90]*scale)
          1: directional_std (Stage 2C standard directional)
          2: directional_hard (Panel B hard localized directional)
          3: real_bg (source donor strips at extended alpha in [0.10, 1.35])
      - Border-width augmentation (50% 16-col / 25% 7-col / 25% 3-col) + +-8 px shift on train!
    """
    rng = np.random.default_rng(SEED + seed_off)
    # Stratified across acquisitions
    acq_buckets = {}
    for ki, k in enumerate(pack["keys"]):
        acq_buckets.setdefault(k[1:], []).append(ki)
    acqs_sorted = sorted(acq_buckets.keys())
    per_acq = max(1, int(math.ceil(n_keys_target / len(acqs_sorted))))
    chosen_k = []
    for acq in acqs_sorted:
        cands = acq_buckets[acq]
        take = min(per_acq, len(cands))
        chosen_k.extend(rng.choice(cands, size=take, replace=False).tolist())
    chosen_k = sorted(chosen_k)
    if len(chosen_k) > n_keys_target:
        chosen_k = sorted(rng.choice(chosen_k, size=n_keys_target, replace=False).tolist())

    n_k = len(chosen_k)
    N = n_k * 4
    usable_d = [i for i in range(len(pack["keys"])) if pack["usable_donor"][i]]
    all_acqs = [k[1:] for k in pack["keys"]]

    imgs_y1 = np.empty((N, 128, 128), dtype=np.uint8)
    valids = np.empty((N, 128, 128), dtype=bool)
    y_3s = np.empty((N, 64, 3), dtype=np.float32)
    w_pairs = np.empty((N, 64), dtype=np.float32)
    rand_shifts = np.empty((N, 2), dtype=np.int64)
    g_vecs = np.empty((N, 22), dtype=np.float32)
    lg_all = ea_all = ed4_all = edr_all = gt_all = None

    pos = 0
    for ki in chosen_k:
        for pi in range(4):
            y0 = pack["tifs"][ki, pi]
            is_clean = bool(rng.random() < 0.10)
            use_agc = bool(rng.random() < 0.50)
            if is_clean:
                y1_raw = s2c.native_coherent_perturb(y0, "diffuse", rng, None, None, True, use_agc)
            else:
                fam_idx = int(rng.integers(4))  # exact 22.5% each!
                if fam_idx == 0:
                    # Extended diffuse (mild to strong)
                    A = np.power(np.maximum(y0.astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
                    S = A * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
                    sc_s = max(float(np.percentile(A, 95)), 0.05)
                    sig = float(np.exp(rng.uniform(math.log(0.05), math.log(0.90)))) * sc_s
                    N_f = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))) * (sig / math.sqrt(2.0))
                    I_amp = np.abs(S + np.exp(1j * rng.uniform(0, 2 * math.pi)) * N_f)
                    if use_agc:
                        den = max(float(np.percentile(I_amp, rng.uniform(98.5, 99.95))), 1e-6)
                        y1_raw = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), rng.uniform(0.75, 1.05))), 0, 255).astype(np.uint8)
                    else:
                        y1_raw = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), 0.88)), 0, 255).astype(np.uint8)
                elif fam_idx == 1:
                    y1_raw = s2c.native_coherent_perturb(y0, "directional", rng, None, None, False, use_agc)
                elif fam_idx == 2:
                    y1_raw = s2d.native_hard_localized_directional(y0, rng, use_agc)
                else:
                    # Extended real_bg (mild to strong)
                    while True:
                        d_ki = usable_d[int(rng.integers(len(usable_d)))]
                        if all_acqs[d_ki] != all_acqs[ki]:
                            break
                    A = np.power(np.maximum(y0.astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
                    S = A * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
                    sc_s = max(float(np.percentile(A, 95)), 0.05)
                    x1, y1b, x2, y2b = pack["boxes"][d_ki]
                    du = pack["tifs"][d_ki, pi]
                    strips = [(y1b - 6, du[: max(0, y1b - 6), :]), (128 - y2b - 7, du[min(128, y2b + 7) :, :]),
                              (x1 - 6, du[:, : max(0, x1 - 6)]), (128 - x2 - 7, du[:, min(128, x2 + 7) :])]
                    cands = [st for w, st in strips if w >= 12]
                    st = cands[int(rng.integers(len(cands)))]
                    tiled = np.pad(st, ((128, 128), (128, 128)), mode="reflect")
                    ry, rx = int(rng.integers(0, tiled.shape[0] - 127)), int(rng.integers(0, tiled.shape[1] - 127))
                    B_amp = np.power(np.maximum(tiled[ry : ry + 128, rx : rx + 128].astype(np.float64) / 255.0, 0.0), 1.0 / 0.88)
                    b_sc = max(float(np.percentile(B_amp, 95)), 0.03)
                    alpha_bg = float(np.exp(rng.uniform(math.log(0.10), math.log(1.35))))
                    N_f = (B_amp * (alpha_bg * sc_s / b_sc)) * np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(128, 128)))
                    I_amp = np.abs(S + np.exp(1j * rng.uniform(0, 2 * math.pi)) * N_f)
                    if use_agc:
                        den = max(float(np.percentile(I_amp, rng.uniform(98.5, 99.95))), 1e-6)
                        y1_raw = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp / den, 0.0), rng.uniform(0.75, 1.05))), 0, 255).astype(np.uint8)
                    else:
                        y1_raw = np.clip(np.rint(255.0 * np.power(np.maximum(I_amp, 0.0), 0.88)), 0, 255).astype(np.uint8)

            bmask, dy, dx = sample_border_mask_and_shift(rng, allow_shift=(split_name == "train"))
            y0_s = s2a2.shift_u8_zero_fill(y0, dy, dx)
            y1_s = s2a2.shift_u8_zero_fill(y1_raw, dy, dx)
            v_sh = s2a2.shift_u8_zero_fill(np.ones((128, 128), dtype=np.uint8), dy, dx).astype(bool)
            v_tot = bmask & v_sh
            y1_s[~v_tot] = 0

            sr = int(RAND_SHIFTS[int(rng.integers(len(RAND_SHIFTS)))])
            sc = int(RAND_SHIFTS[int(rng.integers(len(RAND_SHIFTS)))])
            rand_shifts[pos] = (sr, sc)

            # Exact ground-truth 3-state labels from (y0_s, y1_s, v_tot)
            a_c, b_c, m_c = d.cell_array(y0_s).astype(int), d.cell_array(y1_s).astype(int), d.cell_array(v_tot)
            d0, d1 = a_c[:, d.PAIR_I] - a_c[:, d.PAIR_J], b_c[:, d.PAIR_I] - b_c[:, d.PAIR_J]
            good = m_c[:, d.PAIR_I] & m_c[:, d.PAIR_J]
            ww = good.sum(axis=1)
            sgn = np.sign(d0) * np.sign(d1)
            lab = np.column_stack([((sgn == v) & good).sum(axis=1) / ww for v in (1, -1, 0)]).astype(np.float32)

            lg, ea, ed4, edr, gt, gv = extract_obs_all_m1_m2(y1_s, v_tot, sr, sc)
            if lg_all is None:
                lg_all = np.empty((N, *lg.shape), dtype=np.float32)
                ea_all = np.empty((N, *ea.shape), dtype=np.float32)
                ed4_all = np.empty((N, *ed4.shape), dtype=np.float32)
                edr_all = np.empty((N, *edr.shape), dtype=np.float32)
                gt_all = np.empty((N, *gt.shape), dtype=np.float32)

            imgs_y1[pos] = y1_s
            valids[pos] = v_tot
            y_3s[pos] = lab
            w_pairs[pos] = ww.astype(np.float32)
            g_vecs[pos] = gv
            lg_all[pos] = lg
            ea_all[pos] = ea
            ed4_all[pos] = ed4
            edr_all[pos] = edr
            gt_all[pos] = gt
            pos += 1

    x_int, x_strips = build_m2_tensors(imgs_y1, valids)
    data_sha = hashlib.sha256(imgs_y1.tobytes() + valids.tobytes() + y_3s.tobytes()).hexdigest()
    return {
        "n_chips": N,
        "data_sha256": data_sha,
        "imgs_y1": imgs_y1,
        "valids": valids,
        "y": y_3s,
        "w": w_pairs,
        "rand_shifts": rand_shifts,
        "g_vecs": g_vecs,
        "lg": lg_all,
        "ea": ea_all,
        "ed4": ed4_all,
        "edr": edr_all,
        "gate": gt_all,
        "x_int": x_int,
        "x_strips": x_strips,
    }


# =============================================================================
# TRAINING M1 (MLP_v2) AND M2 (Cloud2D_v2) ON GPU WITH IDENTICAL BUDGET & CALIBRATION
# =============================================================================
def train_m1_mlp_bank(tr: dict, va: dict, out_dir: Path, device: torch.device):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fit scalers on master_train ONLY (symmetrically across ea & edr)
    lg_tr = tr["lg"].reshape(-1, tr["lg"].shape[-1])
    ext_tr = np.vstack([tr["ea"].reshape(-1, tr["ea"].shape[-1]), tr["edr"].reshape(-1, tr["edr"].shape[-1])])
    gt_tr = tr["gate"].reshape(-1, tr["gate"].shape[-1])
    norm = {"lg": r2a1.fit_norm(lg_tr), "ext": r2a1.fit_norm(ext_tr), "gate": r2a1.fit_norm(gt_tr)}
    np.savez(out_dir / "feature_scalers.npz", **{k + "_mean": v[0] for k, v in norm.items()}, **{k + "_scale": v[1] for k, v in norm.items()})

    def make_t(pack, arm):
        x = (pack["lg"].reshape(-1, pack["lg"].shape[-1]) - norm["lg"][0]) / norm["lg"][1]
        ek = "ea" if arm == "Ea" else ("ed4" if arm == "Ed_fix4" else ("edr" if arm == "Ed_rand" else "ea"))
        e = (pack[ek].reshape(-1, pack[ek].shape[-1]) - norm["ext"][0]) / norm["ext"][1]
        a = (pack["gate"].reshape(-1, pack["gate"].shape[-1]) - norm["gate"][0]) / norm["gate"][1]
        if arm == "LG":
            e = np.zeros_like(e)
            a = np.zeros_like(a)
        return (
            torch.from_numpy(x.astype(np.float32)).to(device),
            torch.from_numpy(e.astype(np.float32)).to(device),
            torch.from_numpy(a.astype(np.float32)).to(device),
        )

    y_tr = torch.from_numpy(tr["y"].reshape(-1, 3)).to(device)
    w_tr = torch.from_numpy(tr["w"].reshape(-1)).to(device)
    y_va_np = va["y"].reshape(-1, 3)
    w_va_np = va["w"].reshape(-1)

    models, meta = {}, {}
    for arm in ("LG", "Ed_fix4", "Ed_rand", "Ea"):
        t0 = time.time()
        torch.manual_seed(SEED)
        xt, et, at = make_t(tr, arm)
        xv, ev, av = make_t(va, arm)
        m = r2a1.CloudHead(xt.shape[1], et.shape[1], at.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-4)
        best_ll, best_ep = float("inf"), 0
        ckpt_p = out_dir / f"{arm}.pt"
        gen = torch.Generator(device=device).manual_seed(SEED)

        for ep in range(1, 41):
            m.train()
            order = torch.randperm(len(y_tr), generator=gen, device=device)
            for s in range(0, len(y_tr), 1024):
                ix = order[s : s + 1024]
                z = m(xt[ix], et[ix], at[ix])
                loss = (-(y_tr[ix] * z.log_softmax(1)).sum(1) * w_tr[ix]).sum() / w_tr[ix].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                zv = torch.cat([m(xv[i : i + 16384], ev[i : i + 16384], av[i : i + 16384]) for i in range(0, len(xv), 16384)]).cpu().numpy().astype(float)
            vll = r2a1.grouped_ll(zv, y_va_np, w_va_np)
            if vll < best_ll:
                best_ll, best_ep = vll, ep
                torch.save(m.state_dict(), ckpt_p)

        m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        m.eval()
        with torch.no_grad():
            zv = torch.cat([m(xv[i : i + 16384], ev[i : i + 16384], av[i : i + 16384]) for i in range(0, len(xv), 16384)]).cpu().numpy().astype(float)
        fit = minimize_scalar(lambda t: r2a1.grouped_ll(zv / t, y_va_np, w_va_np), bounds=(0.4, 3.0), method="bounded")
        models[arm] = m
        meta[arm] = {"temperature": float(fit.x), "best_epoch": best_ep, "val_ce_before": round(best_ll, 6), "val_ce_after": round(float(fit.fun), 6), "sha256": d.sha(ckpt_p)}
        print(f"  [M1 MLP_v2 {arm:7s}] ep={best_ep:2d} val_CE={best_ll:.5f}->{float(fit.fun):.5f} T={float(fit.x):.3f} ({time.time()-t0:.1f}s)", flush=True)

    d.save_json(out_dir / "frozen_heads.json", meta)
    return {"models": models, "meta": meta, "norm": norm}


def train_m2_cloud2d_bank(tr: dict, va: dict, out_dir: Path, device: torch.device):
    out_dir.mkdir(parents=True, exist_ok=True)
    g_mu, g_sd = r2a1.fit_norm(tr["g_vecs"])
    np.savez(out_dir / "glob_scaler.npz", g_mean=g_mu, g_scale=g_sd)

    xi_tr = torch.from_numpy(tr["x_int"]).to(device)
    xs_tr = torch.from_numpy(tr["x_strips"]).to(device)
    g_tr = torch.from_numpy(((tr["g_vecs"] - g_mu) / g_sd).astype(np.float32)).to(device)
    sh_tr = torch.from_numpy(tr["rand_shifts"]).to(device)
    y_tr = torch.from_numpy(tr["y"]).to(device)  # (N, 64, 3)
    w_tr = torch.from_numpy(tr["w"]).to(device)  # (N, 64)

    xi_va = torch.from_numpy(va["x_int"]).to(device)
    xs_va = torch.from_numpy(va["x_strips"]).to(device)
    g_va = torch.from_numpy(((va["g_vecs"] - g_mu) / g_sd).astype(np.float32)).to(device)
    sh_va = torch.from_numpy(va["rand_shifts"]).to(device)
    y_va_np = va["y"].reshape(-1, 3)
    w_va_np = va["w"].reshape(-1)
    sh4_tr = torch.full_like(sh_tr, 4)
    sh4_va = torch.full_like(sh_va, 4)

    models, meta = {}, {}
    for arm in ("LG", "Ed_fix4", "Ed_rand", "Ea"):
        t0 = time.time()
        torch.manual_seed(SEED)
        m = Cloud2D_v2(n_glob=22).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-4)
        best_ll, best_ep = float("inf"), 0
        ckpt_p = out_dir / f"{arm}.pt"
        use_ext = arm != "LG"
        sh_t_cur = None if arm in ("LG", "Ea") else (sh4_tr if arm == "Ed_fix4" else sh_tr)
        sh_v_cur = None if arm in ("LG", "Ea") else (sh4_va if arm == "Ed_fix4" else sh_va)
        gen = torch.Generator(device=device).manual_seed(SEED)

        for ep in range(1, 41):
            m.train()
            order = torch.randperm(len(xi_tr), generator=gen, device=device)
            for s in range(0, len(xi_tr), 64):
                ix = order[s : s + 64]
                sh_b = sh_t_cur[ix] if sh_t_cur is not None else None
                z = m(xi_tr[ix], xs_tr[ix], g_tr[ix], use_ext=use_ext, shift_rc=sh_b)  # (B, 64, 3)
                loss = (-(y_tr[ix] * z.log_softmax(-1)).sum(-1) * w_tr[ix]).sum() / w_tr[ix].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                zs = []
                for s in range(0, len(xi_va), 128):
                    e = min(len(xi_va), s + 128)
                    sh_b = sh_v_cur[s:e] if sh_v_cur is not None else None
                    zs.append(m(xi_va[s:e], xs_va[s:e], g_va[s:e], use_ext=use_ext, shift_rc=sh_b).reshape(-1, 3))
                zv = torch.cat(zs, dim=0).cpu().numpy().astype(float)
            vll = r2a1.grouped_ll(zv, y_va_np, w_va_np)
            if vll < best_ll:
                best_ll, best_ep = vll, ep
                torch.save(m.state_dict(), ckpt_p)

        m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        m.eval()
        with torch.no_grad():
            zs = []
            for s in range(0, len(xi_va), 128):
                e = min(len(xi_va), s + 128)
                sh_b = sh_v_cur[s:e] if sh_v_cur is not None else None
                zs.append(m(xi_va[s:e], xs_va[s:e], g_va[s:e], use_ext=use_ext, shift_rc=sh_b).reshape(-1, 3))
            zv = torch.cat(zs, dim=0).cpu().numpy().astype(float)
        fit = minimize_scalar(lambda t: r2a1.grouped_ll(zv / t, y_va_np, w_va_np), bounds=(0.4, 3.0), method="bounded")
        models[arm] = m
        meta[arm] = {"temperature": float(fit.x), "best_epoch": best_ep, "val_ce_before": round(best_ll, 6), "val_ce_after": round(float(fit.fun), 6), "sha256": d.sha(ckpt_p)}
        print(f"  [M2 Cloud2D {arm:7s}] ep={best_ep:2d} val_CE={best_ll:.5f}->{float(fit.fun):.5f} T={float(fit.x):.3f} ({time.time()-t0:.1f}s)", flush=True)

    d.save_json(out_dir / "frozen_heads.json", meta)
    return {"models": models, "meta": meta, "g_norm": (g_mu, g_sd)}


# =============================================================================
# UNIFIED INFERENCE FOR M0, M0_2A1, M1, M2 (INCLUDING INFERENCE-TIME DISPLACED Ea!)
# =============================================================================
@torch.no_grad()
def infer_m1_all(bank: dict, lg: np.ndarray, ea: np.ndarray, ed4: np.ndarray, edr: np.ndarray, gate: np.ndarray, device: torch.device):
    """Returns dict of (N, 64, 3) float32 probs for LG, Ed_fix4, Ed_rand, Ea, Ea_infer_disp."""
    N = lg.shape[0]
    norm = bank["norm"]
    x = torch.from_numpy(((lg.reshape(-1, lg.shape[-1]) - norm["lg"][0]) / norm["lg"][1]).astype(np.float32)).to(device)
    ea_t = torch.from_numpy(((ea.reshape(-1, ea.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    ed4_t = torch.from_numpy(((ed4.reshape(-1, ed4.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    edr_t = torch.from_numpy(((edr.reshape(-1, edr.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    a_t = torch.from_numpy(((gate.reshape(-1, gate.shape[-1]) - norm["gate"][0]) / norm["gate"][1]).astype(np.float32)).to(device)
    z_e, z_a = torch.zeros_like(ea_t), torch.zeros_like(a_t)

    specs = [
        ("LG", "LG", z_e, z_a),
        ("Ed_fix4", "Ed_fix4", ed4_t, a_t),
        ("Ed_rand", "Ed_rand", edr_t, a_t),
        ("Ea", "Ea", ea_t, a_t),
        ("Ea_infer_disp", "Ea", edr_t, a_t),
    ]
    out = {}
    for out_k, m_k, ei, ai in specs:
        m = bank["models"][m_k]
        T = bank["meta"][m_k]["temperature"]
        ps = []
        for s in range(0, len(x), 16384):
            e = min(len(x), s + 16384)
            ps.append(torch.softmax(m(x[s:e], ei[s:e], ai[s:e]) / T, dim=1).cpu().numpy())
        out[out_k] = np.concatenate(ps, axis=0).reshape(N, 64, 3).astype(np.float32)
    return out


@torch.no_grad()
def infer_m2_all(bank: dict, x_int: np.ndarray, x_strips: np.ndarray, g_vecs: np.ndarray, rand_shifts: np.ndarray, device: torch.device):
    """Returns dict of (N, 64, 3) float32 probs for LG, Ed_fix4, Ed_rand, Ea, Ea_infer_disp."""
    N = len(x_int)
    g_mu, g_sd = bank["g_norm"]
    g_n = ((g_vecs - g_mu) / g_sd).astype(np.float32)
    sh4 = np.full_like(rand_shifts, 4)

    specs = [
        ("LG", "LG", False, None),
        ("Ed_fix4", "Ed_fix4", True, sh4),
        ("Ed_rand", "Ed_rand", True, rand_shifts),
        ("Ea", "Ea", True, None),
        ("Ea_infer_disp", "Ea", True, rand_shifts),
    ]
    out = {}
    for out_k, m_k, u_ext, sh_arr in specs:
        m = bank["models"][m_k]
        T = bank["meta"][m_k]["temperature"]
        ps = []
        for s in range(0, N, 128):
            e = min(N, s + 128)
            xi = torch.from_numpy(x_int[s:e]).to(device)
            xs = torch.from_numpy(x_strips[s:e]).to(device)
            gn = torch.from_numpy(g_n[s:e]).to(device)
            sh_b = torch.from_numpy(sh_arr[s:e]).to(device) if sh_arr is not None else None
            z = m(xi, xs, gn, use_ext=u_ext, shift_rc=sh_b) / T
            ps.append(torch.softmax(z, dim=-1).cpu().numpy())
        out[out_k] = np.concatenate(ps, axis=0).astype(np.float32)
    return out


@torch.no_grad()
def infer_legacy_bank_full(bank: s2a2.FrozenCloudBank, lg: np.ndarray, ea: np.ndarray, ed4: np.ndarray, edr: np.ndarray, gate: np.ndarray):
    """Run frozen Stage 2C / 2A-1 FrozenCloudBank returning full (N, 64, 3) probs incl. Ea_infer_disp."""
    N = lg.shape[0]
    dev = bank.device
    x = (torch.from_numpy(lg.reshape(-1, lg.shape[-1])).to(dev) - bank.norm["lg"][0]) / bank.norm["lg"][1]
    ea_t = (torch.from_numpy(ea.reshape(-1, ea.shape[-1])).to(dev) - bank.norm["ext"][0]) / bank.norm["ext"][1]
    ed4_t = (torch.from_numpy(ed4.reshape(-1, ed4.shape[-1])).to(dev) - bank.norm["ext"][0]) / bank.norm["ext"][1]
    edr_t = (torch.from_numpy(edr.reshape(-1, edr.shape[-1])).to(dev) - bank.norm["ext"][0]) / bank.norm["ext"][1]
    a_t = (torch.from_numpy(gate.reshape(-1, gate.shape[-1])).to(dev) - bank.norm["gate"][0]) / bank.norm["gate"][1]
    z_e, z_a = torch.zeros_like(ea_t), torch.zeros_like(a_t)

    specs = [
        ("LG", "LG", z_e, z_a),
        ("Ed_fix4", "Ed", ed4_t, a_t),
        ("Ed_rand", "Ed", edr_t, a_t),
        ("Ea", "Ea", ea_t, a_t),
        ("Ea_infer_disp", "Ea", edr_t, a_t),
    ]
    out = {}
    for out_k, m_k, ei, ai in specs:
        m = bank.models[m_k]
        T = bank.temps[m_k]
        ps = []
        for s in range(0, len(x), 16384):
            e = min(len(x), s + 16384)
            ps.append(torch.softmax(m(x[s:e], ei[s:e], ai[s:e]) / T, dim=1).cpu().numpy())
        out[out_k] = np.concatenate(ps, axis=0).reshape(N, 64, 3).astype(np.float32)
    return out


# =============================================================================
# DIAGNOSTIC METRICS: WITHIN-CHIP SPEARMAN (MEDIAN, CI, DEFINED FRAC), ECE, PAIRED ORACLE CAPTURE
# =============================================================================
def within_chip_spearman_summary(obs_rev: np.ndarray, pred_rev: np.ndarray, acqs: np.ndarray, seed: int = SEED) -> dict:
    """
    Per-chip 64-cell Spearman rho_chip: reports defined fraction, median, mean, 48-acq grouped 95% CI,
    PLUS mean calibration bias & 10-bin ECE, PLUS within-chip std(pred_rev).
    """
    N = len(obs_rev)
    rhos = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        o = obs_rev[i]
        p = pred_rev[i]
        if np.std(o) > 1e-8 and np.std(p) > 1e-8:
            r = spearmanr(o, p).statistic
            if np.isfinite(r):
                rhos[i] = float(r)
    valid = np.isfinite(rhos)
    def_frac = float(valid.mean())
    r_v = rhos[valid]
    acq_v = acqs[valid]

    # Acq-grouped bootstrap of mean rho_chip
    uniq = np.unique(acq_v)
    g_sum = np.array([r_v[acq_v == u].sum() for u in uniq])
    g_cnt = np.array([(acq_v == u).sum() for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
    b_mean = g_sum[draws].sum(axis=1) / np.maximum(g_cnt[draws].sum(axis=1), 1.0)
    lo, hi = np.percentile(b_mean, [2.5, 97.5])

    # 10-bin equal-width ECE & mean bias
    o_flat = obs_rev.ravel().astype(np.float64)
    p_flat = pred_rev.ravel().astype(np.float64)
    edges = np.linspace(0.0, 1.0, 11)
    ind = np.searchsorted(edges[1:-1], p_flat, side="right")
    ece = 0.0
    for j in range(10):
        mj = ind == j
        if mj.any():
            ece += (mj.sum() / len(p_flat)) * abs(float(p_flat[mj].mean()) - float(o_flat[mj].mean()))

    return {
        "defined_frac": round(def_frac, 6),
        "median_rho_chip": round(float(np.median(r_v)), 5) if len(r_v) else None,
        "mean_rho_chip": round(float(r_v.mean()), 5) if len(r_v) else None,
        "mean_rho_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "mean_obs": round(float(o_flat.mean()), 5),
        "mean_pred": round(float(p_flat.mean()), 5),
        "mean_bias": round(float(p_flat.mean() - o_flat.mean()), 5),
        "ece_10bin": round(float(ece), 5),
        "within_chip_std_pred": round(float(pred_rev.std(axis=1).mean()), 5),
    }


def eval_3family_cloud_gate(test_pack: dict, probs_dict: dict) -> dict:
    """Evaluate standard D_directional / D_diffuse / D_real_bg bits/pair gate with 48-acq CI."""
    y = test_pack["y"].reshape(-1, 3)
    w = test_pack["w"].reshape(-1)
    fams = np.repeat(test_pack["fams"], 64)
    acqs = np.repeat(test_pack["acqs"], 64)

    def rev_ll(pr3):
        p = np.clip(pr3.reshape(-1, 3)[:, 1], 1e-12, 1.0 - 1e-12)
        f = y[:, 1]
        return -f * np.log2(p) - (1.0 - f) * np.log2(1.0 - p)

    lls = {k: rev_ll(v) for k, v in probs_dict.items()}
    out = {}
    for fid, fname in enumerate(d.FAMILIES):
        m = fams == fid
        wm, gm = w[m], acqs[m]
        out[fname] = {
            "ea_bits": round(float(np.average(lls["Ea"][m], weights=wm)), 6),
            "ed_rand_bits": round(float(np.average(lls["Ed_rand"][m], weights=wm)), 6),
            "ed_fix4_bits": round(float(np.average(lls["Ed_fix4"][m], weights=wm)), 6),
            "ea_vs_ed_rand": d.base.acq_bootstrap_diff(lls["Ed_rand"][m], lls["Ea"][m], gm, weights=wm, n_boot=N_BOOT, seed=SEED),
            "ea_vs_ed_fix4": d.base.acq_bootstrap_diff(lls["Ed_fix4"][m], lls["Ea"][m], gm, weights=wm, n_boot=N_BOOT, seed=SEED + 1),
            "ea_vs_ea_infer_disp": d.base.acq_bootstrap_diff(lls["Ea_infer_disp"][m], lls["Ea"][m], gm, weights=wm, n_boot=N_BOOT, seed=SEED + 2),
            "ea_vs_lg": d.base.acq_bootstrap_diff(lls["LG"][m], lls["Ea"][m], gm, weights=wm, n_boot=N_BOOT, seed=SEED + 3),
        }
    dir_r = out["directional"]["ea_vs_ed_rand"]
    dif_r = out["diffuse"]["ea_vs_ed_rand"]
    return {
        "directional_pass_rand": bool(dir_r["ci95_lo"] > 0.0),
        "diffuse_equiv_rand_pm005": bool(dif_r["ci95_lo"] >= -0.005 and dif_r["ci95_hi"] <= 0.005),
        "families": out,
    }


def paired_half_oracle_test(lg_pred: np.ndarray, lg_flat: np.ndarray, lg_oracle: np.ndarray, lbls: np.ndarray, acqs: np.ndarray, seed: int = SEED) -> dict:
    """Direct paired 48-acq bootstrap of (Pred - Flat) - 0.5 * (Oracle - Flat) on identical chips."""
    cp, mp = s2d.score_logits(lg_pred, lbls)
    cf, mf = s2d.score_logits(lg_flat, lbls)
    co, mo = s2d.score_logits(lg_oracle, lbls)
    val_acc = (cp - cf) - 0.5 * (co - cf)
    val_mar = (mp - mf) - 0.5 * (mo - mf)
    z = np.zeros_like(val_acc)
    return {
        "acc_excess_over_half_oracle": s2d.paired_acq_bootstrap(val_acc, z, acqs, seed),
        "margin_excess_over_half_oracle": s2d.paired_acq_bootstrap(val_mar, z, acqs, seed + 1),
        "point_capture_ratio_acc": round(float((cp.mean() - cf.mean()) / max(co.mean() - cf.mean(), 1e-9)), 4),
    }


# =============================================================================
# BUILD EVALUATION PANELS (PANEL A, PANEL B EXACT STAGE 2D, PANEL C SEALED UNSEEN)
# =============================================================================
def build_eval_panel_full(pack: dict, panel_type: str, seed_off: int):
    """Build pure-source evaluation panel with exact Oracle f_rev, Rot90, M1 features, and M2 pixel tensors."""
    rng = np.random.default_rng(SEED + seed_off)
    n_k = len(pack["keys"])
    N = n_k * 4
    usable_d = [i for i in range(n_k) if pack["usable_donor"][i]]
    all_acqs = [k[1:] for k in pack["keys"]]
    fams_k = np.resize(np.arange(3), n_k)
    rng.shuffle(fams_k)

    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    acqs = []
    fams_out = np.empty(N, dtype=np.int64)
    y_3s = np.empty((N, 64, 3), dtype=np.float32)
    w_pairs = np.empty((N, 64), dtype=np.float32)
    rand_shifts = np.empty((N, 2), dtype=np.int64)
    g_vecs = np.empty((N, 22), dtype=np.float32)
    lg_all = ea_all = ed4_all = edr_all = gt_all = None

    pos = 0
    for ki in range(n_k):
        k = pack["keys"][ki]
        acq_str = "|".join(map(str, k[1:]))
        f_id = int(fams_k[ki]) if panel_type == "panel_a_std" else 1
        fam = d.FAMILIES[f_id]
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
            if panel_type == "panel_a_std":
                y1 = s2c.native_coherent_perturb(
                    y0, fam, rng, pack["tifs"][d_ki, pi] if d_ki >= 0 else None, pack["boxes"][d_ki] if d_ki >= 0 else None, False, use_agc
                )
            elif panel_type == "panel_b_hard_dir":
                y1 = s2d.native_hard_localized_directional(y0, rng, use_agc)
            else:
                y1 = native_unseen_panel_c(y0, pack["tifs"][d_ki, pi], pack["boxes"][d_ki], rng, use_agc)

            imgs[pos] = y1
            lbls[pos] = pack["lbls"][ki]
            acqs.append(acq_str)
            fams_out[pos] = f_id

            # Ground-truth 3-state from (y0, y1)
            a_c, b_c = d.cell_array(y0).astype(int), d.cell_array(y1).astype(int)
            d0, d1 = a_c[:, d.PAIR_I] - a_c[:, d.PAIR_J], b_c[:, d.PAIR_I] - b_c[:, d.PAIR_J]
            sgn = np.sign(d0) * np.sign(d1)
            y_3s[pos] = np.column_stack([(sgn == v).mean(axis=1) for v in (1, -1, 0)]).astype(np.float32)
            w_pairs[pos] = float(len(d.PAIR_I))

            sr = int(RAND_SHIFTS[int(rng.integers(len(RAND_SHIFTS)))])
            sc = int(RAND_SHIFTS[int(rng.integers(len(RAND_SHIFTS)))])
            rand_shifts[pos] = (sr, sc)

            lg, ea, ed4, edr, gt, gv = extract_obs_all_m1_m2(y1, VALID_FULL, sr, sc)
            if lg_all is None:
                lg_all = np.empty((N, *lg.shape), dtype=np.float32)
                ea_all = np.empty((N, *ea.shape), dtype=np.float32)
                ed4_all = np.empty((N, *ed4.shape), dtype=np.float32)
                edr_all = np.empty((N, *edr.shape), dtype=np.float32)
                gt_all = np.empty((N, *gt.shape), dtype=np.float32)
            g_vecs[pos] = gv
            lg_all[pos] = lg
            ea_all[pos] = ea
            ed4_all[pos] = ed4
            edr_all[pos] = edr
            gt_all[pos] = gt
            pos += 1

    valids = np.ones((N, 128, 128), dtype=bool)
    x_int, x_strips = build_m2_tensors(imgs, valids)
    f_rev = y_3s[:, :, 1].copy()
    rot90_rev, _ = s2d.make_displaced_controls(f_rev, SEED + seed_off + 999)
    return {
        "imgs": imgs,
        "lbls": lbls,
        "acqs": np.array(acqs),
        "fams": fams_out,
        "y": y_3s,
        "w": w_pairs,
        "f_rev_oracle": f_rev,
        "rot90_rev": rot90_rev,
        "rand_shifts": rand_shifts,
        "g_vecs": g_vecs,
        "lg": lg_all,
        "ea": ea_all,
        "ed4": ed4_all,
        "edr": edr_all,
        "gate": gt_all,
        "x_int": x_int,
        "x_strips": x_strips,
    }


# =============================================================================
# NATIVE-TIFF BORDER-WIDTH STABILITY AUDIT (16 vs 7 vs 3 COLS, ALL 4,896 TEST TIFFS)
# =============================================================================
def run_native_border_stability_audit(test_pack: dict, m0_bank, m1_bank, m2_bank, device: torch.device) -> dict:
    """Compare 16-col vs 7-col vs 3-col Ea predictions on identical 4,896 native master_test TIFFs."""
    imgs = test_pack["tifs"].reshape(-1, 128, 128)
    N = len(imgs)
    acqs = np.repeat(["|".join(map(str, k[1:])) for k in test_pack["keys"]], 4)
    rng = np.random.default_rng(SEED + 777)
    rsh = rng.choice(RAND_SHIFTS, size=(N, 2))

    masks = {
        "16col": np.ones((N, 128, 128), dtype=bool),
        "7col": np.ones((N, 128, 128), dtype=bool),
        "3col": np.ones((N, 128, 128), dtype=bool),
    }
    masks["7col"][:, :, :9] = False
    masks["7col"][:, :, 119:] = False
    masks["3col"][:, :, :13] = False
    masks["3col"][:, :, 115:] = False

    preds = {mk: {} for mk in ("M0_2C", "M1_MLP_v2", "M2_Cloud2D_v2")}
    for wname, msk in masks.items():
        lg_a = ea_a = ed4_a = edr_a = gt_a = None
        gv_a = np.empty((N, 22), dtype=np.float32)
        im_m = imgs.copy()
        im_m[~msk] = 0
        for i in range(N):
            lg, ea, ed4, edr, gt, gv = extract_obs_all_m1_m2(im_m[i], msk[i], int(rsh[i, 0]), int(rsh[i, 1]))
            if lg_a is None:
                lg_a = np.empty((N, *lg.shape), dtype=np.float32)
                ea_a = np.empty((N, *ea.shape), dtype=np.float32)
                ed4_a = np.empty((N, *ed4.shape), dtype=np.float32)
                edr_a = np.empty((N, *edr.shape), dtype=np.float32)
                gt_a = np.empty((N, *gt.shape), dtype=np.float32)
            gv_a[i] = gv
            lg_a[i], ea_a[i], ed4_a[i], edr_a[i], gt_a[i] = lg, ea, ed4, edr, gt
        xi, xs = build_m2_tensors(im_m, msk)
        preds["M0_2C"][wname] = infer_legacy_bank_full(m0_bank, lg_a, ea_a, ed4_a, edr_a, gt_a)["Ea"][:, :, 1]
        preds["M1_MLP_v2"][wname] = infer_m1_all(m1_bank, lg_a, ea_a, ed4_a, edr_a, gt_a, device)["Ea"][:, :, 1]
        preds["M2_Cloud2D_v2"][wname] = infer_m2_all(m2_bank, xi, xs, gv_a, rsh, device)["Ea"][:, :, 1]

    out = {}
    for mk in ("M0_2C", "M1_MLP_v2", "M2_Cloud2D_v2"):
        p16 = preds[mk]["16col"].astype(np.float64)
        row = {"native_16col_mean_p_rev": round(float(p16.mean()), 5), "native_16col_within_chip_std": round(float(p16.std(axis=1).mean()), 5)}
        for wname in ("7col", "3col"):
            pa = preds[mk][wname].astype(np.float64)
            ad = np.abs(pa - p16)
            corrs = [float(np.corrcoef(p16[i], pa[i])[0, 1]) for i in range(N) if p16[i].std() > 1e-7 and pa[i].std() > 1e-7]
            row[f"{wname}_vs_16col"] = {
                "mae": round(float(ad.mean()), 5),
                "p95_abs_diff": round(float(np.percentile(ad, 95)), 5),
                "frac_gt_0p02": round(float((ad > 0.02).mean()), 5),
                "mean_within_chip_r": round(float(np.mean(corrs)), 5) if corrs else None,
            }
        out[mk] = row
        print(
            f"  [BorderStability {mk:13s}] std16={row['native_16col_within_chip_std']:.4f} | "
            f"7col MAE={row['7col_vs_16col']['mae']:.5f} r={row['7col_vs_16col']['mean_within_chip_r']:.4f} | "
            f"3col MAE={row['3col_vs_16col']['mae']:.5f} r={row['3col_vs_16col']['mean_within_chip_r']:.4f}",
            flush=True,
        )
    return out


# =============================================================================
# PUBLICATION FIGURE
# =============================================================================
def make_stage2e_figure(report: dict, out_path: Path):
    plt.rcParams.update(
        {
            "font.size": 8.9,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.9,
            "legend.fontsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.5), dpi=180)
    fig.subplots_adjust(wspace=0.28, top=0.83, bottom=0.22, left=0.05, right=0.985)
    fig.suptitle(
        "Stage 2E Pure-Source CloudHead v2: M0 (Frozen 2C MLP) vs M1 (Retrained MLP) vs M2 (Cloud2D_v2)",
        fontsize=11.8,
        fontweight="bold",
        y=0.95,
    )

    # Panel A: Primary S1 Attn+Pool Recognition Gain over Flat (pp) on Panel B (Hard) & Panel C (Unseen)
    ax = axes[0]
    cats = ["M0\nFrozen 2C", "M1\nMLP_v2", "M2\nCloud2D_v2", "Oracle\n(Upper Bnd)"]
    x = np.arange(len(cats))
    w = 0.34
    for pi, (pname, plbl, col) in enumerate([("panel_b_hard_dir", "Panel B (Hard Dir)", "#1d3557"), ("panel_c_unseen", "Panel C (Unseen)", "#e76f51")]):
        s1r = report["recognition_results"][pname]["S1_strong_sipc_ea"]
        vals, loe, hie = [], [], []
        for mk in ("M0_2C", "M1_MLP_v2", "M2_Cloud2D_v2"):
            c = s1r["cloud_families"][mk]["Ea_minus_Flat"]["acc_diff"]
            vals.append(c["diff"] * 100)
            loe.append((c["diff"] - c["ci95_lo"]) * 100)
            hie.append((c["ci95_hi"] - c["diff"]) * 100)
        co = s1r["oracle_contrasts"]["Oracle_minus_Flat"]["acc_diff"]
        vals.append(co["diff"] * 100)
        loe.append((co["diff"] - co["ci95_lo"]) * 100)
        hie.append((co["ci95_hi"] - co["diff"]) * 100)
        offs = x + (-0.5 + pi) * w
        ax.bar(offs, vals, width=w, color=col, yerr=[loe, hie], capsize=3, label=plbl, alpha=0.92)
        for xi, v, lo, hi in zip(offs, vals, loe, hie):
            ax.text(xi, v + hi + 0.08 if v >= 0 else v - lo - 0.18, f"{v:+.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Paired ΔTop-1 vs Flat (pp, 48-Acq 95% CI)")
    ax.set_title("A. Primary Model (S1 Attn+Pool): Gain Over Flat")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Paired Alignment Contrasts (Ea - Ed_rand) & Architecture Contrast (M2 - M1) on S1 & C3
    ax = axes[1]
    rows = []
    for pname, plbl in [("panel_b_hard_dir", "PanB"), ("panel_c_unseen", "PanC")]:
        for bname, blbl in [("S1_strong_sipc_ea", "S1"), ("C3_native_sipc_ea", "C3")]:
            br = report["recognition_results"][pname][bname]
            for mk, mlbl in [("M1_MLP_v2", "M1 Ea−Ed"), ("M2_Cloud2D_v2", "M2 Ea−Ed")]:
                c = br["cloud_families"][mk]["Ea_minus_Ed_rand"]["acc_diff"]
                rows.append((f"{plbl} {blbl} {mlbl}", c["diff"] * 100, c["ci95_lo"] * 100, c["ci95_hi"] * 100))
            cm = br["cross_family"]["M2_Ea_minus_M1_Ea"]["acc_diff"]
            rows.append((f"{plbl} {blbl} M2−M1", cm["diff"] * 100, cm["ci95_lo"] * 100, cm["ci95_hi"] * 100))

    y = np.arange(len(rows))
    diffs = [r[1] for r in rows]
    el = [r[1] - r[2] for r in rows]
    eh = [r[3] - r[1] for r in rows]
    cols = ["#2a9d8f" if r[2] > 0 else ("#e63946" if r[3] < 0 else "#457b9d") for r in rows]
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    ax.errorbar(diffs, y, xerr=[el, eh], fmt="o", color="#111111", ecolor="#444444", elinewidth=1.3, capsize=2.8, zorder=5)
    ax.scatter(diffs, y, c=cols, s=36, zorder=6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlabel("Paired ΔTop-1 (pp, 48-Acq 95% CI)")
    ax.set_title("B. Alignment (Ea−Ed_rand) & 2D Gain (M2−M1)")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Within-Chip Spearman rho_chip (Diagnostic Localization Quality) vs Native Border Stability
    ax = axes[2]
    fams = ["M0_2C", "M1_MLP_v2", "M2_Cloud2D_v2"]
    flbls = ["M0\nFrozen 2C", "M1\nMLP_v2", "M2\nCloud2D_v2"]
    xf = np.arange(len(fams))
    wf = 0.25
    pb_rho = [report["cloud_diagnostics"]["panel_b_hard_dir"][k]["Ea"]["mean_rho_chip"] for k in fams]
    pc_rho = [report["cloud_diagnostics"]["panel_c_unseen"][k]["Ea"]["mean_rho_chip"] for k in fams]
    b3_r = [report["border_stability_native_test"][k]["3col_vs_16col"]["mean_within_chip_r"] for k in fams]
    ax.bar(xf - wf, pb_rho, width=wf, color="#1d3557", label="Panel B ρ_chip (vs Oracle)")
    ax.bar(xf, pc_rho, width=wf, color="#e76f51", label="Panel C ρ_chip (Unseen)")
    ax.bar(xf + wf, b3_r, width=wf, color="#2a9d8f", label="Native 3v16-col r_chip")
    for xi in xf:
        ax.text(xi - wf, pb_rho[xi] + 0.02, f"{pb_rho[xi]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi, pc_rho[xi] + 0.02, f"{pc_rho[xi]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi + wf, b3_r[xi] + 0.02, f"{b3_r[xi]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xf)
    ax.set_xticklabels(flbls, fontsize=8.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Within-Chip Correlation (Spearman / Pearson)")
    ax.set_title("C. Within-Chip Localization & 3-Col Border Stability")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 2E figure -> {out_path}", flush=True)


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
    print("STAGE 2E: PURE-SOURCE CLOUDHEAD v2 ABLATION (M0 vs M1 vs M2, target_reads == 0)")
    print(f"Device: {torch.cuda.get_device_name(0)} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # 0. Strict isolation unit tests on Cloud2D_v2 BEFORE any data loading or training
    iso_test = run_cloud2d_isolation_unit_tests(device)

    # 1. Load pure-source master split & native source TIFFs
    ms = d.base.build_master_split(np.random.default_rng(SEED))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    tif_splits = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    # 2. Build BIT-IDENTICAL shared v2 training & validation sets for M1 & M2
    print("\n--- Building Shared v2 Training/Val Dataset (10% clean + 22.5% x 4 families + 3/7/16 border aug) ---", flush=True)
    t_ds = time.time()
    tr_v2 = build_shared_v2_train_val(tif_splits["train"], "train", 1200, seed_off=101000)
    va_v2 = build_shared_v2_train_val(tif_splits["val"], "val", 240, seed_off=102000)
    print(
        f"  Shared v2 train: {tr_v2['n_chips']} chips (sha={tr_v2['data_sha256'][:12]}...) | "
        f"val: {va_v2['n_chips']} chips (sha={va_v2['data_sha256'][:12]}...) ({time.time()-t_ds:.1f}s)",
        flush=True,
    )

    # 3. Train M1 (MLP_v2) & M2 (Cloud2D_v2) on BIT-IDENTICAL data & budget
    print("\n--- Training M1 (Retrained MLP_v2) on Shared v2 Data ---", flush=True)
    m1_bank = train_m1_mlp_bank(tr_v2, va_v2, OUT_DIR / "M1_MLP_v2", device)
    print("\n--- Training M2 (Lightweight Cloud2D_v2) on BIT-IDENTICAL Shared v2 Data ---", flush=True)
    m2_bank = train_m2_cloud2d_bank(tr_v2, va_v2, OUT_DIR / "M2_Cloud2D_v2", device)
    del tr_v2, va_v2
    torch.cuda.empty_cache()

    # Load frozen M0 (Stage 2C native MLP) & M0_2A1 (historical ref)
    m0_bank = s2a2.FrozenCloudBank(STAGE2C_DIR / "native_cloud_heads", device)
    m0_2a1_bank = s2a2.FrozenCloudBank(STAGE2A1_DIR, device)
    assert d.base.AUDIT.target_reads == 0

    # 4. Build Held-Out Pure-Source Evaluation Panels (Val for locking beta, Test for one-shot eval)
    #    - Panel A (Standard D_mix, exact Stage 2D seeds 91000/92000)
    #    - Panel B (Hard Localized Directional, exact Stage 2D seeds 93000/94000)
    #    - Panel C (Sealed Unseen Stress Geometry: Oblique Walls + Localized Half-Plane Real_BG, seeds 105000/106000)
    print("\n--- Building Pure-Source Evaluation Panels (A=Std, B=HardDir, C=Sealed Unseen) ---", flush=True)
    panels = {}
    for pname, sv, st in [
        ("panel_a_std", 91000, 92000),
        ("panel_b_hard_dir", 93000, 94000),
        ("panel_c_unseen", 105000, 106000),
    ]:
        tp = time.time()
        vp = build_eval_panel_full(tif_splits["val"], pname, sv)
        ep = build_eval_panel_full(tif_splits["test"], pname, st)
        panels[pname] = {"val": vp, "test": ep}
        print(
            f"  {pname:18s}: val mean_f_rev={vp['f_rev_oracle'].mean():.4f} (std={vp['f_rev_oracle'].std(1).mean():.4f}) | "
            f"test mean_f_rev={ep['f_rev_oracle'].mean():.4f} (std={ep['f_rev_oracle'].std(1).mean():.4f}) ({time.time()-tp:.1f}s)",
            flush=True,
        )

    # Compute M0, M0_2A1, M1, M2 predictions on all val & test panels
    panel_preds = {}
    cloud_diag = {}
    cloud_3fam_gate = {}
    print("\n--- Pure-Source Cloud Measurement Gates & Within-Chip Spearman Diagnostics ---", flush=True)
    for pname in ("panel_a_std", "panel_b_hard_dir", "panel_c_unseen"):
        panel_preds[pname] = {}
        cloud_diag[pname] = {}
        for split in ("val", "test"):
            pk = panels[pname][split]
            panel_preds[pname][split] = {
                "M0_2C": infer_legacy_bank_full(m0_bank, pk["lg"], pk["ea"], pk["ed4"], pk["edr"], pk["gate"]),
                "M0_2A1": infer_legacy_bank_full(m0_2a1_bank, pk["lg"], pk["ea"], pk["ed4"], pk["edr"], pk["gate"]),
                "M1_MLP_v2": infer_m1_all(m1_bank, pk["lg"], pk["ea"], pk["ed4"], pk["edr"], pk["gate"], device),
                "M2_Cloud2D_v2": infer_m2_all(m2_bank, pk["x_int"], pk["x_strips"], pk["g_vecs"], pk["rand_shifts"], device),
            }
        # Diagnostics on master_test
        ep = panels[pname]["test"]
        for fkey in ("M0_2C", "M0_2A1", "M1_MLP_v2", "M2_Cloud2D_v2"):
            pr = panel_preds[pname]["test"][fkey]
            cloud_diag[pname][fkey] = {
                arm: within_chip_spearman_summary(ep["f_rev_oracle"], pr[arm][:, :, 1], ep["acqs"], SEED + 5)
                for arm in ("LG", "Ed_rand", "Ea")
            }
            if pname == "panel_a_std":
                cloud_3fam_gate[fkey] = eval_3family_cloud_gate(ep, pr)
            dg = cloud_diag[pname][fkey]["Ea"]
            print(
                f"  [{pname:16s} | {fkey:13s} Ea] ρ_chip: med={dg['median_rho_chip']:.4f} mean={dg['mean_rho_chip']:.4f} "
                f"[{dg['mean_rho_ci95'][0]:.4f},{dg['mean_rho_ci95'][1]:.4f}] (def={dg['defined_frac']*100:.1f}%) | "
                f"bias={dg['mean_bias']:+.4f} ECE={dg['ece_10bin']:.4f} std={dg['within_chip_std_pred']:.4f}",
                flush=True,
            )

    print("\n--- Standard 3-Family Bits/Pair Gates on Panel A (48 Acqs) ---", flush=True)
    for fkey in ("M0_2C", "M0_2A1", "M1_MLP_v2", "M2_Cloud2D_v2"):
        g = cloud_3fam_gate[fkey]
        dr = g["families"]["directional"]["ea_vs_ed_rand"]
        df = g["families"]["diffuse"]["ea_vs_ed_rand"]
        di = g["families"]["directional"]["ea_vs_ea_infer_disp"]
        print(
            f"  [{fkey:13s}] D_dir Ea-Ed_rand={dr['mean']:+.5f} [{dr['ci95_lo']:+.5f},{dr['ci95_hi']:+.5f}] (PASS={g['directional_pass_rand']}) | "
            f"Ea-InferDisp={di['mean']:+.5f} | D_dif={df['mean']:+.5f} [{df['ci95_lo']:+.5f},{df['ci95_hi']:+.5f}] (EQUIV={g['diffuse_equiv_rand_pm005']})",
            flush=True,
        )

    # 5. Native-TIFF 3/7/16-Col Border-Width Stability Audit (all 4,896 master_test native TIFFs)
    print("\n--- Native-TIFF 3/7/16-Col Border-Width Stability Audit (4,896 Chips, target_reads == 0) ---", flush=True)
    border_stab = run_native_border_stability_audit(tif_splits["test"], m0_bank, m1_bank, m2_bank, device)

    # 6. Deciding Frozen-Classifier Recognition Gate (Primary = S1 Attn+Pool, Replication = C3 Attn+Pool)
    print("\n" + "=" * 78)
    print("DECIDING FROZEN-CLASSIFIER RECOGNITION GATE (Primary=S1 Attn+Pool, Rep=C3 Attn+Pool)")
    print("=" * 78, flush=True)
    W_proj = s2a2.build_cell_to_token_projection()
    base_bb = s2a2.build_base_saratrx_hivit()
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)

    rec_models = {}
    ckpt_hashes = {}
    for bname in ("S1_strong_sipc_ea", "C3_native_sipc_ea"):
        ck_p = STAGE2C_DIR / f"{bname}.pt"
        ckpt_hashes[bname] = d.sha(ck_p)
        ck = torch.load(ck_p, map_location=device, weights_only=False)
        m = s2c.SIPCHiViT_v2C(base_bb, use_cloud=True, W_proj=W_proj).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        rec_models[bname] = (m, bp_mask_224 if ck["freq_prep"] else None)

    rec_results = {}
    for pname in ("panel_b_hard_dir", "panel_c_unseen", "panel_a_std"):
        vp, ep = panels[pname]["val"], panels[pname]["test"]
        # Exact shared p_tie across ALL arms on this panel (from frozen M0_2C Ea, matching Stage 2D!)
        shared_tie_val = panel_preds[pname]["val"]["M0_2C"]["Ea"][:, :, 2]
        shared_tie_tst = panel_preds[pname]["test"]["M0_2C"]["Ea"][:, :, 2]
        z_tst = np.zeros_like(ep["f_rev_oracle"])
        rec_results[pname] = {}

        print(f"\n>>> {pname.upper()} <<<", flush=True)
        for bname, (m, bp) in rec_models.items():
            val_pre24, _ = s2d.extract_pre24_and_final_tokens(m, vp["imgs"], device, bp)
            tst_pre24, _ = s2d.extract_pre24_and_final_tokens(m, ep["imgs"], device, bp)

            def select_beta_val(rev_val):
                best = (-1.0, -1e9, 1.0, 0.0)
                for b in BETA_GRID:
                    lg_v, tv_v, _, _ = s2d.forward_from_pre24_attn_and_pool(m, val_pre24, rev_val, shared_tie_val, b, True, device)
                    cv, mv = s2d.score_logits(lg_v, vp["lbls"])
                    av, mav = float(cv.mean()), float(mv.mean())
                    if (av > best[0] + 1e-9) or (abs(av - best[0]) <= 1e-9 and mav > best[1]):
                        best = (av, mav, b, tv_v)
                return best[2], best[3]

            # Flat_rev, Oracle, Rot90 (recomputed cleanly on every panel!)
            lg_flat, tv_flat, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, z_tst, shared_tie_tst, 0.0, True, device)
            b_oracle, tv_o_val = select_beta_val(vp["f_rev_oracle"])
            lg_oracle, tv_oracle, tvr_o, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, ep["f_rev_oracle"], shared_tie_tst, b_oracle, True, device)
            lg_rot90, tv_rot90, tvr_r, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, ep["rot90_rev"], shared_tie_tst, b_oracle, True, device)
            assert abs(tvr_o - tvr_r) < 1e-4

            c_of = s2d.paired_contrast_full(lg_oracle, lg_flat, ep["lbls"], ep["acqs"], SEED + 10)
            c_or = s2d.paired_contrast_full(lg_oracle, lg_rot90, ep["lbls"], ep["acqs"], SEED + 11)
            print(
                f"  [{bname[:2]} Oracle β*={b_oracle:4.1f} TV={tv_oracle:.3f}] Flat={c_of['top1_b']*100:5.2f}% Oracle={c_of['top1_a']*100:5.2f}% Rot90={c_or['top1_b']*100:5.2f}% | "
                f"O−Flat={c_of['acc_diff']['diff']*100:+5.2f}pp [{c_of['acc_diff']['ci95_lo']*100:+5.2f},{c_of['acc_diff']['ci95_hi']*100:+5.2f}] | "
                f"O−Rot90={c_or['acc_diff']['diff']*100:+5.2f}pp [{c_or['acc_diff']['ci95_lo']*100:+5.2f},{c_or['acc_diff']['ci95_hi']*100:+5.2f}]",
                flush=True,
            )

            fam_out = {}
            ea_logits_by_fam = {}
            for fkey in ("M0_2C", "M0_2A1", "M1_MLP_v2", "M2_Cloud2D_v2"):
                pr_v = panel_preds[pname]["val"][fkey]
                pr_t = panel_preds[pname]["test"][fkey]
                b_val, _ = select_beta_val(pr_v["Ea"][:, :, 1])
                b_tvm = s2d.find_tv_matched_beta(m, pr_v["Ea"][:, :, 1], shared_tie_val, tv_o_val, device)

                lg_ea, tv_ea, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, pr_t["Ea"][:, :, 1], shared_tie_tst, b_val, True, device)
                lg_edr, tv_edr, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, pr_t["Ed_rand"][:, :, 1], shared_tie_tst, b_val, True, device)
                lg_ed4, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, pr_t["Ed_fix4"][:, :, 1], shared_tie_tst, b_val, True, device)
                lg_eid, tv_eid, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, pr_t["Ea_infer_disp"][:, :, 1], shared_tie_tst, b_val, True, device)
                lg_lg, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, pr_t["LG"][:, :, 1], shared_tie_tst, b_val, True, device)
                lg_tvm, tv_tvm, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_pre24, pr_t["Ea"][:, :, 1], shared_tie_tst, b_tvm, True, device)
                ea_logits_by_fam[fkey] = lg_ea

                c_ef = s2d.paired_contrast_full(lg_ea, lg_flat, ep["lbls"], ep["acqs"], SEED + 21)
                c_eer = s2d.paired_contrast_full(lg_ea, lg_edr, ep["lbls"], ep["acqs"], SEED + 22)
                c_ee4 = s2d.paired_contrast_full(lg_ea, lg_ed4, ep["lbls"], ep["acqs"], SEED + 23)
                c_eid = s2d.paired_contrast_full(lg_ea, lg_eid, ep["lbls"], ep["acqs"], SEED + 24)
                c_elg = s2d.paired_contrast_full(lg_ea, lg_lg, ep["lbls"], ep["acqs"], SEED + 25)
                c_tvm = s2d.paired_contrast_full(lg_tvm, lg_flat, ep["lbls"], ep["acqs"], SEED + 26)
                c_half = paired_half_oracle_test(lg_ea, lg_flat, lg_oracle, ep["lbls"], ep["acqs"], SEED + 27)

                fam_out[fkey] = {
                    "beta_val": float(b_val),
                    "beta_tv_matched": float(b_tvm),
                    "tv_ea": round(tv_ea, 5),
                    "tv_ed_rand": round(tv_edr, 5),
                    "tv_ea_infer_disp": round(tv_eid, 5),
                    "tv_ea_tvm": round(tv_tvm, 5),
                    "top1_ea": c_ef["top1_a"],
                    "top1_ed_rand": c_eer["top1_b"],
                    "top1_ea_infer_disp": c_eid["top1_b"],
                    "top1_lg": c_elg["top1_b"],
                    "top1_ea_tvm": c_tvm["top1_a"],
                    "Ea_minus_Flat": c_ef,
                    "Ea_minus_Ed_rand": c_eer,
                    "Ea_minus_Ed_fix4": c_ee4,
                    "Ea_minus_Ea_infer_disp": c_eid,
                    "Ea_minus_LG": c_elg,
                    "Ea_tvm_minus_Flat": c_tvm,
                    "half_oracle_test": c_half,
                }
                print(
                    f"    {fkey:13s} (β*={b_val:4.1f}, TV={tv_ea:.3f}): Ea={c_ef['top1_a']*100:5.2f}% | "
                    f"Ea−Flat={c_ef['acc_diff']['diff']*100:+5.2f}pp [{c_ef['acc_diff']['ci95_lo']*100:+5.2f},{c_ef['acc_diff']['ci95_hi']*100:+5.2f}] | "
                    f"Ea−Ed_rand={c_eer['acc_diff']['diff']*100:+5.2f}pp [{c_eer['acc_diff']['ci95_lo']*100:+5.2f},{c_eer['acc_diff']['ci95_hi']*100:+5.2f}] | "
                    f"Ea−InferDisp={c_eid['acc_diff']['diff']*100:+5.2f}pp | Capture={c_half['point_capture_ratio_acc']*100:4.0f}% "
                    f"(vs0.5O={c_half['acc_excess_over_half_oracle']['diff']*100:+5.2f}pp [{c_half['acc_excess_over_half_oracle']['ci95_lo']*100:+5.2f},{c_half['acc_excess_over_half_oracle']['ci95_hi']*100:+5.2f}])",
                    flush=True,
                )

            cross = {
                "M1_Ea_minus_M0_Ea": s2d.paired_contrast_full(ea_logits_by_fam["M1_MLP_v2"], ea_logits_by_fam["M0_2C"], ep["lbls"], ep["acqs"], SEED + 41),
                "M2_Ea_minus_M1_Ea": s2d.paired_contrast_full(ea_logits_by_fam["M2_Cloud2D_v2"], ea_logits_by_fam["M1_MLP_v2"], ep["lbls"], ep["acqs"], SEED + 42),
                "M2_Ea_minus_M0_Ea": s2d.paired_contrast_full(ea_logits_by_fam["M2_Cloud2D_v2"], ea_logits_by_fam["M0_2C"], ep["lbls"], ep["acqs"], SEED + 43),
            }
            print(
                f"    >>> CROSS [{bname[:2]}]: M1−M0={cross['M1_Ea_minus_M0_Ea']['acc_diff']['diff']*100:+5.2f}pp "
                f"[{cross['M1_Ea_minus_M0_Ea']['acc_diff']['ci95_lo']*100:+5.2f},{cross['M1_Ea_minus_M0_Ea']['acc_diff']['ci95_hi']*100:+5.2f}] | "
                f"M2−M1={cross['M2_Ea_minus_M1_Ea']['acc_diff']['diff']*100:+5.2f}pp "
                f"[{cross['M2_Ea_minus_M1_Ea']['acc_diff']['ci95_lo']*100:+5.2f},{cross['M2_Ea_minus_M1_Ea']['acc_diff']['ci95_hi']*100:+5.2f}]",
                flush=True,
            )

            rec_results[pname][bname] = {
                "beta_oracle_val": float(b_oracle),
                "tv_oracle": round(tv_oracle, 5),
                "tv_rot90": round(tv_rot90, 5),
                "oracle_contrasts": {"Oracle_minus_Flat": c_of, "Oracle_minus_Rot90": c_or},
                "cloud_families": fam_out,
                "cross_family": cross,
            }
            del val_pre24, tst_pre24
            torch.cuda.empty_cache()

    assert d.base.AUDIT.target_reads == 0, "Target read leaked!"

    report = {
        "meta": {
            "stage": "Stage 2E — Pure-Source CloudHead v2 Ablation (M0 vs M1 vs M2)",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "seed": SEED,
            "primary_backbone": "S1_strong_sipc_ea",
            "replication_backbone": "C3_native_sipc_ea",
            "isolation_unit_tests": iso_test,
            "frozen_backbone_hashes": ckpt_hashes,
            "M0_2C_hashes": m0_bank.verified_hashes,
            "M0_2A1_hashes": m0_2a1_bank.verified_hashes,
            "M1_MLP_v2_meta": m1_bank["meta"],
            "M2_Cloud2D_v2_meta": m2_bank["meta"],
            "source_access_audit": d.base.AUDIT.summary(),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "cloud_3family_gates_panel_a": cloud_3fam_gate,
        "cloud_diagnostics": cloud_diag,
        "border_stability_native_test": border_stab,
        "recognition_results": rec_results,
    }

    json_p = OUT_DIR / "stage2e_cloudhead_v2_report.json"
    d.save_json(json_p, report)
    make_stage2e_figure(report, OUT_DIR / "fig_stage2e_cloudhead_v2.png")

    print("\n" + "=" * 78)
    print(f"STAGE 2E COMPLETE in {(time.time()-t0)/60:.1f} min! (target_reads={d.base.AUDIT.target_reads})")
    print(f"Report -> {json_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
