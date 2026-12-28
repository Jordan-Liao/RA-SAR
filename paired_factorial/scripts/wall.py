import math

import numpy as np

YY, XX = np.mgrid[0:128, 0:128].astype(np.float32)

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
