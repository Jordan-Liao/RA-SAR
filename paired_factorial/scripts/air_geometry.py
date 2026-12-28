import cv2
import numpy as np

def crop_scene_window_u8(img_u8: np.ndarray, box_xyxy: tuple, out_hw: int) -> np.ndarray:
    """Continuous-coordinate bilinear crop from scene image onto (out_hw, out_hw) uint8."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    xs = np.linspace(x1, x2, out_hw, dtype=np.float32)
    ys = np.linspace(y1, y2, out_hw, dtype=np.float32)
    mx, my = np.meshgrid(xs, ys)
    patch = cv2.remap(img_u8.astype(np.float32), mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(np.rint(patch), 0, 255).astype(np.uint8)

def make_cos2px_inner_mask(canvas_sz: int, core_sz: int) -> np.ndarray:
    """
    Returns float32 mask in [0, 1] of shape (canvas_sz, canvas_sz):
      - Strictly 1.0 on interior (core_sz - 4) x (core_sz - 4) -> 100% bit-identical inner target!
      - 2-px raised-cosine taper on the 2-px rim of core_sz x core_sz
      - Strictly 0.0 outside core_sz x core_sz
    """
    p0 = (canvas_sz - core_sz) // 2
    p1 = p0 + core_sz
    m = np.zeros((canvas_sz, canvas_sz), dtype=np.float32)
    m[p0:p1, p0:p1] = 1.0
    # 2-pixel rim feather: dist 0 (outermost core pixel) -> 0.35, dist 1 -> 0.75, dist >=2 -> 1.0
    rim = m[p0:p1, p0:p1]
    yy, xx = np.mgrid[0:core_sz, 0:core_sz]
    d_edge = np.minimum(np.minimum(yy, core_sz - 1 - yy), np.minimum(xx, core_sz - 1 - xx))
    rim[d_edge == 0] = 0.35
    rim[d_edge == 1] = 0.75
    return m

def compose_canvas_suite_224(
    scene_u8: np.ndarray,
    box_1x: tuple,
    core_sz: int,
    donor_clean_224: np.ndarray,
    donor_clut_224: np.ndarray,
) -> dict:
    """
    Constructs the orthogonal Scale-x-Context suite at fixed `core_sz` inside a 224x224 canvas:
      - `native`      : true scene window of magnification m = 224 / core_sz
      - `reasm_hard`  : exact (core_sz x core_sz) target pasted onto `native` (hard seam)
      - `reasm_cos2`  : exact (core_sz x core_sz) target pasted onto `native` (2-px rim taper)
      - `clean_donor` : exact BIT-IDENTICAL inner target pasted onto `donor_clean_224` (hard seam)
      - `clut_donor`  : exact BIT-IDENTICAL inner target pasted onto `donor_clut_224` (hard seam)
      - `clut_agc`    : `clut_donor` subjected to chip-wide 99.5% 8-bit AGC re-normalization
    """
    C = 224
    x1, y1, x2, y2 = [float(v) for v in box_1x]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    w, h = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    m = float(C) / float(core_sz)
    ext_box = (cx - 0.5 * m * w, cy - 0.5 * m * h, cx + 0.5 * m * w, cy + 0.5 * m * h)

    native = crop_scene_window_u8(scene_u8, ext_box, C)
    if core_sz == C:
        return {"native": native}

    core = crop_scene_window_u8(scene_u8, (x1, y1, x2, y2), core_sz)
    p0 = (C - core_sz) // 2
    p1 = p0 + core_sz

    reasm_hard = native.copy()
    reasm_hard[p0:p1, p0:p1] = core

    m_cos = make_cos2px_inner_mask(C, core_sz)
    base_f = native.astype(np.float32)
    core_canvas = native.copy()
    core_canvas[p0:p1, p0:p1] = core
    reasm_cos2 = np.clip(np.rint(m_cos * core_canvas.astype(np.float32) + (1.0 - m_cos) * base_f), 0, 255).astype(np.uint8)

    clean_d = donor_clean_224.copy()
    clean_d[p0:p1, p0:p1] = core

    clut_d = donor_clut_224.copy()
    clut_d[p0:p1, p0:p1] = core

    # Guaranteed bit-identical inner target assertion!
    assert np.array_equal(clean_d[p0:p1, p0:p1], clut_d[p0:p1, p0:p1])
    assert np.array_equal(clean_d[p0:p1, p0:p1], reasm_hard[p0:p1, p0:p1])

    # Simulate chip-wide 8-bit AGC compression when exterior clutter enters sensor window
    lin = np.power(clut_d.astype(np.float32) / 255.0, 1.0 / 0.88)
    q995 = max(float(np.percentile(lin, 99.5)), 1e-4)
    clut_agc = np.clip(np.rint(255.0 * np.power(np.clip(lin / q995, 0.0, 1.5), 0.88)), 0, 255).astype(np.uint8)

    # Native exterior clutter energy outside the target core
    ext_mask = np.ones((C, C), dtype=bool)
    ext_mask[p0:p1, p0:p1] = False
    ext_vals = native[ext_mask].astype(np.float32)
    ext_energy = float(0.5 * ext_vals.mean() + 0.5 * np.percentile(ext_vals, 90))

    return {
        "native": native,
        "reasm_hard": reasm_hard,
        "reasm_cos2": reasm_cos2,
        "clean_donor": clean_d,
        "clut_donor": clut_d,
        "clut_agc": clut_agc,
        "ext_energy": ext_energy,
    }
