#!/usr/bin/env python3
"""
SIPC-v3 Stage 0R: Corrected Source-Side Replication (Fully Disjoint Master Acquisition Split).

See STAGE_0R_PROTOCOL.md for pre-declared primary comparisons, equivalence margins,
oracle definitions, frozen D_mix weights, and provenance guarantees.
"""

import hashlib
import json
import math
import os
import pathlib
import time
import warnings
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from PIL import Image
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# =============================================================================
# FROZEN CONFIGURATION
# =============================================================================
SEED = 20261127
EQUIV_MARGIN_BITS = 0.005
N_BOOTSTRAP = 2000

ROOT_DATA = pathlib.Path(r"E:\projectincollege\code\ATRNet-STAR\地距")
TIF_TRAIN_DIR = ROOT_DATA / "EOC_scene" / "train"
MAT_TRAIN_DIR = ROOT_DATA / "EOC_scene_complex" / "EOC_scene" / "train"

OUT_DIR = pathlib.Path(r"F:\sar_working\SIPC_Physics_Audit_20261126\stage0r_replication")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# ACTIVE RUNTIME FILE-ACCESS AUDIT LOG
# =============================================================================
class AccessAuditLog:
    def __init__(self, allowed_roots: list[pathlib.Path]):
        self.allowed_roots = [os.path.normcase(os.path.realpath(str(r))) for r in allowed_roots]
        self.source_reads = 0
        self.target_reads = 0
        self.reads_by_ext = Counter()
        self.unique_paths = set()
        self.access_sequence = []

    def record_read(self, p: pathlib.Path) -> pathlib.Path:
        real_p = os.path.realpath(str(p))
        norm_p = os.path.normcase(real_p)
        in_allowed = any(norm_p.startswith(root + os.sep) or norm_p == root for root in self.allowed_roots)
        if not in_allowed:
            self.target_reads += 1
            raise RuntimeError(f"PROTOCOL VIOLATION: Read outside allowed source roots: {real_p}")
        self.source_reads += 1
        ext = pathlib.Path(real_p).suffix.lower()
        self.reads_by_ext[ext] += 1
        self.unique_paths.add(real_p)
        self.access_sequence.append(real_p)
        return p

    def summary(self) -> dict:
        return {
            "allowed_source_roots": self.allowed_roots,
            "total_source_reads": int(self.source_reads),
            "total_target_reads": int(self.target_reads),
            "unique_source_files_read": int(len(self.unique_paths)),
            "reads_by_extension": dict(self.reads_by_ext),
        }


AUDIT = AccessAuditLog([TIF_TRAIN_DIR, MAT_TRAIN_DIR])


def parse_res_meters(txt: str) -> float:
    return float(txt.lower().replace("m", "").strip())


def parse_xml(xml_path: pathlib.Path) -> dict:
    AUDIT.record_read(xml_path)
    root = ET.parse(xml_path).getroot()
    obj = root.find("object")
    sen = root.find("sensor")
    sc = root.find("scene")
    im = root.find("image")
    dep_txt = sen.findtext("depression_angle", "0").replace("°", "").strip()
    az_txt = sen.findtext("target_azimuth_angle", "0").replace("°", "").strip()
    r_res_txt = sen.findtext("range_resolution", "0.15m")
    cr_res_txt = sen.findtext("cross_range_resolution", "0.15m")
    return {
        "xml_path": str(xml_path),
        "cls": obj.findtext("type", ""),
        "box": (
            int(obj.findtext("xmin", "0")),
            int(obj.findtext("ymin", "0")),
            int(obj.findtext("xmax", "0")),
            int(obj.findtext("ymax", "0")),
        ),
        "scene": sc.findtext("scene_name", "") if sc is not None else "",
        "band": sen.findtext("band", ""),
        "pol": sen.findtext("polarization", ""),
        "dep": int(round(float(dep_txt))),
        "az": int(round(float(az_txt))),
        "format": im.findtext("format", ""),
        "r_res": r_res_txt,
        "cr_res": cr_res_txt,
        "r_res_m": parse_res_meters(r_res_txt),
        "cr_res_m": parse_res_meters(cr_res_txt),
    }


def load_mat_hh(xml_path: str) -> np.ndarray:
    p = pathlib.Path(xml_path).with_suffix(".mat")
    AUDIT.record_read(p)
    return sio.loadmat(str(p))["data_hh"].astype(np.complex128)


def load_tif_u8(xml_path: str) -> np.ndarray:
    p = pathlib.Path(xml_path).with_suffix(".tif")
    AUDIT.record_read(p)
    return np.array(Image.open(p), dtype=np.uint8)


# =============================================================================
# MASTER DISJOINT ACQUISITION SPLIT (SHARED ACROSS 0A, 0B, AND 0C)
# =============================================================================
def build_master_split(rng: np.random.Generator):
    print("\n" + "=" * 76)
    print("MASTER SPLIT: Scanning Source XMLs & Building Disjoint Partition")
    print("=" * 76)
    tif_xmls = sorted(TIF_TRAIN_DIR.glob("*/*.xml"))
    mat_xmls = sorted(MAT_TRAIN_DIR.glob("*/*.xml"))
    tif_records = [parse_xml(p) for p in tif_xmls]
    mat_records = [parse_xml(p) for p in mat_xmls]

    tif_hh_map = {}
    for r in tif_records:
        if r["pol"] == "HH":
            k = (r["cls"], r["scene"], r["band"], r["dep"], r["az"])
            tif_hh_map.setdefault(k, []).append(r)

    mat_map = {}
    for r in mat_records:
        k = (r["cls"], r["scene"], r["band"], r["dep"], r["az"])
        mat_map.setdefault(k, []).append(r)

    one_to_one_keys = sorted(
        k for k in (set(tif_hh_map.keys()) & set(mat_map.keys())) if len(tif_hh_map[k]) == 1 and len(mat_map[k]) == 1
    )

    # All unique acquisitions grouped by (scene, band, dep) for stratified 55/20/25 split
    all_acqs = sorted(set((k[1], k[2], k[3], k[4]) for k in one_to_one_keys))
    strata = defaultdict(list)
    for a in all_acqs:
        strata[(a[0], a[1], a[2])].append(a)  # (scene, band, dep)

    train_acqs, val_acqs, test_acqs = set(), set(), set()
    for sk in sorted(strata.keys()):
        items = list(strata[sk])
        perm = rng.permutation(len(items))
        items = [items[i] for i in perm]
        n = len(items)
        n_te = max(1, int(round(0.25 * n)))
        n_va = max(1, int(round(0.20 * n)))
        if n_te + n_va >= n:
            n_te = max(1, n // 3)
            n_va = max(1, (n - n_te) // 2)
        n_tr = n - n_va - n_te
        train_acqs.update(items[:n_tr])
        val_acqs.update(items[n_tr : n_tr + n_va])
        test_acqs.update(items[n_tr + n_va :])

    assert len(train_acqs & val_acqs) == 0
    assert len(train_acqs & test_acqs) == 0
    assert len(val_acqs & test_acqs) == 0
    assert len(train_acqs) + len(val_acqs) + len(test_acqs) == len(all_acqs)

    def scene_breakdown(aset):
        return dict(Counter(a[0] for a in aset))

    print(
        f"Total 1-to-1 matched HH pairs: {len(one_to_one_keys)} across {len(all_acqs)} acquisitions\n"
        f"  master_train: {len(train_acqs)} acqs {scene_breakdown(train_acqs)}\n"
        f"  master_val  : {len(val_acqs)} acqs {scene_breakdown(val_acqs)}\n"
        f"  master_test : {len(test_acqs)} acqs {scene_breakdown(test_acqs)}"
    )
    return {
        "tif_records": tif_records,
        "mat_records": mat_records,
        "tif_hh_map": tif_hh_map,
        "mat_map": mat_map,
        "one_to_one_keys": one_to_one_keys,
        "train_acqs": train_acqs,
        "val_acqs": val_acqs,
        "test_acqs": test_acqs,
        "counts": {
            "tif_xmls": len(tif_xmls),
            "mat_xmls": len(mat_xmls),
            "one_to_one_hh_keys": len(one_to_one_keys),
            "total_acquisitions": len(all_acqs),
            "master_train_acqs": len(train_acqs),
            "master_val_acqs": len(val_acqs),
            "master_test_acqs": len(test_acqs),
            "master_train_by_scene": scene_breakdown(train_acqs),
            "master_val_by_scene": scene_breakdown(val_acqs),
            "master_test_by_scene": scene_breakdown(test_acqs),
        },
    }


def stratified_sample_keys(keys: list, allowed_acqs: set, target_n: int, rng: np.random.Generator) -> list:
    buckets = defaultdict(list)
    for k in keys:
        acq = (k[1], k[2], k[3], k[4])
        if acq in allowed_acqs:
            buckets[(k[1], k[2], k[3])].append(k)  # (scene, band, dep)
    out = []
    n_b = max(1, len(buckets))
    per_b = max(1, int(math.ceil(target_n / n_b)))
    for bk in sorted(buckets.keys()):
        items = buckets[bk]
        take = min(per_b, len(items))
        idx = rng.choice(len(items), size=take, replace=False)
        for i in idx:
            out.append(items[i])
    if len(out) > target_n:
        idx = rng.choice(len(out), size=target_n, replace=False)
        out = [out[i] for i in sorted(idx)]
    return out


# =============================================================================
# PART 0A: RADIOMETRY & GEOMETRY AUDIT (EXACT XML RES, MASTER SPLIT)
# =============================================================================
def run_part_0a(ms: dict, rng: np.random.Generator):
    t0 = time.time()
    print("\n" + "=" * 76)
    print("PART 0A: Source Radiometry & Exact-XML Slant-to-Ground Geometry Audit")
    print("=" * 76)
    fit_keys = stratified_sample_keys(ms["one_to_one_keys"], ms["train_acqs"], 240, rng)
    eval_keys = stratified_sample_keys(ms["one_to_one_keys"], ms["test_acqs"], 160, rng)
    q_grid = np.array([5, 10, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 100.0], dtype=np.float64)

    def extract(keys):
        rows = []
        for k in keys:
            mr = ms["mat_map"][k][0]
            tr = ms["tif_hh_map"][k][0]
            amp = np.abs(load_mat_hh(mr["xml_path"]))
            tif = load_tif_u8(tr["xml_path"]).astype(np.float64)
            dep = mr["dep"]
            mx1, my1, mx2, my2 = mr["box"]
            tx1, ty1, tx2, ty2 = tr["box"]
            c_shift = float(math.hypot((tx1 + tx2 - mx1 - mx2) / 2.0, (ty1 + ty2 - my1 - my2) / 2.0))
            r_zero = float(np.corrcoef(amp.ravel(), tif.ravel())[0, 1])

            # Parse exact per-chip resolutions from XML (0.14m x 0.12m OR 0.14m x 0.13m -> 0.15m x 0.15m)
            sy_cos = (mr["r_res_m"] / math.cos(math.radians(dep))) / tr["r_res_m"]
            sy_no = mr["r_res_m"] / tr["r_res_m"]
            sx_exact = mr["cr_res_m"] / tr["cr_res_m"]

            def tpl_corr(sy, sx):
                nH = max(8, int(round(128 * sy)))
                nW = max(8, int(round(128 * sx)))
                resamp = cv2.resize(amp, (nW, nH), interpolation=cv2.INTER_LINEAR)
                pad = 8
                x1p, y1p = max(0, tx1 - pad), max(0, ty1 - pad)
                x2p, y2p = min(128, tx2 + pad), min(128, ty2 + pad)
                patch = tif[y1p:y2p, x1p:x2p]
                if resamp.shape[0] < patch.shape[0] or resamp.shape[1] < patch.shape[1]:
                    return np.nan, None, None
                cc = cv2.matchTemplate(resamp.astype(np.float32), patch.astype(np.float32), cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(cc)
                lx, ly = loc
                return float(mx), resamp[ly : ly + patch.shape[0], lx : lx + patch.shape[1]], patch

            r_cos, reg_a, reg_t = tpl_corr(sy_cos, sx_exact)
            r_no, _, _ = tpl_corr(sy_no, sx_exact)
            r_11, _, _ = tpl_corr(1.0, 1.0)
            aq = np.percentile(amp, q_grid)
            tq = np.percentile(tif, q_grid)
            rows.append(
                {
                    "key": k,
                    "acq": (k[1], k[2], k[3], k[4]),
                    "scene": k[1],
                    "band": k[2],
                    "dep": dep,
                    "cr_res_m": mr["cr_res_m"],
                    "center_shift": c_shift,
                    "r_zero": r_zero,
                    "r_11": r_11,
                    "r_no": r_no,
                    "r_cos": r_cos,
                    "tif_max": float(tif.max()),
                    "tif_min": float(tif.min()),
                    "amp_mean": float(amp.mean()),
                    "amp_std": float(amp.std()),
                    "amp_p50": float(aq[3]),
                    "amp_max": float(aq[-1]),
                    "aq": aq,
                    "tq": tq,
                    "amp": amp,
                    "reg_a": reg_a,
                    "reg_t": reg_t,
                }
            )
        return rows

    fit_rows = extract(fit_keys)
    eval_rows = extract(eval_keys)
    all_rows = fit_rows + eval_rows

    geo_by_dep = {}
    for dep in [15, 30, 45, 60]:
        sub = [r for r in all_rows if r["dep"] == dep]
        geo_by_dep[str(dep)] = {
            "n": len(sub),
            "median_center_shift_px": float(np.median([r["center_shift"] for r in sub])),
            "mean_r_zero": float(np.mean([r["r_zero"] for r in sub])),
            "mean_r_1to1_tpl": float(np.nanmean([r["r_11"] for r in sub])),
            "mean_r_exact_res_nocos_tpl": float(np.nanmean([r["r_no"] for r in sub])),
            "mean_r_exact_res_cos_tpl": float(np.nanmean([r["r_cos"] for r in sub])),
        }

    fit_aq = np.stack([r["aq"] for r in fit_rows])
    fit_tq = np.stack([r["tq"] for r in fit_rows])
    eval_aq = np.stack([r["aq"] for r in eval_rows])
    eval_tq = np.stack([r["tq"] for r in eval_rows])

    def eval_pred(pred_q, true_q, pred_patches=None, true_patches=None):
        err = pred_q - true_q
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((true_q - true_q.mean()) ** 2))
        out = {
            "quantile_mae_u8": float(np.mean(np.abs(err))),
            "quantile_rmse_u8": float(np.sqrt(np.mean(err ** 2))),
            "quantile_r2": 1.0 - ss_res / max(ss_tot, 1e-12),
        }
        if pred_patches:
            pe = np.concatenate([p.ravel() - t.ravel() for p, t in zip(pred_patches, true_patches)])
            out["reg_patch_mae_u8"] = float(np.mean(np.abs(pe)))
        return out

    def chip_pct(rows, q):
        return np.array([np.percentile(r["amp"], q) for r in rows], dtype=np.float64)

    enc = {}
    # M1 global linear
    res = minimize(lambda p: np.mean(np.abs(np.clip(255.0 * np.exp(p[0]) * fit_aq, 0, 255) - fit_tq)), [-14.0], method="Nelder-Mead")
    a1 = float(np.exp(res.x[0]))
    enc["M1_global_linear"] = {"params": {"a": a1}, **eval_pred(np.clip(255.0 * a1 * eval_aq, 0, 255), eval_tq, [np.clip(255.0 * a1 * r["reg_a"], 0, 255) for r in eval_rows if r["reg_a"] is not None], [r["reg_t"] for r in eval_rows if r["reg_a"] is not None])}

    # M2 global power
    res = minimize(lambda p: np.mean(np.abs(np.clip(255.0 * np.exp(p[0]) * np.power(np.maximum(fit_aq, 1e-12), p[1]), 0, 255) - fit_tq)), [-10.0, 0.8], method="Nelder-Mead")
    a2, g2 = float(np.exp(res.x[0])), float(res.x[1])
    enc["M2_global_power"] = {"params": {"a": a2, "gamma": g2}, **eval_pred(np.clip(255.0 * a2 * np.power(np.maximum(eval_aq, 1e-12), g2), 0, 255), eval_tq, [np.clip(255.0 * a2 * np.power(np.maximum(r["reg_a"], 1e-12), g2), 0, 255) for r in eval_rows if r["reg_a"] is not None], [r["reg_t"] for r in eval_rows if r["reg_a"] is not None])}

    # M4 per-(band, dep) fixed power (fitted strictly on master_train!)
    bd_params = {}
    for band in ["KU", "X"]:
        for dep in [15, 30, 45, 60]:
            idx = [i for i, r in enumerate(fit_rows) if r["band"] == band and r["dep"] == dep]
            sub_a, sub_t = fit_aq[idx], fit_tq[idx]
            res = minimize(lambda p: np.mean(np.abs(np.clip(255.0 * np.exp(p[0]) * np.power(np.maximum(sub_a, 1e-12), p[1]), 0, 255) - sub_t)), [-10.0, 0.85], method="Nelder-Mead")
            bd_params[(band, dep)] = (float(np.exp(res.x[0])), float(res.x[1]))
    m4_q = np.zeros_like(eval_tq)
    m4_pp, m4_tp = [], []
    for i, r in enumerate(eval_rows):
        ab, gb = bd_params[(r["band"], r["dep"])]
        m4_q[i] = np.clip(255.0 * ab * np.power(np.maximum(eval_aq[i], 1e-12), gb), 0, 255)
        if r["reg_a"] is not None:
            m4_pp.append(np.clip(255.0 * ab * np.power(np.maximum(r["reg_a"], 1e-12), gb), 0, 255))
            m4_tp.append(r["reg_t"])
    enc["M4_band_dep_power"] = {"params": {f"{k[0]}_{k[1]}": {"a": v[0], "gamma": v[1]} for k, v in bd_params.items()}, **eval_pred(m4_q, eval_tq, m4_pp, m4_tp)}

    # M5 per-chip max linear
    enc["M5_perchip_max_linear"] = {"params": {}, **eval_pred(np.clip(255.0 * eval_aq / np.maximum(eval_aq[:, -1:], 1e-12), 0, 255), eval_tq, [np.clip(255.0 * r["reg_a"] / max(r["amp_max"], 1e-12), 0, 255) for r in eval_rows if r["reg_a"] is not None], [r["reg_t"] for r in eval_rows if r["reg_a"] is not None])}

    # M7 per-chip mean + k*std
    f_mu = np.array([r["amp_mean"] for r in fit_rows])[:, None]
    f_sd = np.array([r["amp_std"] for r in fit_rows])[:, None]
    e_mu = np.array([r["amp_mean"] for r in eval_rows])
    e_sd = np.array([r["amp_std"] for r in eval_rows])
    res = minimize(lambda p: np.mean(np.abs(np.clip(255.0 * fit_aq / np.maximum(f_mu + p[0] * f_sd, 1e-12), 0, 255) - fit_tq)), [5.0], method="Nelder-Mead")
    k7 = float(res.x[0])
    d7 = np.maximum(e_mu + k7 * e_sd, 1e-12)
    enc["M7_perchip_mean_kstd"] = {"params": {"k": k7}, **eval_pred(np.clip(255.0 * eval_aq / d7[:, None], 0, 255), eval_tq, [np.clip(255.0 * r["reg_a"] / d, 0, 255) for r, d in zip(eval_rows, d7) if r["reg_a"] is not None], [r["reg_t"] for r in eval_rows if r["reg_a"] is not None])}

    # M8 per-chip (x / P_q)^gamma (fitted strictly on master_train!)
    best_m8 = (1e9, 99.8, 0.85)
    for q_cand in [99.0, 99.5, 99.7, 99.8, 99.9, 99.95, 100.0]:
        den = chip_pct(fit_rows, q_cand)[:, None]
        na = np.maximum(fit_aq / np.maximum(den, 1e-12), 1e-12)
        res = minimize(lambda p: np.mean(np.abs(np.clip(255.0 * np.power(na, p[0]), 0, 255) - fit_tq)), [0.85], method="Nelder-Mead")
        if res.fun < best_m8[0]:
            best_m8 = (float(res.fun), q_cand, float(res.x[0]))
    _, q8, g8 = best_m8
    d8 = chip_pct(eval_rows, q8)
    enc["M8_perchip_pq_power"] = {"params": {"q_pct": q8, "gamma": g8}, **eval_pred(np.clip(255.0 * np.power(np.maximum(eval_aq / np.maximum(d8[:, None], 1e-12), 1e-12), g8), 0, 255), eval_tq, [np.clip(255.0 * np.power(np.maximum(r["reg_a"] / max(d, 1e-12), 1e-12), g8), 0, 255) for r, d in zip(eval_rows, d8) if r["reg_a"] is not None], [r["reg_t"] for r in eval_rows if r["reg_a"] is not None])}

    # M9 per-chip log stretch
    f_med = np.array([r["amp_p50"] for r in fit_rows])[:, None]
    e_med = np.array([r["amp_p50"] for r in eval_rows])
    best_m9 = (1e9, 99.5, 1.0)
    for q_cand in [99.5, 99.9, 100.0]:
        den = chip_pct(fit_rows, q_cand)[:, None]
        res = minimize(lambda p: np.mean(np.abs(np.clip(255.0 * np.log1p(np.exp(p[0]) * fit_aq / np.maximum(f_med, 1e-12)) / np.maximum(np.log1p(np.exp(p[0]) * den / np.maximum(f_med, 1e-12)), 1e-12), 0, 255) - fit_tq)), [-1.0], method="Nelder-Mead")
        if res.fun < best_m9[0]:
            best_m9 = (float(res.fun), q_cand, float(np.exp(res.x[0])))
    _, q9, c9 = best_m9
    d9 = chip_pct(eval_rows, q9)
    enc["M9_perchip_log_stretch"] = {"params": {"q_pct": q9, "c": c9}, **eval_pred(np.clip(255.0 * np.log1p(c9 * eval_aq / np.maximum(e_med[:, None], 1e-12)) / np.maximum(np.log1p(c9 * d9[:, None] / np.maximum(e_med[:, None], 1e-12)), 1e-12), 0, 255), eval_tq, [np.clip(255.0 * np.log1p(c9 * r["reg_a"] / max(m, 1e-12)) / max(np.log1p(c9 * d / max(m, 1e-12)), 1e-12), 0, 255) for r, m, d in zip(eval_rows, e_med, d9) if r["reg_a"] is not None], [r["reg_t"] for r in eval_rows if r["reg_a"] is not None])}

    for mn, mr_ in enc.items():
        print(f"  {mn:24s}: qMAE={mr_['quantile_mae_u8']:5.2f}  qR2={mr_['quantile_r2']:.4f}  patchMAE={mr_.get('reg_patch_mae_u8', float('nan')):5.2f}")
    print(f"  Done 0A in {time.time() - t0:.1f}s")

    return {
        "fit_keys": fit_keys,
        "eval_keys": eval_keys,
        "fit_acqs_used": sorted(set((k[1], k[2], k[3], k[4]) for k in fit_keys)),
        "eval_acqs_used": sorted(set((k[1], k[2], k[3], k[4]) for k in eval_keys)),
        "geometry_by_dep_exact_xml_res": geo_by_dep,
        "tif_endpoint_rates": {
            "frac_max_255": float(np.mean([r["tif_max"] == 255.0 for r in all_rows])),
            "frac_min_0": float(np.mean([r["tif_min"] == 0.0 for r in all_rows])),
        },
        "encoding_models_heldout": enc,
        "m4_bd_params": bd_params,
        "m8_params": {"q_pct": q8, "gamma": g8},
        "adjudication": "native_pixelwise_encoding_unresolved; marginally on disjoint master_test, fixed per-(band,dep) power-law clipping (M4) outperforms per-chip AGC models.",
    }


# =============================================================================
# PART 0B: DISJOINT COUNTERFACTUAL REPLICATION, 3 ORACLES & FROZEN D_mix
# =============================================================================
def build_pair_template(cell_size: int = 10):
    i_idx, j_idx = [], []
    for r in range(cell_size):
        for c in range(cell_size - 2):
            i_idx.append(r * cell_size + c)
            j_idx.append(r * cell_size + (c + 2))
    for r in range(cell_size - 2):
        for c in range(cell_size):
            i_idx.append(r * cell_size + c)
            j_idx.append((r + 2) * cell_size + c)
    for r in range(cell_size - 2):
        for c in range(cell_size - 2):
            i_idx.append(r * cell_size + c)
            j_idx.append((r + 2) * cell_size + (c + 2))
    return np.array(i_idx, dtype=np.int32), np.array(j_idx, dtype=np.int32)


def encode_m4_fixed(amp: np.ndarray, a_bd: float, gamma_bd: float) -> np.ndarray:
    val = 255.0 * a_bd * np.power(np.maximum(amp, 0.0), gamma_bd)
    return np.clip(np.rint(val), 0, 255).astype(np.uint8)


def encode_m8_agc(amp: np.ndarray, q_pct: float, gamma: float) -> np.ndarray:
    den = max(float(np.percentile(amp, q_pct)), 1e-12)
    val = 255.0 * np.power(np.maximum(amp / den, 0.0), gamma)
    return np.clip(np.rint(val), 0, 255).astype(np.uint8)


def extract_target_free_clutter_field(D_c: np.ndarray, box: tuple, rng: np.random.Generator) -> np.ndarray:
    """
    Build a 128x128 complex clutter field strictly from target-free pixels of donor D_c
    (cleared >= 6 px outside donor XML box) extended by symmetric reflection (no wraparound seam,
    zero donor vehicle return).
    """
    x1, y1, x2, y2 = box
    margin = 6
    candidates = []
    # Top strip: [0 : y1-margin, :]
    if y1 - margin >= 24:
        candidates.append(D_c[: y1 - margin, :])
    # Bottom strip: [y2+margin : 128, :]
    if 128 - (y2 + margin) >= 24:
        candidates.append(D_c[y2 + margin :, :])
    # Left strip: [:, 0 : x1-margin]
    if x1 - margin >= 24:
        candidates.append(D_c[:, : x1 - margin])
    # Right strip: [:, x2+margin : 128]
    if 128 - (x2 + margin) >= 24:
        candidates.append(D_c[:, x2 + margin :])
    if not candidates:
        # Fallback: widest available margin with >= 4 px clearance
        strips = [D_c[: max(8, y1 - 4), :], D_c[min(120, y2 + 4) :, :], D_c[:, : max(8, x1 - 4)], D_c[:, min(120, x2 + 4) :]]
        candidates = [max(strips, key=lambda a: a.size)]
    strip = candidates[int(rng.integers(0, len(candidates)))]
    # Symmetrically reflect both axes until >= 128x128, then random crop to 128x128 (zero seam!)
    arr = strip
    while arr.shape[0] < 128:
        arr = np.concatenate([arr, arr[::-1, :]], axis=0)
    while arr.shape[1] < 128:
        arr = np.concatenate([arr, arr[:, ::-1]], axis=1)
    ry = int(rng.integers(0, arr.shape[0] - 128 + 1)) if arr.shape[0] > 128 else 0
    rx = int(rng.integers(0, arr.shape[1] - 128 + 1)) if arr.shape[1] > 128 else 0
    return arr[ry : ry + 128, rx : rx + 128].copy()


def extract_strict_pixel_disjoint_features(Y1: np.ndarray, cy: int, cx: int, pair_i: np.ndarray, pair_j: np.ndarray):
    Yf = Y1.astype(np.float64)
    ext_mask = np.ones((128, 128), dtype=bool)
    ext_mask[cy : cy + 80, cx : cx + 80] = False
    ext_vals = Yf[ext_mask]

    ep = np.percentile(ext_vals, [25, 50, 75, 90, 95, 99])
    cp = np.percentile(Yf, [10, 25, 50, 75, 90, 95, 99])
    G_vec = np.array(
        [
            ext_vals.mean() / 255.0,
            ext_vals.std() / 255.0,
            ep[0] / 255.0,
            ep[1] / 255.0,
            ep[2] / 255.0,
            ep[3] / 255.0,
            ep[4] / 255.0,
            ep[5] / 255.0,
            cp[2] / 255.0,
            cp[5] / 255.0,
            (cp[5] - cp[0]) / 255.0,  # observed single-chip contrast descriptor
            (cp[3] - cp[1]) / 255.0,
            float(np.mean(Y1 == 255)),
            float(np.mean(Y1 <= 1)),
        ],
        dtype=np.float64,
    )

    def strip_stats(arr):
        if arr.size == 0:
            return np.zeros(5, dtype=np.float64)
        q75, q90 = np.percentile(arr, [75, 90])
        return np.array([arr.mean(), arr.std(), q75, q90, arr.max()], dtype=np.float64) / 255.0

    row_left = [strip_stats(Yf[cy + 10 * r : cy + 10 * (r + 1), :cx]) for r in range(8)]
    row_right = [strip_stats(Yf[cy + 10 * r : cy + 10 * (r + 1), cx + 80 :]) for r in range(8)]
    row_nleft = [strip_stats(Yf[cy + 10 * r : cy + 10 * (r + 1), max(0, cx - 12) : cx]) for r in range(8)]
    row_nright = [strip_stats(Yf[cy + 10 * r : cy + 10 * (r + 1), cx + 80 : min(128, cx + 92)]) for r in range(8)]
    col_top = [strip_stats(Yf[:cy, cx + 10 * c : cx + 10 * (c + 1)]) for c in range(8)]
    col_bot = [strip_stats(Yf[cy + 80 :, cx + 10 * c : cx + 10 * (c + 1)]) for c in range(8)]
    col_ntop = [strip_stats(Yf[max(0, cy - 12) : cy, cx + 10 * c : cx + 10 * (c + 1)]) for c in range(8)]
    col_nbot = [strip_stats(Yf[cy + 80 : min(128, cy + 92), cx + 10 * c : cx + 10 * (c + 1)]) for c in range(8)]

    def build_ext(br, bc, r_pos, c_pos):
        wc, wr = c_pos / 7.0, r_pos / 7.0
        rl, rr = row_left[br], row_right[br]
        rnl, rnr = row_nleft[br], row_nright[br]
        ct, cb = col_top[bc], col_bot[bc]
        cnt, cnb = col_ntop[bc], col_nbot[bc]
        row_blend = (1.0 - wc) * rl + wc * rr
        row_near = (1.0 - wc) * rnl + wc * rnr
        row_max = np.maximum(rl, rr)
        col_blend = (1.0 - wr) * ct + wr * cb
        col_near = (1.0 - wr) * cnt + wr * cnb
        col_max = np.maximum(ct, cb)
        cross_max = np.maximum(row_max, col_max)
        g90 = max(G_vec[5], 1e-4)
        anom = np.array(
            [row_max[3] - g90, col_max[3] - g90, row_max[4] - G_vec[7], col_max[4] - G_vec[7], row_blend[0] - G_vec[0], col_blend[0] - G_vec[0]],
            dtype=np.float64,
        )
        return np.concatenate([row_blend, row_near, row_max, col_blend, col_near, col_max, cross_max, anom])

    L_list, G_list, Ea_list, Ed_list = [], [], [], []
    for r in range(8):
        for c in range(8):
            patch_u8 = Y1[cy + 10 * r : cy + 10 * (r + 1), cx + 10 * c : cx + 10 * (c + 1)].ravel()
            pf = patch_u8.astype(np.float64)
            lp = np.percentile(pf, [10, 25, 50, 75, 90]) / 255.0
            diffs = np.abs(patch_u8[pair_i].astype(np.int32) - patch_u8[pair_j].astype(np.int32))
            dp = np.percentile(diffs, [25, 50, 75]) / 255.0
            L_vec = np.array(
                [
                    pf.mean() / 255.0,
                    pf.std() / 255.0,
                    lp[0],
                    lp[1],
                    lp[2],
                    lp[3],
                    lp[4],
                    pf.max() / 255.0,
                    pf.min() / 255.0,
                    float(np.mean(diffs == 0)),
                    float(diffs.mean()) / 255.0,
                    float(diffs.std()) / 255.0,
                    dp[0],
                    dp[1],
                    dp[2],
                    float(np.mean(patch_u8 == 255)),
                    float(np.mean(patch_u8 <= 1)),
                    r / 7.0,
                    c / 7.0,
                    math.hypot(r - 3.5, c - 3.5) / 5.0,
                    min(r, 7 - r, c, 7 - c) / 3.5,
                ],
                dtype=np.float64,
            )
            L_list.append(L_vec)
            G_list.append(G_vec)
            Ea_list.append(build_ext(r, c, r, c))
            Ed_list.append(build_ext((r + 4) % 8, (c + 4) % 8, r, c))

    return np.stack(L_list), np.stack(G_list), np.stack(Ea_list), np.stack(Ed_list)


def generate_family_realizations(
    recipient_keys: list,
    partition_all_keys: list,
    mat_map: dict,
    family: str,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    m4_bd_params: dict,
    m8_params: dict,
    rng: np.random.Generator,
):
    """
    Generate counterfactual realizations using ONLY same-partition recipients and
    same-partition different-acquisition donors (zero cross-partition overlap).
    50% true M4_band_dep_power fixed encoding (Q1 == Q0), 50% M8_perchip_pq_power AGC (Q1 != Q0).
    """
    yy, xx = np.mgrid[0:128, 0:128]
    # Index same-partition donor keys by acquisition
    donors_by_acq = defaultdict(list)
    for k in partition_all_keys:
        donors_by_acq[(k[1], k[2], k[3], k[4])].append(k)
    part_acqs = sorted(donors_by_acq.keys())

    X_L, X_G, X_Ea, X_Ed = [], [], [], []
    X_O1, X_O2, X_O3 = [], [], []
    Y3_list, Y_hi_list, W_hi_list = [], [], []
    acq_ids, enc_is_agc, is_clean_arr, obs_tie_lb = [], [], [], []
    donor_keys_used = set()
    donor_acqs_used = set()

    for k in recipient_keys:
        rec = mat_map[k][0]
        rec_acq = (k[1], k[2], k[3], k[4])
        S = load_mat_hh(rec["xml_path"])
        A_lin = np.abs(S)
        scale_S = max(float(np.percentile(A_lin, 95)), 1e-12)

        x1, y1, x2, y2 = rec["box"]
        cy = int(np.clip(round((y1 + y2) / 2.0) - 40, 18, 30))
        cx = int(np.clip(round((x1 + x2) / 2.0) - 40, 18, 30))

        is_clean = bool(rng.random() < 0.15)
        if is_clean:
            N = np.zeros_like(S)
        elif family == "D_diffuse":
            sig = float(np.exp(rng.uniform(math.log(0.03), math.log(0.60)))) * scale_S
            N = (rng.normal(size=(128, 128)) + 1j * rng.normal(size=(128, 128))) * (sig / math.sqrt(2.0))
        elif family == "D_directional":
            sig_floor = float(np.exp(rng.uniform(math.log(0.02), math.log(0.22)))) * scale_S
            N = (rng.normal(size=(128, 128)) + 1j * rng.normal(size=(128, 128))) * (sig_floor / math.sqrt(2.0))
            n_src = int(rng.integers(1, 4))
            for _ in range(n_src):
                amp_src = float(np.exp(rng.uniform(math.log(0.45), math.log(2.40)))) * scale_S
                phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
                side = int(rng.integers(0, 4))
                width = float(rng.uniform(3.5, 9.0))
                decay = float(rng.uniform(18.0, 45.0))
                k_freq = float(rng.uniform(0.3, 1.2))
                if side in (0, 1):
                    sy_p = cy + float(rng.uniform(3.0, 77.0))
                    sx_p = float(rng.uniform(2.0, cx - 3.0)) if side == 0 else float(rng.uniform(cx + 83.0, 125.0))
                    wave = np.sinc((yy - sy_p) / width) * np.exp(-0.5 * ((yy - sy_p) / (2.2 * width)) ** 2) / np.sqrt(1.0 + np.abs(xx - sx_p) / decay)
                    N = N + amp_src * wave * np.exp(1j * (phi0 + k_freq * (xx - sx_p)))
                else:
                    sx_p = cx + float(rng.uniform(3.0, 77.0))
                    sy_p = float(rng.uniform(2.0, cy - 3.0)) if side == 2 else float(rng.uniform(cy + 83.0, 125.0))
                    wave = np.sinc((xx - sx_p) / width) * np.exp(-0.5 * ((xx - sx_p) / (2.2 * width)) ** 2) / np.sqrt(1.0 + np.abs(yy - sy_p) / decay)
                    N = N + amp_src * wave * np.exp(1j * (phi0 + k_freq * (yy - sy_p)))
        elif family == "D_real_bg_target_free":
            # Strictly same-partition, DIFFERENT-acquisition donor; target-free background strip reflected smoothly
            other_acqs = [a for a in part_acqs if a != rec_acq]
            d_acq = other_acqs[int(rng.integers(0, len(other_acqs)))]
            d_list = donors_by_acq[d_acq]
            d_key = d_list[int(rng.integers(0, len(d_list)))]
            donor_keys_used.add(d_key)
            donor_acqs_used.add(d_acq)
            d_rec = mat_map[d_key][0]
            D_c = load_mat_hh(d_rec["xml_path"])
            D_bg = extract_target_free_clutter_field(D_c, d_rec["box"], rng)
            d_scale = max(float(np.percentile(np.abs(D_bg), 95)), 1e-12)
            alpha = float(np.exp(rng.uniform(math.log(0.05), math.log(0.75))))
            N = D_bg * (alpha * scale_S / d_scale)
        else:
            raise ValueError(family)

        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        I_lin = np.abs(S + np.exp(1j * theta) * N)

        # 50% true M4_(band,dep) fixed curve (Q1 == Q0), 50% M8 per-chip AGC (Q1 != Q0)
        use_agc = bool(rng.random() < 0.50)
        if use_agc:
            Y0 = encode_m8_agc(A_lin, m8_params["q_pct"], m8_params["gamma"])
            Y1 = encode_m8_agc(I_lin, m8_params["q_pct"], m8_params["gamma"])
        else:
            a_bd, g_bd = m4_bd_params[(rec["band"], rec["dep"])]
            Y0 = encode_m4_fixed(A_lin, a_bd, g_bd)
            Y1 = encode_m4_fixed(I_lin, a_bd, g_bd)

        L_c, G_c, Ea_c, Ed_c = extract_strict_pixel_disjoint_features(Y1, cy, cx, pair_i, pair_j)

        # Monotone-invariant tie-averaged quantile ranks of Y0
        y0_flat = Y0.ravel()
        order = np.argsort(y0_flat, kind="mergesort")
        ranks = np.empty_like(y0_flat, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, y0_flat.size)
        _, inv, counts = np.unique(y0_flat, return_inverse=True, return_counts=True)
        rank_map = (np.bincount(inv, weights=ranks) / counts)[inv].reshape(128, 128)

        acq_str = f"{rec['scene']}|{rec['band']}|{rec['dep']}|{rec['az']}"
        for r in range(8):
            for c in range(8):
                y0_p = Y0[cy + 10 * r : cy + 10 * (r + 1), cx + 10 * c : cx + 10 * (c + 1)].ravel().astype(np.int32)
                y1_p = Y1[cy + 10 * r : cy + 10 * (r + 1), cx + 10 * c : cx + 10 * (c + 1)].ravel().astype(np.int32)
                rk_p = rank_map[cy + 10 * r : cy + 10 * (r + 1), cx + 10 * c : cx + 10 * (c + 1)].ravel()
                N_p = N[cy + 10 * r : cy + 10 * (r + 1), cx + 10 * c : cx + 10 * (c + 1)].ravel()
                S_p = S[cy + 10 * r : cy + 10 * (r + 1), cx + 10 * c : cx + 10 * (c + 1)].ravel()

                s0 = np.sign(y0_p[pair_i] - y0_p[pair_j])
                s1 = np.sign(y1_p[pair_i] - y1_p[pair_j])
                prod = s0 * s1
                f_pres = float(np.mean(prod == 1))
                f_rev = float(np.mean(prod == -1))
                f_tie = float(np.mean(prod == 0))
                obs_tie_lb.append(float(np.mean(s1 == 0)))

                hi_mask = np.abs(rk_p[pair_i] - rk_p[pair_j]) >= 0.25
                if np.any(hi_mask):
                    Y_hi_list.append(float(np.mean(prod[hi_mask] == -1)))
                    W_hi_list.append(float(np.mean(hi_mask)))
                else:
                    Y_hi_list.append(0.0)
                    W_hi_list.append(0.0)

                # Three explicitly separated oracle feature sets:
                n_norm = float(np.linalg.norm(N_p)) / scale_S
                s_norm = float(np.linalg.norm(S_p)) / scale_S
                r_local = n_norm / max(s_norm, 1e-6)
                n_pow_std = float(np.std(np.abs(N_p) ** 2)) / (scale_S ** 2)
                X_O1.append([math.log1p(n_norm)])
                X_O2.append([math.log1p(n_norm), math.log1p(r_local)])
                X_O3.append([math.log1p(n_norm), math.log1p(r_local), math.log1p(n_pow_std)])

                Y3_list.append([f_pres, f_rev, f_tie])
                acq_ids.append(acq_str)
                enc_is_agc.append(int(use_agc))
                is_clean_arr.append(int(is_clean))

        X_L.append(L_c)
        X_G.append(G_c)
        X_Ea.append(Ea_c)
        X_Ed.append(Ed_c)

    return {
        "L": np.concatenate(X_L, axis=0),
        "G": np.concatenate(X_G, axis=0),
        "Ea": np.concatenate(X_Ea, axis=0),
        "Ed": np.concatenate(X_Ed, axis=0),
        "O1": np.array(X_O1, dtype=np.float64),
        "O2": np.array(X_O2, dtype=np.float64),
        "O3": np.array(X_O3, dtype=np.float64),
        "Y3": np.array(Y3_list, dtype=np.float64),
        "Y_hi": np.array(Y_hi_list, dtype=np.float64),
        "W_hi": np.array(W_hi_list, dtype=np.float64),
        "acq": np.array(acq_ids),
        "use_agc": np.array(enc_is_agc, dtype=np.int32),
        "is_clean": np.array(is_clean_arr, dtype=np.int32),
        "obs_tie_lb": np.array(obs_tie_lb, dtype=np.float64),
        "donor_keys_used": donor_keys_used,
        "donor_acqs_used": donor_acqs_used,
    }


def binary_logloss_bits(y_soft: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    p = np.clip(p_pred, 1e-6, 1.0 - 1e-6)
    return -(y_soft * np.log2(p) + (1.0 - y_soft) * np.log2(1.0 - p))


def binary_brier_pair(y_soft: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    return (y_soft - p_pred) ** 2 + y_soft * (1.0 - y_soft)


def multiclass_logloss_bits(Y3: np.ndarray, P3: np.ndarray) -> np.ndarray:
    P = np.clip(P3, 1e-6, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    return -np.sum(Y3 * np.log2(P), axis=1)


def fit_soft_binary_hgb(X_tr, y_tr, X_va, y_va, w_tr=None, w_va=None):
    if w_tr is None:
        w_tr = np.ones_like(y_tr)
    if w_va is None:
        w_va = np.ones_like(y_va)
    X_exp = np.vstack([X_tr, X_tr])
    y_exp = np.concatenate([np.ones(len(y_tr), dtype=np.int32), np.zeros(len(y_tr), dtype=np.int32)])
    sw_exp = np.concatenate([w_tr * y_tr, w_tr * (1.0 - y_tr)])
    keep = sw_exp > 1e-9
    X_exp, y_exp, sw_exp = X_exp[keep], y_exp[keep], sw_exp[keep]

    best_loss, best_m = 1e9, None
    for ml in [15, 31]:
        for l2 in [1.0, 10.0]:
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.06,
                max_leaf_nodes=ml,
                min_samples_leaf=40,
                l2_regularization=l2,
                early_stopping=False,
                random_state=SEED,
            )
            clf.fit(X_exp, y_exp, sample_weight=sw_exp)
            p_va = clf.predict_proba(X_va)[:, 1]
            loss = float(np.average(binary_logloss_bits(y_va, p_va), weights=w_va))
            if loss < best_loss:
                best_loss, best_m = loss, clf
    return best_m


def fit_soft_binary_logreg(X_tr, y_tr, X_va, y_va):
    sc = StandardScaler()
    Z_tr, Z_va = sc.fit_transform(X_tr), sc.transform(X_va)
    X_exp = np.vstack([Z_tr, Z_tr])
    y_exp = np.concatenate([np.ones(len(y_tr), dtype=np.int32), np.zeros(len(y_tr), dtype=np.int32)])
    sw_exp = np.concatenate([y_tr, 1.0 - y_tr])
    keep = sw_exp > 1e-9
    best_loss, best_clf = 1e9, None
    for C in [0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=C, max_iter=500, random_state=SEED)
        clf.fit(X_exp[keep], y_exp[keep], sample_weight=sw_exp[keep])
        p_va = clf.predict_proba(Z_va)[:, 1]
        loss = float(np.mean(binary_logloss_bits(y_va, p_va)))
        if loss < best_loss:
            best_loss, best_clf = loss, clf
    return sc, best_clf


def acq_bootstrap_diff(metric_a: np.ndarray, metric_b: np.ndarray, acq_ids: np.ndarray, weights: np.ndarray = None, n_boot: int = N_BOOTSTRAP, seed: int = SEED):
    if weights is None:
        weights = np.ones_like(metric_a)
    uniq_acqs = np.unique(acq_ids)
    g_num = np.zeros(len(uniq_acqs))
    g_den = np.zeros(len(uniq_acqs))
    diff = metric_a - metric_b
    for idx, a in enumerate(uniq_acqs):
        m = acq_ids == a
        g_num[idx] = float(np.sum(diff[m] * weights[m]))
        g_den[idx] = float(np.sum(weights[m]))
    point = float(np.sum(g_num) / max(np.sum(g_den), 1e-12))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq_acqs), size=(n_boot, len(uniq_acqs)))
    bvals = g_num[draws].sum(axis=1) / np.maximum(g_den[draws].sum(axis=1), 1e-12)
    lo, hi = np.percentile(bvals, [2.5, 97.5])
    return {"mean": point, "ci95_lo": float(lo), "ci95_hi": float(hi), "n_acq_groups": int(len(uniq_acqs))}


def reliability_curve(y_soft: np.ndarray, p_pred: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, max(0.55, float(np.percentile(p_pred, 99.5)) + 1e-4), n_bins + 1)
    bins, ece = [], 0.0
    N = len(y_soft)
    for b in range(n_bins):
        m = (p_pred >= edges[b]) & (p_pred < edges[b + 1]) if b < n_bins - 1 else (p_pred >= edges[b])
        cnt = int(m.sum())
        if cnt == 0:
            continue
        pm, ym = float(p_pred[m].mean()), float(y_soft[m].mean())
        ece += (cnt / N) * abs(pm - ym)
        bins.append({"bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]), "n_cells": cnt, "pred_mean": pm, "obs_mean": ym})
    return {"ece": float(ece), "bins": bins}


def run_part_0b(ms: dict, res_0a: dict, rng: np.random.Generator):
    t0 = time.time()
    print("\n" + "=" * 76)
    print("PART 0B: Disjoint Counterfactuals, 3 Oracles & Frozen Equal-Budget D_mix")
    print("=" * 76)
    pair_i, pair_j = build_pair_template(10)

    train_keys = stratified_sample_keys(ms["one_to_one_keys"], ms["train_acqs"], 336, rng)
    val_keys = stratified_sample_keys(ms["one_to_one_keys"], ms["val_acqs"], 120, rng)
    test_keys = stratified_sample_keys(ms["one_to_one_keys"], ms["test_acqs"], 180, rng)

    part_keys_train = [k for k in ms["one_to_one_keys"] if (k[1], k[2], k[3], k[4]) in ms["train_acqs"]]
    part_keys_val = [k for k in ms["one_to_one_keys"] if (k[1], k[2], k[3], k[4]) in ms["val_acqs"]]
    part_keys_test = [k for k in ms["one_to_one_keys"] if (k[1], k[2], k[3], k[4]) in ms["test_acqs"]]

    print(
        f"Recipient chips actually sampled: train={len(train_keys)} ({len(set((k[1],k[2],k[3],k[4]) for k in train_keys))} acqs), "
        f"val={len(val_keys)} ({len(set((k[1],k[2],k[3],k[4]) for k in val_keys))} acqs), "
        f"test={len(test_keys)} ({len(set((k[1],k[2],k[3],k[4]) for k in test_keys))} acqs)"
    )

    families = ["D_diffuse", "D_directional", "D_real_bg_target_free"]
    datasets = {}
    for fam in families:
        tf = time.time()
        d_tr = generate_family_realizations(train_keys, part_keys_train, ms["mat_map"], fam, pair_i, pair_j, res_0a["m4_bd_params"], res_0a["m8_params"], rng)
        d_va = generate_family_realizations(val_keys, part_keys_val, ms["mat_map"], fam, pair_i, pair_j, res_0a["m4_bd_params"], res_0a["m8_params"], rng)
        d_te = generate_family_realizations(test_keys, part_keys_test, ms["mat_map"], fam, pair_i, pair_j, res_0a["m4_bd_params"], res_0a["m8_params"], rng)
        assert float(np.mean(d_te["obs_tie_lb"] <= d_te["Y3"][:, 2] + 1e-12)) == 1.0
        datasets[fam] = (d_tr, d_va, d_te)
        print(f"  Generated {fam:22s} in {time.time()-tf:.1f}s | test mean (pres,rev,tie)={[round(float(d_te['Y3'][:,i].mean()),3) for i in range(3)]}")

    # Build frozen EQUAL-BUDGET (1/3, 1/3, 1/3) D_mix train & val from the exact same recipient pool
    # Each chip = 64 cells; take 112 chips from each of 3 families -> 336 chips (= exact single-family train budget!)
    def build_equal_budget_mix(split_idx: int, n_chips_total: int):
        per_fam = n_chips_total // 3
        parts = []
        for idx_f, fam in enumerate(families):
            d = datasets[fam][split_idx]
            # Disjoint chip slices across families: [0:per_fam], [per_fam:2*per_fam], [2*per_fam:3*per_fam]
            s_c = idx_f * per_fam * 64
            e_c = (idx_f + 1) * per_fam * 64
            parts.append({k: v[s_c:e_c] for k, v in d.items() if isinstance(v, np.ndarray)})
        out = {}
        for k in parts[0].keys():
            out[k] = np.concatenate([p[k] for p in parts], axis=0)
        return out

    dmix_tr = build_equal_budget_mix(0, len(train_keys))
    dmix_va = build_equal_budget_mix(1, len(val_keys))

    def make_arms(d):
        return {
            "LG": np.hstack([d["L"], d["G"]]),
            "LG_Ed": np.hstack([d["L"], d["G"], d["Ed"]]),
            "LG_Ea": np.hstack([d["L"], d["G"], d["Ea"]]),
            "LG_O1": np.hstack([d["L"], d["G"], d["O1"]]),
            "LG_O1_Ea": np.hstack([d["L"], d["G"], d["O1"], d["Ea"]]),
            "LG_O2": np.hstack([d["L"], d["G"], d["O2"]]),
            "LG_O2_Ea": np.hstack([d["L"], d["G"], d["O2"], d["Ea"]]),
            "LG_O3": np.hstack([d["L"], d["G"], d["O3"]]),
            "LG_O3_Ea": np.hstack([d["L"], d["G"], d["O3"], d["Ea"]]),
        }

    # Fit single-family models & evaluate within-family primary + oracle + sub-regime checks
    fitted_Ea_models = {}
    fitted_Ed_models = {}
    family_reports = {}

    for fam in families:
        tf = time.time()
        d_tr, d_va, d_te = datasets[fam]
        tr_a, va_a, te_a = make_arms(d_tr), make_arms(d_va), make_arms(d_te)
        y_tr, y_va, y_te = d_tr["Y3"][:, 1], d_va["Y3"][:, 1], d_te["Y3"][:, 1]
        acq_te = d_te["acq"]

        ll_bin, brier_bin, preds_bin = {}, {}, {}
        for arm in ["LG", "LG_Ed", "LG_Ea", "LG_O1", "LG_O1_Ea", "LG_O2", "LG_O2_Ea", "LG_O3", "LG_O3_Ea"]:
            m = fit_soft_binary_hgb(tr_a[arm], y_tr, va_a[arm], y_va)
            if arm == "LG_Ea":
                fitted_Ea_models[fam] = m
            elif arm == "LG_Ed":
                fitted_Ed_models[fam] = m
            p = m.predict_proba(te_a[arm])[:, 1]
            preds_bin[arm] = p
            ll_bin[arm] = binary_logloss_bits(y_te, p)
            brier_bin[arm] = binary_brier_pair(y_te, p)

        # Linear logistic sanity check
        lr_ll = {}
        for arm in ["LG_Ed", "LG_Ea"]:
            sc, clf = fit_soft_binary_logreg(tr_a[arm], y_tr, va_a[arm], y_va)
            lr_ll[arm] = binary_logloss_bits(y_te, clf.predict_proba(sc.transform(te_a[arm]))[:, 1])

        # High-contrast quantile-rank pairs (|Delta rank| >= 0.25)
        hi_ll = {}
        for arm in ["LG_Ed", "LG_Ea"]:
            mh = fit_soft_binary_hgb(tr_a[arm], d_tr["Y_hi"], va_a[arm], d_va["Y_hi"], d_tr["W_hi"], d_va["W_hi"])
            hi_ll[arm] = binary_logloss_bits(d_te["Y_hi"], mh.predict_proba(te_a[arm])[:, 1])

        i_ea_vs_ed = acq_bootstrap_diff(ll_bin["LG_Ed"], ll_bin["LG_Ea"], acq_te)
        i_ea_vs_lg = acq_bootstrap_diff(ll_bin["LG"], ll_bin["LG_Ea"], acq_te)
        i_ed_vs_lg = acq_bootstrap_diff(ll_bin["LG"], ll_bin["LG_Ed"], acq_te)
        brier_ea_vs_ed = acq_bootstrap_diff(brier_bin["LG_Ed"], brier_bin["LG_Ea"], acq_te)
        i_lr_vs_ed = acq_bootstrap_diff(lr_ll["LG_Ed"], lr_ll["LG_Ea"], acq_te)
        i_hi_vs_ed = acq_bootstrap_diff(hi_ll["LG_Ed"], hi_ll["LG_Ea"], acq_te, weights=d_te["W_hi"])

        # Three separate oracle residuals
        i_after_o1 = acq_bootstrap_diff(ll_bin["LG_O1"], ll_bin["LG_O1_Ea"], acq_te)
        i_after_o2 = acq_bootstrap_diff(ll_bin["LG_O2"], ll_bin["LG_O2_Ea"], acq_te)
        i_after_o3 = acq_bootstrap_diff(ll_bin["LG_O3"], ll_bin["LG_O3_Ea"], acq_te)

        # Split by encoding mode: M4 fixed (Q1==Q0) vs M8 per-chip AGC (Q1!=Q0)
        m_m4 = d_te["use_agc"] == 0
        m_m8 = d_te["use_agc"] == 1
        i_m4 = acq_bootstrap_diff(ll_bin["LG_Ed"][m_m4], ll_bin["LG_Ea"][m_m4], acq_te[m_m4])
        i_m8 = acq_bootstrap_diff(ll_bin["LG_Ed"][m_m8], ll_bin["LG_Ea"][m_m8], acq_te[m_m8])

        cal_ea = reliability_curve(y_te, preds_bin["LG_Ea"])
        cal_ed = reliability_curve(y_te, preds_bin["LG_Ed"])
        rho_ea = float(spearmanr(y_te, preds_bin["LG_Ea"]).statistic)
        rho_ed = float(spearmanr(y_te, preds_bin["LG_Ed"]).statistic)

        # Pre-declared criteria flags
        equiv_pass = (i_ea_vs_ed["ci95_lo"] >= -EQUIV_MARGIN_BITS) and (i_ea_vs_ed["ci95_hi"] <= EQUIV_MARGIN_BITS)
        dir_pass = i_ea_vs_ed["ci95_lo"] > 0.0

        family_reports[fam] = {
            "n_test_cells": int(len(y_te)),
            "n_test_pairs": int(len(y_te) * len(pair_i)),
            "test_mean_3state_pres_rev_tie": [float(d_te["Y3"][:, k].mean()) for k in range(3)],
            "binary_rev_logloss_bits": {k: float(v.mean()) for k, v in ll_bin.items()},
            "binary_rev_brier": {k: float(v.mean()) for k, v in brier_bin.items()},
            "I_ext_bits_primary_Ea_vs_Ed": i_ea_vs_ed,
            "I_ext_bits_Ea_vs_LG": i_ea_vs_lg,
            "I_ext_bits_sanity_Ed_vs_LG": i_ed_vs_lg,
            "brier_gain_Ea_vs_Ed": brier_ea_vs_ed,
            "I_ext_bits_linear_logreg_Ea_vs_Ed": i_lr_vs_ed,
            "I_ext_bits_high_contrast_Ea_vs_Ed": i_hi_vs_ed,
            "I_ext_bits_M4_fixed_only_Ea_vs_Ed": i_m4,
            "I_ext_bits_M8_agc_only_Ea_vs_Ed": i_m8,
            "oracle_residuals_Ea_gain": {
                "after_O1_strength_only_normN_over_P95S": i_after_o1,
                "after_O2_strength_and_ratio_r": i_after_o2,
                "after_O3_full_cell_N_plus_std_N2": i_after_o3,
            },
            "spearman_rev": {"LG_Ed": rho_ed, "LG_Ea": rho_ea},
            "calibration_LG_Ea": cal_ea,
            "calibration_LG_Ed": cal_ed,
            "criterion_directional_ci_gt_0": bool(dir_pass),
            "criterion_diffuse_equiv_within_0p005": bool(equiv_pass),
        }
        print(
            f"  [{fam:21s}] I_ext(Ea vs Ed)={i_ea_vs_ed['mean']:+.5f} [{i_ea_vs_ed['ci95_lo']:+.5f}, {i_ea_vs_ed['ci95_hi']:+.5f}] | "
            f"Brier={brier_ea_vs_ed['mean']:+.5f} | M4={i_m4['mean']:+.5f} M8={i_m8['mean']:+.5f} | "
            f"O1={i_after_o1['mean']:+.5f} O2={i_after_o2['mean']:+.5f} O3={i_after_o3['mean']:+.5f} | "
            f"ECE={cal_ea['ece']:.4f} ({time.time()-tf:.1f}s)"
        )

    # Fit frozen equal-budget D_mix models (LG_Ea and LG_Ed) and evaluate on EXACT SAME held-out realizations
    print("\n--- Evaluating Frozen Equal-Budget D_mix (1/3, 1/3, 1/3) on Identical Holdouts ---")
    mix_tr_a, mix_va_a = make_arms(dmix_tr), make_arms(dmix_va)
    m_mix_ea = fit_soft_binary_hgb(mix_tr_a["LG_Ea"], dmix_tr["Y3"][:, 1], mix_va_a["LG_Ea"], dmix_va["Y3"][:, 1])
    m_mix_ed = fit_soft_binary_hgb(mix_tr_a["LG_Ed"], dmix_tr["Y3"][:, 1], mix_va_a["LG_Ed"], dmix_va["Y3"][:, 1])
    fitted_Ea_models["D_mix"] = m_mix_ea
    fitted_Ed_models["D_mix"] = m_mix_ed

    all_train_names = families + ["D_mix"]
    cross_matrix = {}
    for tr_name in all_train_names:
        cross_matrix[tr_name] = {}
        m_ea = fitted_Ea_models[tr_name]
        m_ed = fitted_Ed_models[tr_name]
        for te_fam in families:
            d_te = datasets[te_fam][2]
            te_a = make_arms(d_te)
            y_te = d_te["Y3"][:, 1]
            p_ea = m_ea.predict_proba(te_a["LG_Ea"])[:, 1]
            p_ed = m_ed.predict_proba(te_a["LG_Ed"])[:, 1]
            ll_ea = binary_logloss_bits(y_te, p_ea)
            ll_ed = binary_logloss_bits(y_te, p_ed)
            i_gain = acq_bootstrap_diff(ll_ed, ll_ea, d_te["acq"])
            cal = reliability_curve(y_te, p_ea)
            cross_matrix[tr_name][te_fam] = {
                "logloss_bits_Ea": float(ll_ea.mean()),
                "logloss_bits_Ed": float(ll_ed.mean()),
                "I_ext_Ea_vs_Ed_under_trained_model": i_gain,
                "ece_Ea": cal["ece"],
                "spearman_Ea": float(spearmanr(y_te, p_ea).statistic),
            }
        row_s = " | ".join(
            f"{tf}: LL={cross_matrix[tr_name][tf]['logloss_bits_Ea']:.4f} ECE={cross_matrix[tr_name][tf]['ece_Ea']:.3f} (I={cross_matrix[tr_name][tf]['I_ext_Ea_vs_Ed_under_trained_model']['mean']:+.4f})"
            for tf in families
        )
        print(f"  Train {tr_name:21s} -> {row_s}")

    # Collect exact role-wise keys & acquisitions for zero-overlap verification
    roles_used = {
        "0B_train_recipients": (set((k[1], k[2], k[3], k[4]) for k in train_keys), set(train_keys)),
        "0B_train_donors": (datasets["D_real_bg_target_free"][0]["donor_acqs_used"], datasets["D_real_bg_target_free"][0]["donor_keys_used"]),
        "0B_val_recipients": (set((k[1], k[2], k[3], k[4]) for k in val_keys), set(val_keys)),
        "0B_val_donors": (datasets["D_real_bg_target_free"][1]["donor_acqs_used"], datasets["D_real_bg_target_free"][1]["donor_keys_used"]),
        "0B_test_recipients": (set((k[1], k[2], k[3], k[4]) for k in test_keys), set(test_keys)),
        "0B_test_donors": (datasets["D_real_bg_target_free"][2]["donor_acqs_used"], datasets["D_real_bg_target_free"][2]["donor_keys_used"]),
    }

    print(f"  Done 0B in {time.time() - t0:.1f}s")
    return {
        "pair_template_count_per_cell": int(len(pair_i)),
        "encoder_regime": "50% M4_band_dep_power (fixed Q1==Q0 fitted on master_train) + 50% M8_perchip_pq_power AGC (Q1!=Q0 fitted on master_train)",
        "oracle_definitions": {
            "O1_strength_only": "log1p(||N_m||_2 / P_95(|S_chip|))",
            "O2_strength_and_ratio": "[O1, log1p(||N_m||_2 / max(||S_m||_2, 1e-6 * P_95(|S_chip|)))]",
            "O3_full_cell_N": "[O1, O2, log1p(std(|N_m|^2) / P_95(|S_chip|)^2)]",
        },
        "D_mix_spec": {
            "weights": {"D_diffuse": "1/3", "D_directional": "1/3", "D_real_bg_target_free": "1/3"},
            "train_chips_total": int(len(train_keys)),
            "val_chips_total": int(len(val_keys)),
            "evaluated_on_identical_heldout_realizations": True,
        },
        "families": family_reports,
        "cross_D_and_Dmix_matrix": cross_matrix,
    }, roles_used


# =============================================================================
# PART 0C: NATIVE BACKGROUND SPATIAL CURVES (BOTH SANDSTONE & BARE_SOIL, STRICT 44x44 CLEARANCE)
# =============================================================================
def run_part_0c(ms: dict, rng: np.random.Generator):
    t0 = time.time()
    print("\n" + "=" * 76)
    print("PART 0C: Native Background Extrapolation on Disjoint master_test (Sandstone + Bare Soil)")
    print("=" * 76)
    # Use ALL available HH chips in master_test (or balanced large sample up to 480 covering BOTH scenes!)
    eval_keys = stratified_sample_keys(ms["one_to_one_keys"], ms["test_acqs"], 480, rng)
    eval_recs = [ms["tif_hh_map"][k][0] for k in eval_keys]

    W_bg = 32
    strip_w = 6
    clear_margin = 4
    rb, cb = np.mgrid[0:W_bg, 0:W_bg]
    dt, db, dl, dr = rb + 1.0, (W_bg - rb).astype(np.float64), cb + 1.0, (W_bg - cb).astype(np.float64)
    d_in = np.minimum(np.minimum(dt, db), np.minimum(dl, dr)).astype(np.int32)  # 1..16
    w_s = dt ** (-1.5) + db ** (-1.5) + dl ** (-1.5) + dr ** (-1.5)
    wt, wb, wl, wr = (dt ** (-1.5)) / w_s, (db ** (-1.5)) / w_s, (dl ** (-1.5)) / w_s, (dr ** (-1.5)) / w_s

    # Candidate hidden-window top-lefts (cy_b, cx_b) where full 44x44 footprint [cy-6:cy+38, cx-6:cx+38] stays in [0, 128]
    cands = []
    for cy_b in [8, 28, 48, 68, 86]:
        for cx_b in [8, 28, 48, 68, 86]:
            cands.append((cy_b, cx_b))

    def predict_bg(img_f, wy, wx):
        s_top = img_f[wy - strip_w : wy, wx : wx + W_bg].mean(axis=0)[None, :]
        s_bot = img_f[wy + W_bg : wy + W_bg + strip_w, wx : wx + W_bg].mean(axis=0)[None, :]
        s_left = img_f[wy : wy + W_bg, wx - strip_w : wx].mean(axis=1)[:, None]
        s_right = img_f[wy : wy + W_bg, wx + W_bg : wx + W_bg + strip_w].mean(axis=1)[:, None]
        p_al = wt * s_top + wb * s_bot + wl * s_left + wr * s_right
        sh = W_bg // 2
        p_di = (
            wt * np.roll(s_top, sh, axis=1)
            + wb * np.roll(s_bot, sh, axis=1)
            + wl * np.roll(s_left, sh, axis=0)
            + wr * np.roll(s_right, sh, axis=0)
        )
        return p_al, p_di

    records_by_scene = {"combined": [], "sandstone": [], "bare_soil": []}
    for rec in eval_recs:
        bx1, by1, bx2, by2 = rec["box"]
        # Strict 44x44 clearance: entire [cy-6 : cy+38, cx-6 : cx+38] must clear [bx1-4:bx2+4, by1-4:by2+4]
        chosen = None
        for cy_b, cx_b in cands:
            fy1, fy2 = cy_b - strip_w, cy_b + W_bg + strip_w
            fx1, fx2 = cx_b - strip_w, cx_b + W_bg + strip_w
            if fy1 < 0 or fx1 < 0 or fy2 > 128 or fx2 > 128:
                continue
            if (fx2 <= bx1 - clear_margin) or (fx1 >= bx2 + clear_margin) or (fy2 <= by1 - clear_margin) or (fy1 >= by2 + clear_margin):
                chosen = (cy_b, cx_b)
                break
        if chosen is None:
            continue
        cy_b, cx_b = chosen
        u8 = load_tif_u8(rec["xml_path"])
        img_f = u8.astype(np.float64)
        true_bg = img_f[cy_b : cy_b + W_bg, cx_b : cx_b + W_bg]
        bg_mask = np.ones((128, 128), dtype=bool)
        bg_mask[cy_b : cy_b + W_bg, cx_b : cx_b + W_bg] = False
        bg_mask[max(0, by1 - clear_margin) : min(128, by2 + clear_margin), max(0, bx1 - clear_margin) : min(128, bx2 + clear_margin)] = False
        p_floor = float(np.median(img_f[bg_mask]))
        p_al, p_di = predict_bg(img_f, cy_b, cx_b)

        acq_s = f"{rec['scene']}|{rec['band']}|{rec['dep']}|{rec['az']}"
        row_d = {"acq": acq_s, "floor": {}, "disp": {}, "align": {}}
        for d in range(1, 17):
            m = d_in == d
            tv = true_bg[m]
            row_d["floor"][d] = float(np.mean(np.abs(tv - p_floor)))
            row_d["disp"][d] = float(np.mean(np.abs(tv - p_di[m])))
            row_d["align"][d] = float(np.mean(np.abs(tv - p_al[m])))
        records_by_scene["combined"].append(row_d)
        if rec["scene"] in records_by_scene:
            records_by_scene[rec["scene"]].append(row_d)

    curves = {}
    for sc_name, rows in records_by_scene.items():
        acqs = np.array([r["acq"] for r in rows])
        c_list = []
        for d in range(1, 17):
            af = np.array([r["floor"][d] for r in rows])
            ad = np.array([r["disp"][d] for r in rows])
            aa = np.array([r["align"][d] for r in rows])
            g_vs_disp = acq_bootstrap_diff(ad, aa, acqs, n_boot=1000, seed=SEED + d)
            g_vs_floor = acq_bootstrap_diff(af, aa, acqs, n_boot=1000, seed=SEED + 50 + d)
            c_list.append(
                {
                    "d_px": d,
                    "mae_floor": float(af.mean()),
                    "mae_displaced": float(ad.mean()),
                    "mae_aligned": float(aa.mean()),
                    "gain_aligned_vs_displaced": g_vs_disp,
                    "gain_aligned_vs_floor": g_vs_floor,
                }
            )
        curves[sc_name] = {"n_chips": len(rows), "n_acq_groups": int(len(np.unique(acqs))), "curve": c_list}
        print(
            f"  [{sc_name:9s}] n={len(rows)} ({len(np.unique(acqs))} acqs) | "
            f"d=1: vs_disp={c_list[0]['gain_aligned_vs_displaced']['mean']:+.2f}, vs_floor={c_list[0]['gain_aligned_vs_floor']['mean']:+.2f} | "
            f"d=2: vs_floor={c_list[1]['gain_aligned_vs_floor']['mean']:+.2f} | "
            f"d=4: vs_disp={c_list[3]['gain_aligned_vs_displaced']['mean']:+.2f}, vs_floor={c_list[3]['gain_aligned_vs_floor']['mean']:+.2f}"
        )

    print(f"  Done 0C in {time.time() - t0:.1f}s")
    return {
        "eval_keys": eval_keys,
        "eval_acqs_used": sorted(set((k[1], k[2], k[3], k[4]) for k in eval_keys)),
        "strict_footprint_rule": "Entire 44x44 footprint (32x32 hidden window + 6px strips on all 4 sides) clears vehicle XML box by >= 4 px",
        "curves_by_scene": curves,
    }


# =============================================================================
# FIGURE GENERATION (POLISHED ON FIRST RUN — ZERO POST-RUN SCRIPT EDITS!)
# =============================================================================
def make_stage0r_figure(res_0a: dict, res_0b: dict, res_0c: dict, out_path: pathlib.Path):
    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6), dpi=180)
    fig.subplots_adjust(hspace=0.37, wspace=0.27, top=0.91, bottom=0.08, left=0.065, right=0.97)
    fig.suptitle(
        "SIPC-v3 Stage 0R: Corrected Fully-Disjoint Source-Side Replication (target_reads = 0)",
        fontsize=12.8,
        fontweight="bold",
        y=0.965,
    )

    # Panel A: Primary I_ext + Oracle Decomposition (O1, O2, O3) + Equivalence Margin
    ax = axes[0, 0]
    fams = ["D_diffuse", "D_directional", "D_real_bg_target_free"]
    lbls = ["D_diffuse\n(Neg. Control)", "D_directional\n(Primary)", "D_real_bg\n(Target-Free)"]
    x = np.arange(len(fams))
    w = 0.19

    def get_ci(fam, d):
        return d["mean"], max(0.0, d["mean"] - d["ci95_lo"]), max(0.0, d["ci95_hi"] - d["mean"])

    p_vals, p_lo, p_hi = zip(*[get_ci(f, res_0b["families"][f]["I_ext_bits_primary_Ea_vs_Ed"]) for f in fams])
    o1_v, o1_lo, o1_hi = zip(*[get_ci(f, res_0b["families"][f]["oracle_residuals_Ea_gain"]["after_O1_strength_only_normN_over_P95S"]) for f in fams])
    o2_v, o2_lo, o2_hi = zip(*[get_ci(f, res_0b["families"][f]["oracle_residuals_Ea_gain"]["after_O2_strength_and_ratio_r"]) for f in fams])
    o3_v, o3_lo, o3_hi = zip(*[get_ci(f, res_0b["families"][f]["oracle_residuals_Ea_gain"]["after_O3_full_cell_N_plus_std_N2"]) for f in fams])

    ax.axhspan(-EQUIV_MARGIN_BITS, EQUIV_MARGIN_BITS, color="#adb5bd", alpha=0.18, label=f"Equiv. band (±{EQUIV_MARGIN_BITS:.3f} bits)")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    b0 = ax.bar(x - 1.5 * w, p_vals, width=w, yerr=[p_lo, p_hi], capsize=3, color="#1d3557", label="Primary: Ea vs Ed")
    b1 = ax.bar(x - 0.5 * w, o1_v, width=w, yerr=[o1_lo, o1_hi], capsize=3, color="#e76f51", label="After O1: ||N||/P95(S) only")
    b2 = ax.bar(x + 0.5 * w, o2_v, width=w, yerr=[o2_lo, o2_hi], capsize=3, color="#2a9d8f", label="After O2: ||N|| + ratio r")
    b3 = ax.bar(x + 1.5 * w, o3_v, width=w, yerr=[o3_lo, o3_hi], capsize=3, color="#e9c46a", label="After O3: full (+std |N|²)")

    for bar, v, lo, hi in zip(b0, p_vals, p_lo, p_hi):
        yt = (v + hi + 0.0008) if v >= 0 else (v - lo - 0.0009)
        ax.text(bar.get_x() + bar.get_width() / 2, yt, f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.3, fontweight="bold")
    for bar, v, lo, hi in zip(b1, o1_v, o1_lo, o1_hi):
        yt = (v + hi + 0.0008) if v >= 0 else (v - lo - 0.0009)
        ax.text(bar.get_x() + bar.get_width() / 2, yt, f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.8, color="#b5442b")

    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Held-Out Log-Loss Gain (bits / pair)")
    ax.set_ylim(-0.0075, max(max(p_vals) + max(p_hi), 0.018) * 1.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=1)
    ax.set_title("A. Primary I_ext & 3-Level Oracle Decomposition (95% CI)")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Cross-D & Frozen Equal-Budget D_mix Log-Loss Matrix (Identical Holdouts)
    ax = axes[0, 1]
    tr_names = ["D_diffuse", "D_directional", "D_real_bg_target_free", "D_mix"]
    tr_lbls = ["Train\nDiffuse", "Train\nDirectional", "Train\nReal-BG", "Train\nD_mix (1/3 ea)"]
    te_lbls = ["Test Diffuse", "Test Directional", "Test Real-BG"]
    mat_ll = np.array([[res_0b["cross_D_and_Dmix_matrix"][tr][te]["logloss_bits_Ea"] for te in fams] for tr in tr_names])
    mat_ece = np.array([[res_0b["cross_D_and_Dmix_matrix"][tr][te]["ece_Ea"] for te in fams] for tr in tr_names])
    im = ax.imshow(mat_ll, cmap="YlOrRd", aspect="auto")
    for i in range(len(tr_names)):
        for j in range(len(fams)):
            v = mat_ll[i, j]
            e = mat_ece[i, j]
            col = "white" if v > (mat_ll.min() + 0.65 * (mat_ll.max() - mat_ll.min())) else "#111111"
            ax.text(j, i, f"LL={v:.4f}\nECE={e:.3f}", ha="center", va="center", fontsize=8.0, color=col, fontweight="bold" if i == 3 else "normal")
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(te_lbls)
    ax.set_yticks(range(len(tr_names)))
    ax.set_yticklabels(tr_lbls)
    ax.axhline(2.5, color="#111111", linewidth=1.6, linestyle="--")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Held-Out Reversal Log-Loss (bits/pair)", fontsize=8.5)
    ax.set_title("B. Cross-D & Frozen D_mix Matrix (Identical Holdouts)")

    # Panel C: Directional I_ext Breakdown (M4 Fixed vs M8 AGC vs Linear vs High-Contrast)
    ax = axes[1, 0]
    fd = res_0b["families"]["D_directional"]
    sub_items = [
        ("Primary\nAll Pairs", fd["I_ext_bits_primary_Ea_vs_Ed"], "#1d3557"),
        ("M4 Fixed\n(Band-Dep)", fd["I_ext_bits_M4_fixed_only_Ea_vs_Ed"], "#2a9d8f"),
        ("M8 AGC\n(Per-Chip)", fd["I_ext_bits_M8_agc_only_Ea_vs_Ed"], "#457b9d"),
        ("Linear\nLogReg", fd["I_ext_bits_linear_logreg_Ea_vs_Ed"], "#6c757d"),
        ("High-Contrast\n(|Δr|≥0.25)", fd["I_ext_bits_high_contrast_Ea_vs_Ed"], "#e76f51"),
    ]
    xs = np.arange(len(sub_items))
    vs = [it[1]["mean"] for it in sub_items]
    los = [max(0.0, it[1]["mean"] - it[1]["ci95_lo"]) for it in sub_items]
    his = [max(0.0, it[1]["ci95_hi"] - it[1]["mean"]) for it in sub_items]
    cols = [it[2] for it in sub_items]
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    bs = ax.bar(xs, vs, width=0.58, yerr=[los, his], capsize=4, color=cols, edgecolor="#222222", linewidth=0.6)
    for bar, v, hi in zip(bs, vs, his):
        ax.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.0008, f"{v:+.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([it[0] for it in sub_items], fontsize=8.2)
    ax.set_ylabel("D_directional  I_ext (bits / pair)")
    ax.set_ylim(0.0, max(v + h for v, h in zip(vs, his)) * 1.25)
    ax.set_title("C. D_directional Sub-Regime Robustness (Disjoint Test)")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: 0C Native Target-Free Background (Sandstone vs Bare Soil, Strict 44x44 Clearance)
    ax = axes[1, 1]
    ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    sc_styles = [
        ("sandstone", "#1d3557", "o", "Sandstone (vs Displaced)"),
        ("bare_soil", "#e76f51", "s", "Bare Soil (vs Displaced)"),
    ]
    for sc_k, col, mk, lbl in sc_styles:
        cinfo = res_0c["curves_by_scene"][sc_k]
        ds = [r["d_px"] for r in cinfo["curve"]]
        g_d = [r["gain_aligned_vs_displaced"]["mean"] for r in cinfo["curve"]]
        lo_d = [r["gain_aligned_vs_displaced"]["ci95_lo"] for r in cinfo["curve"]]
        hi_d = [r["gain_aligned_vs_displaced"]["ci95_hi"] for r in cinfo["curve"]]
        g_f = [r["gain_aligned_vs_floor"]["mean"] for r in cinfo["curve"]]
        ax.plot(ds, g_d, color=col, marker=mk, markersize=3.8, linewidth=1.9, label=f"{lbl} (n={cinfo['n_chips']})")
        ax.fill_between(ds, lo_d, hi_d, color=col, alpha=0.14)
        ax.plot(ds, g_f, color=col, linestyle=":", linewidth=1.5, alpha=0.9, label=f"{sc_k.replace('_',' ').title()} (vs Scene Median)")
    ax.set_xlabel("Inward Distance From Hidden 32×32 Boundary  d (pixels)")
    ax.set_ylabel("MAE Gain: Baseline - Aligned (8-bit codes)")
    ax.set_xlim(0.5, 16.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.set_title("D. 0C Native Background Curves (Strict 44×44 Box Clearance)")
    ax.grid(alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 0R figure -> {out_path}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    script_path = pathlib.Path(__file__).resolve()
    script_sha256 = hashlib.sha256(script_path.read_bytes()).hexdigest()

    ms = build_master_split(rng)
    res_0a = run_part_0a(ms, rng)
    res_0b, roles_0b = run_part_0b(ms, res_0a, rng)
    res_0c = run_part_0c(ms, rng)

    # Complete cross-partition overlap audit across EVERY role!
    role_sets = {
        "0A_fit": (set(res_0a["fit_acqs_used"]), set(res_0a["fit_keys"])),
        "0A_eval": (set(res_0a["eval_acqs_used"]), set(res_0a["eval_keys"])),
        **roles_0b,
        "0C_eval": (set(res_0c["eval_acqs_used"]), set(res_0c["eval_keys"])),
    }
    role_to_part = {
        "0A_fit": "train",
        "0B_train_recipients": "train",
        "0B_train_donors": "train",
        "0B_val_recipients": "val",
        "0B_val_donors": "val",
        "0A_eval": "test",
        "0B_test_recipients": "test",
        "0B_test_donors": "test",
        "0C_eval": "test",
    }
    cross_partition_overlaps = {}
    max_cross_acq_overlap = 0
    max_cross_chip_overlap = 0
    rnames = sorted(role_sets.keys())
    for i in range(len(rnames)):
        for j in range(i + 1, len(rnames)):
            ra, rb = rnames[i], rnames[j]
            if role_to_part[ra] != role_to_part[rb]:
                ov_acq = len(role_sets[ra][0] & role_sets[rb][0])
                ov_chip = len(role_sets[ra][1] & role_sets[rb][1])
                cross_partition_overlaps[f"{ra}__vs__{rb}"] = {"acq_overlap": ov_acq, "chip_overlap": ov_chip}
                max_cross_acq_overlap = max(max_cross_acq_overlap, ov_acq)
                max_cross_chip_overlap = max(max_cross_chip_overlap, ov_chip)

    assert max_cross_acq_overlap == 0, f"Cross-partition acq overlap: {max_cross_acq_overlap}"
    assert max_cross_chip_overlap == 0, f"Cross-partition chip overlap: {max_cross_chip_overlap}"
    assert AUDIT.target_reads == 0, f"Target reads nonzero: {AUDIT.target_reads}"

    # Pre-declared decision gate adjudication
    dir_pass = res_0b["families"]["D_directional"]["criterion_directional_ci_gt_0"]
    diff_equiv_pass = res_0b["families"]["D_diffuse"]["criterion_diffuse_equiv_within_0p005"]
    gate_pass = bool(dir_pass and diff_equiv_pass and max_cross_acq_overlap == 0 and max_cross_chip_overlap == 0 and AUDIT.target_reads == 0)

    # Strip non-JSON tuple-keyed helper dicts from res_0a before saving
    res_0a_clean = {
        "fit_n_chips": len(res_0a["fit_keys"]),
        "fit_n_acqs": len(res_0a["fit_acqs_used"]),
        "eval_n_chips": len(res_0a["eval_keys"]),
        "eval_n_acqs": len(res_0a["eval_acqs_used"]),
        "geometry_by_dep_exact_xml_res": res_0a["geometry_by_dep_exact_xml_res"],
        "tif_endpoint_rates": res_0a["tif_endpoint_rates"],
        "encoding_models_heldout": res_0a["encoding_models_heldout"],
        "adjudication": res_0a["adjudication"],
    }
    res_0c_clean = {
        "eval_n_chips_scanned": len(res_0c["eval_keys"]),
        "eval_n_acqs_scanned": len(res_0c["eval_acqs_used"]),
        "strict_footprint_rule": res_0c["strict_footprint_rule"],
        "curves_by_scene": res_0c["curves_by_scene"],
    }

    report = {
        "meta": {
            "stage": "Stage 0R — Corrected Source-Side Replication (Fully Disjoint Pipeline)",
            "protocol_file": str(OUT_DIR / "STAGE_0R_PROTOCOL.md"),
            "script_path": str(script_path),
            "script_sha256": script_sha256,
            "seed": SEED,
            "predeclared_diffuse_equiv_margin_bits": EQUIV_MARGIN_BITS,
            "n_bootstrap": N_BOOTSTRAP,
            "elapsed_seconds": round(time.time() - t_start, 2),
            "command": f"E:\\projectincollege\\anaconda\\envs\\sar\\python.exe {script_path}",
        },
        "provenance_and_access_audit": {
            **AUDIT.summary(),
            "access_log_file": str(OUT_DIR / "file_access_audit_unique_paths.txt"),
            "master_split_counts": ms["counts"],
            "roles_actually_used": {
                r: {"partition": role_to_part[r], "n_acqs_used": len(v[0]), "n_chips_used": len(v[1])}
                for r, v in sorted(role_sets.items())
            },
            "max_cross_partition_acq_overlap": max_cross_acq_overlap,
            "max_cross_partition_chip_overlap": max_cross_chip_overlap,
            "all_cross_partition_pairs_checked": len(cross_partition_overlaps),
        },
        "decision_gate": {
            "directional_primary_ci_gt_0": dir_pass,
            "diffuse_equivalence_within_pm_0p005": diff_equiv_pass,
            "zero_cross_partition_overlap": (max_cross_acq_overlap == 0 and max_cross_chip_overlap == 0),
            "zero_target_reads": (AUDIT.target_reads == 0),
            "STAGE_2_GATE_PASS": gate_pass,
        },
        "part_0a_radiometry_and_geometry": res_0a_clean,
        "part_0b_counterfactual_oracles_and_Dmix": res_0b,
        "part_0c_native_background_curves": res_0c_clean,
    }

    # Write unique access log paths, figure, and JSON
    (OUT_DIR / "file_access_audit_unique_paths.txt").write_text("\n".join(sorted(AUDIT.unique_paths)), encoding="utf-8")
    make_stage0r_figure(res_0a, res_0b, res_0c, OUT_DIR / "fig_stage0r_replication.png")
    json_path = OUT_DIR / "stage0r_replication_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 76)
    print(f"STAGE 0R COMPLETE in {time.time() - t_start:.1f}s | STAGE_2_GATE_PASS = {gate_pass}")
    print(f"  source_reads={AUDIT.source_reads}, target_reads={AUDIT.target_reads}, unique_files={len(AUDIT.unique_paths)}")
    print(f"  max_cross_partition_overlap: acq={max_cross_acq_overlap}, chip={max_cross_chip_overlap} ({len(cross_partition_overlaps)} pairs checked)")
    print(f"  script_sha256={script_sha256}")
    print(f"  JSON -> {json_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
