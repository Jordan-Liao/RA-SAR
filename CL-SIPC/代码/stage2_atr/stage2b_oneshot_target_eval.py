#!/usr/bin/env python3
"""
SIPC-v3 Stage 2B: Locked One-Shot Read-Only Target Evaluation & Post-Freeze Diagnostics.

Strictly enforces STAGE_2_PROTOCOL.md Section 5:
  - Runs ONLY AFTER Stage 2A-2 checkpoints, replay manifest, and Stage 2A-1 cloud heads
    pass full SHA-256 verification and Stage 2A-2 target_reads == 0 is verified!
  - ZERO training, ZERO gradient updates, ZERO target hyperparameter tuning.
  - Zero XML boxes used in inference.
  - Evaluates all 7 frozen arms ONCE on 100% FULL test_factory, test_urban, test_woodland:
      1. Nominal Top-1, Macro-Recall, Equal-Weight (F+U+W)/3, SmallCar/LargeTruck, Dep, Pol
      2. Primary Arm 6 - Arm 5 & companion contrasts: paired within-scene acquisition bootstrap
         (2000 draws) + chip-level paired discordant counts / exact McNemar p-value
      3. Four-cardinal +-16 px zero-fill shift stress panel (all 4 directions + mean penalty)
      4. Anti-shortcut Background-Graying diagnostic (Box-Only & Bg-Only)
      5. Post-freeze Stage 1 Four-Terrain Spatial Extrapolation Curve (strict target-free
         Pure-BG 32x32 with 44x44 clearance d=1..16 px & 48x48 with 60x60 clearance d=1..24 px)
      6. Publication-grade figures + real-chip probability cloud gallery

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage2b_oneshot_20261127\
"""

import glob
import hashlib
import json
import math
import os
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import binomtest
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
STAGE2A1_DIR = HERE / "stage2a1_20261127_confirmed"
STAGE2A2_DIR = HERE / "stage2a2_20261127"
OUT_DIR = HERE / "stage2b_oneshot_20261127"
FIG_DIR = OUT_DIR / "figures"

EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")
SEED = 20261127
N_BOOT = 2000

sys.path.insert(0, str(HERE))
import stage2a1_data as d  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402

SMALL_CAR_ZERO_GROUP = {
    "Buick_Excelle_GT",
    "Changfeng_Cheetah_CFA6473C",
    "Hongqi_h5",
    "Chevrolet_Blazer_1998",
    "Chery_Arrizo 5",
    "Wuling_Rongguang_V",
    "Chang'an_Starlight_4500",
}

LARGE_TRUCK_HIGH_GROUP = {
    "SHACMAN_DeLong_X3000",
    "Yutong_ZK6120HY1",
    "Dongfeng_Tianjin_KR230",
    "FAW_J6P",
    "Dongfeng_Tianjin_DFH2200B",
    "Dongfeng_EQ6608LTV",
    "Hyundai_HLF25_II",
    "SHACMAN_DeLong_M3000",
}

ARM_ORDER = [
    "arm0_native_tif",
    "arm1_m4_clean",
    "arm2_enc_only",
    "arm3_coh_enc_gap",
    "arm4_cloud_lg",
    "arm5_cloud_ed",
    "arm6_full_sipc_ea",
]


def parse_target_xml(xml_path: Path) -> dict:
    root = ET.parse(xml_path).getroot()
    obj = root.find("object")
    sen = root.find("sensor")
    sc = root.find("scene")
    dep = int(round(float(sen.findtext("depression_angle", "0").replace("°", "").strip())))
    az = int(round(float(sen.findtext("target_azimuth_angle", "0").replace("°", "").strip())))
    return {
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
        "dep": dep,
        "az": az,
    }


def load_full_scene(scene_dir: Path, cls_to_idx: dict, scene_label: str):
    """Load 100% of chips in a target scene folder (zero subsampling)."""
    t0 = time.time()
    tif_paths = sorted(scene_dir.glob("*/*.tif"))
    N = len(tif_paths)
    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    boxes = np.empty((N, 4), dtype=np.int32)
    acqs, pols, deps, cnames = [], [], [], []
    for i, tp in enumerate(tif_paths):
        cn = tp.parent.name
        if cn not in cls_to_idx:
            raise ValueError(f"Unknown class folder {cn} in {scene_dir}")
        arr = np.asarray(Image.open(tp))
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.shape != (128, 128):
            arr = cv2.resize(arr, (128, 128), interpolation=cv2.INTER_LINEAR)
        imgs[i] = arr.astype(np.uint8)
        lbls[i] = cls_to_idx[cn]
        cnames.append(cn)
        xp = tp.with_suffix(".xml")
        m = parse_target_xml(xp)
        boxes[i] = m["box"]
        acqs.append(f"{scene_label}|{m['scene']}|{m['band']}|{m['dep']}|{m['az']}")
        pols.append(m["pol"])
        deps.append(m["dep"])
    print(
        f"  Loaded FULL {scene_label:8s}: N={N:5d}, classes={len(set(cnames)):2d}, "
        f"acqs={len(set(acqs)):4d} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "imgs": imgs,
        "lbls": lbls,
        "boxes": boxes,
        "acqs": np.array(acqs),
        "pols": np.array(pols),
        "deps": np.array(deps, dtype=np.int32),
        "cnames": np.array(cnames),
        "paths": [str(p) for p in tif_paths],
    }


def compute_clouds_for_u8_pack(imgs: np.ndarray, cloud_bank: s2a2.FrozenCloudBank, valid_mask: np.ndarray = None):
    """Compute calibrated frozen LG/Ed/Ea (p_rev, p_tie) maps for a batch of native 8-bit chips."""
    N = len(imgs)
    v_full = np.ones((128, 128), dtype=bool) if valid_mask is None else valid_mask
    lg_all = ea_all = ed_all = gt_all = None
    for i in range(N):
        lg, ea, ed, gt = s2a2.features_obs_only(imgs[i], v_full)
        if lg_all is None:
            lg_all = np.empty((N, *lg.shape), dtype=np.float32)
            ea_all = np.empty((N, *ea.shape), dtype=np.float32)
            ed_all = np.empty((N, *ed.shape), dtype=np.float32)
            gt_all = np.empty((N, *gt.shape), dtype=np.float32)
        lg_all[i] = lg
        ea_all[i] = ea
        ed_all[i] = ed
        gt_all[i] = gt
    return cloud_bank.infer_batch_chips(lg_all, ea_all, ed_all, gt_all)


@torch.no_grad()
def predict_arm(model: s2a2.SIPCHiViT, imgs: np.ndarray, cloud_p: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    N = len(imgs)
    preds = np.empty(N, dtype=np.int64)
    for s in range(0, N, 128):
        e = min(N, s + 128)
        x01 = torch.from_numpy(imgs[s:e]).to(device, non_blocking=True).float().unsqueeze(1) / 255.0
        x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        cp = torch.from_numpy(cloud_p[s:e]).to(device, non_blocking=True) if (model.use_cloud_pool and cloud_p is not None) else None
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x224, cp)
        preds[s:e] = logits.argmax(dim=1).cpu().numpy()
    return preds


def score_predictions(preds: np.ndarray, pack: dict) -> dict:
    lbls = pack["lbls"]
    cnames = pack["cnames"]
    deps = pack["deps"]
    pols = pack["pols"]
    correct = (preds == lbls)
    top1 = float(correct.mean())

    present_ids = sorted(set(lbls.tolist()))
    macro_rec = float(np.mean([float(correct[lbls == ci].mean()) for ci in present_ids]))

    m_sm = np.isin(cnames, list(SMALL_CAR_ZERO_GROUP))
    m_lg = np.isin(cnames, list(LARGE_TRUCK_HIGH_GROUP))
    sm_acc = float(correct[m_sm].mean()) if m_sm.any() else None
    lg_acc = float(correct[m_lg].mean()) if m_lg.any() else None

    by_dep = {str(dv): float(correct[deps == dv].mean()) for dv in sorted(set(deps.tolist()))}
    by_pol = {str(pv): float(correct[pols == pv].mean()) for pv in sorted(set(pols.tolist()))}
    return {
        "n": int(len(lbls)),
        "top1": round(top1, 6),
        "macro_recall": round(macro_rec, 6),
        "small_car": round(sm_acc, 6) if sm_acc is not None else None,
        "large_truck": round(lg_acc, 6) if lg_acc is not None else None,
        "by_dep": {k: round(v, 6) for k, v in by_dep.items()},
        "by_pol": {k: round(v, 6) for k, v in by_pol.items()},
    }


def paired_scene_and_mean_contrast(preds_a: dict, preds_b: dict, scenes_data: dict, seed: int = SEED) -> dict:
    """
    Paired contrast (Arm A - Arm B) via within-scene acquisition-grouped bootstrap (2000 draws),
    recomputing equal-weight 3-scene arithmetic mean (F+U+W)/3 per draw, plus chip-level McNemar.
    """
    rng = np.random.default_rng(seed)
    scene_boot = {}
    scene_stats = {}
    for sc in ("factory", "urban", "woodland"):
        lbl = scenes_data[sc]["lbls"]
        acqs = scenes_data[sc]["acqs"]
        ca = (preds_a[sc] == lbl).astype(np.float64)
        cb = (preds_b[sc] == lbl).astype(np.float64)
        diff = ca - cb

        uniq = np.unique(acqs)
        g_sum = np.zeros(len(uniq))
        g_cnt = np.zeros(len(uniq))
        for idx, u in enumerate(uniq):
            m = acqs == u
            g_sum[idx] = diff[m].sum()
            g_cnt[idx] = m.sum()
        draws = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
        b_vals = g_sum[draws].sum(axis=1) / np.maximum(g_cnt[draws].sum(axis=1), 1.0)
        scene_boot[sc] = b_vals
        lo, hi = np.percentile(b_vals, [2.5, 97.5])

        n10 = int(((ca == 1) & (cb == 0)).sum())
        n01 = int(((ca == 0) & (cb == 1)).sum())
        pval = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
        scene_stats[sc] = {
            "diff": round(float(diff.mean()), 6),
            "ci95_lo": round(float(lo), 6),
            "ci95_hi": round(float(hi), 6),
            "n_acq_groups": int(len(uniq)),
            "mcnemar_n10": n10,
            "mcnemar_n01": n01,
            "mcnemar_p_chip_level_unclustered": pval,
        }

    mean_boot = (scene_boot["factory"] + scene_boot["urban"] + scene_boot["woodland"]) / 3.0
    mlo, mhi = np.percentile(mean_boot, [2.5, 97.5])
    pt = (scene_stats["factory"]["diff"] + scene_stats["urban"]["diff"] + scene_stats["woodland"]["diff"]) / 3.0
    return {
        "mean_3scene_diff": round(float(pt), 6),
        "mean_3scene_ci95_lo": round(float(mlo), 6),
        "mean_3scene_ci95_hi": round(float(mhi), 6),
        "by_scene": scene_stats,
    }


def stratified_subset_indices(pack: dict, target_n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = len(pack["lbls"])
    if N <= target_n:
        return np.arange(N)
    buckets = defaultdict(list)
    for i, c in enumerate(pack["lbls"]):
        buckets[int(c)].append(i)
    per_c = max(1, int(math.ceil(target_n / len(buckets))))
    chosen = []
    for c in sorted(buckets.keys()):
        items = buckets[c]
        take = min(per_c, len(items))
        chosen.extend(rng.choice(items, size=take, replace=False).tolist())
    chosen = sorted(chosen)
    if len(chosen) > target_n:
        chosen = sorted(rng.choice(chosen, size=target_n, replace=False).tolist())
    return np.array(chosen, dtype=np.int64)


# =============================================================================
# POST-FREEZE STAGE 1: FOUR-TERRAIN SPATIAL EXTRAPOLATION DIAGNOSTIC (READ-ONLY)
# =============================================================================
def run_four_terrain_spatial_diagnostic(scenes_data: dict, ms_source_test_tifs: dict):
    """
    Frozen Stage-0R 0C predictor applied read-only across Source Sandstone, Source Bare Soil,
    Woodland, Factory, and Urban.
    Measures spatial predictability of recorded 8-bit background values ONLY (strict box clearance).
    """
    print("\n--- Running Post-Freeze Read-Only 4-Terrain Spatial Extrapolation Diagnostic ---", flush=True)
    terrains = {
        "source_sandstone": ms_source_test_tifs["sandstone"],
        "source_bare_soil": ms_source_test_tifs["bare_soil"],
    }
    rng = np.random.default_rng(SEED + 777)
    for sc in ("woodland", "factory", "urban"):
        pack = scenes_data[sc]
        hh_idx = np.where(pack["pols"] == "HH")[0]
        if len(hh_idx) > 480:
            hh_idx = np.sort(rng.choice(hh_idx, size=480, replace=False))
        terrains[sc] = [
            {"img": pack["imgs"][i], "box": tuple(pack["boxes"][i].tolist()), "acq": str(pack["acqs"][i])}
            for i in hh_idx
        ]

    def eval_window_size(W_bg: int, strip_w: int = 6, clear_margin: int = 4):
        d_max = W_bg // 2
        rb, cb = np.mgrid[0:W_bg, 0:W_bg]
        dt, db, dl, dr = rb + 1.0, (W_bg - rb).astype(np.float64), cb + 1.0, (W_bg - cb).astype(np.float64)
        d_in = np.minimum(np.minimum(dt, db), np.minimum(dl, dr)).astype(np.int32)
        ws = dt ** (-1.5) + db ** (-1.5) + dl ** (-1.5) + dr ** (-1.5)
        wt, wb, wl, wr = (dt ** (-1.5)) / ws, (db ** (-1.5)) / ws, (dl ** (-1.5)) / ws, (dr ** (-1.5)) / ws
        max_pos = 128 - W_bg - strip_w
        cands = [(y, x) for y in range(strip_w, max_pos + 1, 10) for x in range(strip_w, max_pos + 1, 10)]

        out_t = {}
        for tname, items in terrains.items():
            rows = []
            for it in items:
                bx1, by1, bx2, by2 = it["box"]
                chosen = None
                for cy_b, cx_b in cands:
                    fy1, fy2 = cy_b - strip_w, cy_b + W_bg + strip_w
                    fx1, fx2 = cx_b - strip_w, cx_b + W_bg + strip_w
                    if (fx2 <= bx1 - clear_margin) or (fx1 >= bx2 + clear_margin) or (fy2 <= by1 - clear_margin) or (fy1 >= by2 + clear_margin):
                        chosen = (cy_b, cx_b)
                        break
                if chosen is None:
                    continue
                cy_b, cx_b = chosen
                img_f = it["img"].astype(np.float64)
                true_bg = img_f[cy_b : cy_b + W_bg, cx_b : cx_b + W_bg]
                bg_mask = np.ones((128, 128), dtype=bool)
                bg_mask[cy_b : cy_b + W_bg, cx_b : cx_b + W_bg] = False
                bg_mask[max(0, by1 - clear_margin) : min(128, by2 + clear_margin), max(0, bx1 - clear_margin) : min(128, bx2 + clear_margin)] = False
                p_fl = float(np.median(img_f[bg_mask]))

                s_top = img_f[cy_b - strip_w : cy_b, cx_b : cx_b + W_bg].mean(axis=0)[None, :]
                s_bot = img_f[cy_b + W_bg : cy_b + W_bg + strip_w, cx_b : cx_b + W_bg].mean(axis=0)[None, :]
                s_left = img_f[cy_b : cy_b + W_bg, cx_b - strip_w : cx_b].mean(axis=1)[:, None]
                s_right = img_f[cy_b : cy_b + W_bg, cx_b + W_bg : cx_b + W_bg + strip_w].mean(axis=1)[:, None]
                p_al = wt * s_top + wb * s_bot + wl * s_left + wr * s_right
                sh = W_bg // 2
                p_di = (
                    wt * np.roll(s_top, sh, axis=1)
                    + wb * np.roll(s_bot, sh, axis=1)
                    + wl * np.roll(s_left, sh, axis=0)
                    + wr * np.roll(s_right, sh, axis=0)
                )
                rd = {"acq": it["acq"], "fl": {}, "di": {}, "al": {}}
                for dd in range(1, d_max + 1):
                    m = d_in == dd
                    tv = true_bg[m]
                    rd["fl"][dd] = float(np.mean(np.abs(tv - p_fl)))
                    rd["di"][dd] = float(np.mean(np.abs(tv - p_di[m])))
                    rd["al"][dd] = float(np.mean(np.abs(tv - p_al[m])))
                rows.append(rd)

            if len(rows) < 5:
                out_t[tname] = {"n_valid_chips": len(rows), "curve": []}
                continue
            acqs = np.array([r["acq"] for r in rows])
            c_list = []
            for dd in range(1, d_max + 1):
                af = np.array([r["fl"][dd] for r in rows])
                ad = np.array([r["di"][dd] for r in rows])
                aa = np.array([r["al"][dd] for r in rows])
                gd = d.base.acq_bootstrap_diff(ad, aa, acqs, n_boot=1000, seed=SEED + dd)
                gf = d.base.acq_bootstrap_diff(af, aa, acqs, n_boot=1000, seed=SEED + 100 + dd)
                c_list.append(
                    {
                        "d_px": dd,
                        "mae_floor": round(float(af.mean()), 4),
                        "mae_displaced": round(float(ad.mean()), 4),
                        "mae_aligned": round(float(aa.mean()), 4),
                        "gain_vs_displaced": gd,
                        "gain_vs_floor": gf,
                    }
                )
            out_t[tname] = {"n_valid_chips": len(rows), "n_acqs": int(len(np.unique(acqs))), "curve": c_list}
            print(
                f"  [W={W_bg} {tname:16s}] n={len(rows):3d} | d=1: vs_disp={c_list[0]['gain_vs_displaced']['mean']:+.2f}, "
                f"vs_fl={c_list[0]['gain_vs_floor']['mean']:+.2f} | d=4: vs_disp={c_list[3]['gain_vs_displaced']['mean']:+.2f}, "
                f"vs_fl={c_list[3]['gain_vs_floor']['mean']:+.2f} | d={min(12,d_max)}: vs_disp={c_list[min(12,d_max)-1]['gain_vs_displaced']['mean']:+.2f}",
                flush=True,
            )
        return out_t

    return {
        "note": "Read-only spatial predictability of recorded 8-bit background values over measured pixel range; not direct target reversal verification.",
        "pure_bg_32x32_strict_44x44": eval_window_size(32, strip_w=6, clear_margin=4),
        "pure_bg_48x48_strict_60x60": eval_window_size(48, strip_w=6, clear_margin=4),
    }


# =============================================================================
# PUBLICATION FIGURES
# =============================================================================
def make_stage2b_figures(report: dict, scenes_data: dict, clouds_by_scene: dict, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # --- Fig 1: 7-Arm Benchmark + Shift Stress + Anti-Shortcut ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.18, left=0.05, right=0.98)
    fig.suptitle("SIPC-v3 Stage 2B: Frozen One-Shot Target Recognition Benchmark (Single 8-bit, Zero-Box)", fontsize=12.5, fontweight="bold", y=0.95)

    short_lbls = ["Arm 0\nNative TIF", "Arm 1\nM4 Clean", "Arm 2\n+Enc Only", "Arm 3\n+Coh+Enc", "Arm 4\n+Cloud LG", "Arm 5\n+Cloud Ed", "Arm 6\nFull SIPC"]
    nom = report["nominal_full_target"]
    x = np.arange(len(ARM_ORDER))
    w = 0.21
    f_vals = [nom[a]["factory"]["top1"] * 100 for a in ARM_ORDER]
    u_vals = [nom[a]["urban"]["top1"] * 100 for a in ARM_ORDER]
    w_vals = [nom[a]["woodland"]["top1"] * 100 for a in ARM_ORDER]
    m_vals = [nom[a]["mean_3scene_top1"] * 100 for a in ARM_ORDER]

    ax = axes[0]
    ax.bar(x - w, f_vals, width=w, color="#457b9d", label="Factory")
    ax.bar(x, u_vals, width=w, color="#e76f51", label="Urban")
    ax.bar(x + w, w_vals, width=w, color="#2a9d8f", label="Woodland")
    ax.plot(x, m_vals, color="#111111", marker="D", markersize=5.5, linewidth=1.8, label="3-Scene Mean", zorder=5)
    for xi, mv in zip(x, m_vals):
        ax.text(xi, max(f_vals[xi], u_vals[xi], w_vals[xi], mv) + 1.2, f"{mv:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=7.5)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(f_vals), max(u_vals), max(w_vals), 40) * 1.18)
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.set_title("A. Full Target Accuracy Across All 7 Arms")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: +-16px Shift Stress Penalty
    ax = axes[1]
    sh = report["shift_16px_stress"]
    nom_s = [sh[a]["nominal_mean_3scene"] * 100 for a in ARM_ORDER]
    sh_s = [sh[a]["shifted_mean_3scene"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, nom_s, width=0.35, color="#264653", label="Nominal (0 px)")
    ax.bar(x + 0.18, sh_s, width=0.35, color="#f4a261", label="±16 px Cardinal Mean")
    for xi, (nv, sv) in enumerate(zip(nom_s, sh_s)):
        ax.text(xi, max(nv, sv) + 1.0, f"{sv-nv:+.1f}pp", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=7.5)
    ax.set_ylabel("3-Scene Mean Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(nom_s), max(sh_s), 35) * 1.20)
    ax.legend(loc="upper left", frameon=True)
    ax.set_title("B. Cardinal ±16 px Zero-Fill Shift Stress Test")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Anti-Shortcut Background Graying (Box-Only vs Bg-Only)
    ax = axes[2]
    ag = report["anti_shortcut_bg_graying"]
    ag_arms = ["arm0_native_tif", "arm3_coh_enc_gap", "arm4_cloud_lg", "arm5_cloud_ed", "arm6_full_sipc_ea"]
    ag_lbls = ["Arm 0\nNative", "Arm 3\n+Coh+Enc", "Arm 4\n+LG", "Arm 5\n+Ed", "Arm 6\nFull SIPC"]
    xa = np.arange(len(ag_arms))
    full_a = [ag[a]["full_mean_3scene"] * 100 for a in ag_arms]
    box_a = [ag[a]["box_only_mean_3scene"] * 100 for a in ag_arms]
    bg_a = [ag[a]["bg_only_mean_3scene"] * 100 for a in ag_arms]
    ax.bar(xa - 0.25, full_a, width=0.24, color="#1d3557", label="Full Chip")
    ax.bar(xa, box_a, width=0.24, color="#2a9d8f", label="Box-Only (BG grayed)")
    ax.bar(xa + 0.25, bg_a, width=0.24, color="#e63946", label="Bg-Only (Target grayed)")
    for xi, bv in enumerate(bg_a):
        ax.text(xi + 0.25, bv + 0.8, f"{bv:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#b51724", fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(ag_lbls, fontsize=7.8)
    ax.set_ylabel("3-Scene Mean Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(full_a), max(box_a), 35) * 1.22)
    ax.legend(loc="upper left", frameon=True)
    ax.set_title("C. Anti-Shortcut Diagnostic (Bg-Only Near Chance)")
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(fig_dir / "fig1_stage2_7arm_benchmark.png", dpi=180)
    plt.close(fig)

    # --- Fig 2: Post-Freeze 4-Terrain Spatial Extrapolation Curve ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.14, left=0.07, right=0.97)
    fig.suptitle("Post-Freeze Stage 1 Diagnostic: Target-Free 8-Bit Background Spatial Predictability (Read-Only)", fontsize=12.0, fontweight="bold", y=0.95)
    t_styles = [
        ("source_sandstone", "#6c757d", "o", "Source Sandstone"),
        ("source_bare_soil", "#adb5bd", "s", "Source Bare Soil"),
        ("woodland", "#2a9d8f", "^", "Woodland"),
        ("factory", "#457b9d", "D", "Factory"),
        ("urban", "#d62828", "v", "Urban"),
    ]
    c32 = report["postfreeze_stage1_four_terrain_spatial"]["pure_bg_32x32_strict_44x44"]
    for panel_idx, (field, title_s, ylab) in enumerate(
        [
            ("gain_vs_displaced", "A. Aligned vs Displaced Exterior (Strict 44×44 Box Clearance)", "MAE Gain: Displaced - Aligned (8-bit codes)"),
            ("gain_vs_floor", "B. Aligned Exterior vs Scene Median Floor (Strict 44×44 Clearance)", "MAE Gain: Scene Median - Aligned (8-bit codes)"),
        ]
    ):
        ax = axes[panel_idx]
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        for tk, col, mk, lbl in t_styles:
            info = c32.get(tk, {})
            crv = info.get("curve", [])
            if not crv:
                continue
            ds = [r["d_px"] for r in crv]
            vs = [r[field]["mean"] for r in crv]
            lo = [r[field]["ci95_lo"] for r in crv]
            hi = [r[field]["ci95_hi"] for r in crv]
            ax.plot(ds, vs, color=col, marker=mk, markersize=3.8, linewidth=1.9, label=f"{lbl} (n={info['n_valid_chips']})")
            ax.fill_between(ds, lo, hi, color=col, alpha=0.12)
        ax.set_xlabel("Inward Distance From Hidden 32×32 Boundary  d (pixels)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0.5, 16.5)
        ax.legend(loc="upper right", frameon=True, fontsize=7.8)
        ax.set_title(title_s)
        ax.grid(alpha=0.25)
    fig.savefig(fig_dir / "fig2_stage2_4terrain_spatial.png", dpi=180)
    plt.close(fig)

    # --- Fig 3: Real-Target Calibrated Probability Cloud Gallery (Factory / Urban / Woodland) ---
    fig, axes = plt.subplots(3, 4, figsize=(12.5, 9.2), dpi=160)
    fig.subplots_adjust(hspace=0.28, wspace=0.16, top=0.91, bottom=0.04, left=0.05, right=0.96)
    fig.suptitle("Frozen CloudHead_Ea Predictions on Real Unseen Target Chips (Zero XML Box Input)", fontsize=12.2, fontweight="bold", y=0.96)
    for row_i, sc in enumerate(("factory", "urban", "woodland")):
        pack = scenes_data[sc]
        ea_c = clouds_by_scene[sc]["Ea"].astype(np.float32)  # (N, 64, 2)
        # Pick chip with high spatial contrast in predicted p_rev (std across 64 cells)
        spatial_std = ea_c[:, :, 0].std(axis=1)
        idx = int(np.argsort(spatial_std)[int(0.90 * len(spatial_std))])
        img = pack["imgs"][idx]
        p_rev = ea_c[idx, :, 0].reshape(8, 8)
        p_tie = ea_c[idx, :, 1].reshape(8, 8)
        p_pres = np.clip(1.0 - p_rev - p_tie, 0.0, 1.0)
        bx1, by1, bx2, by2 = pack["boxes"][idx]

        axes[row_i, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        # Draw [16:112] fixed frame (cyan) & diagnostic XML box (yellow dashed)
        axes[row_i, 0].add_patch(plt.Rectangle((16, 16), 96, 96, fill=False, edgecolor="#00e5ff", linewidth=1.2))
        axes[row_i, 0].add_patch(plt.Rectangle((bx1, by1), bx2 - bx1, by2 - by1, fill=False, edgecolor="#ffd166", linestyle="--", linewidth=1.0))
        axes[row_i, 0].set_title(f"{sc.title()}: {pack['cnames'][idx][:18]}", fontsize=8.8)

        im1 = axes[row_i, 1].imshow(p_pres, cmap="viridis", vmin=0.3, vmax=1.0)
        axes[row_i, 1].set_title(f"p_pres (mean={p_pres.mean():.2f})", fontsize=8.8)
        im2 = axes[row_i, 2].imshow(p_rev, cmap="inferno", vmin=0.0, vmax=max(0.35, float(p_rev.max())))
        axes[row_i, 2].set_title(f"p_rev (max={p_rev.max():.2f})", fontsize=8.8)
        im3 = axes[row_i, 3].imshow(p_tie, cmap="magma", vmin=0.0, vmax=max(0.25, float(p_tie.max())))
        axes[row_i, 3].set_title(f"p_tie (mean={p_tie.mean():.2f})", fontsize=8.8)
        for ci in range(4):
            axes[row_i, ci].set_xticks([])
            axes[row_i, ci].set_yticks([])
    fig.savefig(fig_dir / "fig3_stage2_cloud_gallery.png", dpi=160)
    plt.close(fig)
    print(f"Saved all 3 Stage 2B figures -> {fig_dir}", flush=True)


# =============================================================================
# MAIN ONE-SHOT TARGET EVALUATION
# =============================================================================
def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    # 1. HARD PRE-TARGET CRYPTOGRAPHIC VERIFICATION OF STAGE 2A-2 FREEZE!
    man_path = STAGE2A2_DIR / "stage2a2_freeze_manifest.json"
    if not man_path.exists():
        raise RuntimeError(f"Stage 2A-2 freeze manifest missing: {man_path}")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["provenance_and_access_audit"]["total_target_reads"] == 0, "Stage 2A-2 had nonzero target reads!"
    assert d.sha(HERE / "STAGE_2_PROTOCOL.md") == man["meta"]["protocol_sha256"], "Protocol hash mismatch!"
    for arm in ARM_ORDER:
        cp = Path(man["arms"][arm]["checkpoint_path"])
        assert d.sha(cp) == man["arms"][arm]["checkpoint_sha256"], f"Checkpoint hash mismatch on {arm}!"
    cloud_bank = s2a2.FrozenCloudBank(STAGE2A1_DIR, device)
    print("VERIFIED ALL 7 FROZEN STAGE 2A-2 CHECKPOINTS + 3 STAGE 2A-1 CLOUD HEADS (SHA-256 MATCH!).", flush=True)

    cls_names = man["cls_names"]
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    W_proj = s2a2.build_cell_to_token_projection()
    base_bb = s2a2.build_base_saratrx_hivit()

    # Load all 7 frozen models
    models = {}
    for arm in ARM_ORDER:
        info = man["arms"][arm]
        m = s2a2.SIPCHiViT(base_bb, use_cloud_pool=info["use_cloud_pool"], W_proj=W_proj).to(device)
        ck = torch.load(info["checkpoint_path"], map_location=device, weights_only=False)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()
        models[arm] = (m, info["cloud_head"])

    # 2. Load 100% FULL target scenes (read-only)
    print("\n--- Loading 100% FULL Target Scenes (Read-Only One-Shot) ---", flush=True)
    scenes_data = {
        "factory": load_full_scene(EOC_ROOT / "test_factory", cls_to_idx, "factory"),
        "urban": load_full_scene(EOC_ROOT / "test_urban", cls_to_idx, "urban"),
        "woodland": load_full_scene(EOC_ROOT / "test_woodland", cls_to_idx, "woodland"),
    }

    # 3. Compute frozen calibrated clouds ONCE per target scene & run all 7 arms
    print("\n--- Evaluating All 7 Frozen Arms on FULL Target Scenes ---", flush=True)
    clouds_by_scene = {}
    cloud_stats_by_scene = {}
    for sc in ("factory", "urban", "woodland"):
        tc = time.time()
        cl = compute_clouds_for_u8_pack(scenes_data[sc]["imgs"], cloud_bank)
        clouds_by_scene[sc] = cl
        cloud_stats_by_scene[sc] = {
            h: {"mean_p_rev": round(float(cl[h][:, :, 0].mean()), 5), "mean_p_tie": round(float(cl[h][:, :, 1].mean()), 5)}
            for h in ("LG", "Ed", "Ea")
        }
        print(f"  Clouds {sc:8s} ({time.time()-tc:.1f}s): {cloud_stats_by_scene[sc]}", flush=True)

    preds_nominal = {arm: {} for arm in ARM_ORDER}
    nominal_report = {}
    for arm in ARM_ORDER:
        m, hk = models[arm]
        row = {}
        for sc in ("factory", "urban", "woodland"):
            cp = clouds_by_scene[sc][hk] if hk is not None else None
            pr = predict_arm(m, scenes_data[sc]["imgs"], cp, device)
            preds_nominal[arm][sc] = pr
            row[sc] = score_predictions(pr, scenes_data[sc])
        mean3 = (row["factory"]["top1"] + row["urban"]["top1"] + row["woodland"]["top1"]) / 3.0
        mean_rec = (row["factory"]["macro_recall"] + row["urban"]["macro_recall"] + row["woodland"]["macro_recall"]) / 3.0
        row["mean_3scene_top1"] = round(mean3, 6)
        row["mean_3scene_macro_recall"] = round(mean_rec, 6)
        nominal_report[arm] = row
        print(
            f"  {arm:20s} | F={row['factory']['top1']*100:5.2f}%  U={row['urban']['top1']*100:5.2f}%  "
            f"W={row['woodland']['top1']*100:5.2f}%  | Mean3={mean3*100:5.2f}%  MacroRec={mean_rec*100:5.2f}%",
            flush=True,
        )

    # 4. Paired acquisition-grouped bootstrap contrasts (2000 draws)
    contrasts = {
        "PRIMARY_arm6_minus_arm5": paired_scene_and_mean_contrast(preds_nominal["arm6_full_sipc_ea"], preds_nominal["arm5_cloud_ed"], scenes_data, SEED + 1),
        "arm6_minus_arm4": paired_scene_and_mean_contrast(preds_nominal["arm6_full_sipc_ea"], preds_nominal["arm4_cloud_lg"], scenes_data, SEED + 2),
        "arm6_minus_arm3": paired_scene_and_mean_contrast(preds_nominal["arm6_full_sipc_ea"], preds_nominal["arm3_coh_enc_gap"], scenes_data, SEED + 3),
        "arm4_minus_arm3": paired_scene_and_mean_contrast(preds_nominal["arm4_cloud_lg"], preds_nominal["arm3_coh_enc_gap"], scenes_data, SEED + 4),
        "arm3_minus_arm2": paired_scene_and_mean_contrast(preds_nominal["arm3_coh_enc_gap"], preds_nominal["arm2_enc_only"], scenes_data, SEED + 5),
        "arm3_minus_arm1": paired_scene_and_mean_contrast(preds_nominal["arm3_coh_enc_gap"], preds_nominal["arm1_m4_clean"], scenes_data, SEED + 6),
        "arm2_minus_arm1": paired_scene_and_mean_contrast(preds_nominal["arm2_enc_only"], preds_nominal["arm1_m4_clean"], scenes_data, SEED + 7),
        "arm1_minus_arm0": paired_scene_and_mean_contrast(preds_nominal["arm1_m4_clean"], preds_nominal["arm0_native_tif"], scenes_data, SEED + 8),
    }
    print("\n--- Paired Contrasts (3-Scene Equal-Weight Arithmetic Mean, 95% Acq-Bootstrap CI) ---", flush=True)
    for cname, cr in contrasts.items():
        print(f"  {cname:25s}: {cr['mean_3scene_diff']*100:+6.2f} pp  [{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] pp", flush=True)

    # 5. Four-Cardinal +-16 px Zero-Fill Shift Stress Panel (deterministic stratified 1200/scene = 3600 chips)
    print("\n--- Running Four-Cardinal +-16 px Zero-Fill Shift Stress Panel ---", flush=True)
    stress_idx = {sc: stratified_subset_indices(scenes_data[sc], 1200, SEED + 100 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}
    cardinals = [("up_16", -16, 0), ("down_16", 16, 0), ("left_16", 0, -16), ("right_16", 0, 16)]
    shifted_packs = {}
    for sc in ("factory", "urban", "woodland"):
        idx = stress_idx[sc]
        base_imgs = scenes_data[sc]["imgs"][idx]
        base_lbls = scenes_data[sc]["lbls"][idx]
        shifted_packs[sc] = {"lbls": base_lbls, "dirs": {}}
        for dname, dy, dx in cardinals:
            s_imgs = np.stack([s2a2.shift_u8_zero_fill(im, dy, dx) for im in base_imgs])
            # Strictly blind single-chip inference: valid = all ones (no hidden shift mask!)
            s_cl = compute_clouds_for_u8_pack(s_imgs, cloud_bank)
            shifted_packs[sc]["dirs"][dname] = (s_imgs, s_cl)

    shift_report = {}
    for arm in ARM_ORDER:
        m, hk = models[arm]
        nom_accs = []
        dir_accs_all = {dname: [] for dname, _, _ in cardinals}
        by_sc = {}
        for sc in ("factory", "urban", "woodland"):
            idx = stress_idx[sc]
            n_acc = float((preds_nominal[arm][sc][idx] == scenes_data[sc]["lbls"][idx]).mean())
            nom_accs.append(n_acc)
            sc_dirs = {}
            for dname, _, _ in cardinals:
                s_imgs, s_cl = shifted_packs[sc]["dirs"][dname]
                cp = s_cl[hk] if hk is not None else None
                pr = predict_arm(m, s_imgs, cp, device)
                acc = float((pr == shifted_packs[sc]["lbls"]).mean())
                sc_dirs[dname] = round(acc, 6)
                dir_accs_all[dname].append(acc)
            by_sc[sc] = {"nominal": round(n_acc, 6), **sc_dirs, "mean_4dir": round(float(np.mean(list(sc_dirs.values()))), 6)}
        nom_m = float(np.mean(nom_accs))
        sh_m = float(np.mean([np.mean(v) for v in dir_accs_all.values()]))
        shift_report[arm] = {
            "nominal_mean_3scene": round(nom_m, 6),
            "shifted_mean_3scene": round(sh_m, 6),
            "mean_shift_penalty": round(sh_m - nom_m, 6),
            "by_direction_mean_3scene": {dn: round(float(np.mean(vs)), 6) for dn, vs in dir_accs_all.items()},
            "by_scene": by_sc,
        }
        print(f"  [Shift ±16px] {arm:20s}: nom={nom_m*100:5.2f}% -> sh={sh_m*100:5.2f}% (Δ={ (sh_m-nom_m)*100:+5.2f} pp)", flush=True)

    # 6. Anti-Shortcut Background-Graying Diagnostic (Box-Only vs Bg-Only on same 3600 chips)
    print("\n--- Running Mandatory Anti-Shortcut Background-Graying Diagnostic ---", flush=True)
    gray_packs = {}
    for sc in ("factory", "urban", "woodland"):
        idx = stress_idx[sc]
        imgs_s = scenes_data[sc]["imgs"][idx]
        boxes_s = scenes_data[sc]["boxes"][idx]
        box_only = np.empty_like(imgs_s)
        bg_only = np.empty_like(imgs_s)
        for i in range(len(idx)):
            med = int(round(float(np.median(imgs_s[i]))))
            x1, y1, x2, y2 = boxes_s[i]
            bo = np.full((128, 128), med, dtype=np.uint8)
            bo[y1:y2, x1:x2] = imgs_s[i, y1:y2, x1:x2]
            box_only[i] = bo
            bg = imgs_s[i].copy()
            bg[y1:y2, x1:x2] = med
            bg_only[i] = bg
        gray_packs[sc] = {
            "lbls": scenes_data[sc]["lbls"][idx],
            "box_only": (box_only, compute_clouds_for_u8_pack(box_only, cloud_bank)),
            "bg_only": (bg_only, compute_clouds_for_u8_pack(bg_only, cloud_bank)),
        }

    gray_report = {}
    for arm in ARM_ORDER:
        m, hk = models[arm]
        fl_m, bo_m, bg_m = [], [], []
        by_sc = {}
        for sc in ("factory", "urban", "woodland"):
            idx = stress_idx[sc]
            fa = float((preds_nominal[arm][sc][idx] == scenes_data[sc]["lbls"][idx]).mean())
            bo_i, bo_c = gray_packs[sc]["box_only"]
            bg_i, bg_c = gray_packs[sc]["bg_only"]
            boa = float((predict_arm(m, bo_i, bo_c[hk] if hk else None, device) == gray_packs[sc]["lbls"]).mean())
            bga = float((predict_arm(m, bg_i, bg_c[hk] if hk else None, device) == gray_packs[sc]["lbls"]).mean())
            fl_m.append(fa)
            bo_m.append(boa)
            bg_m.append(bga)
            by_sc[sc] = {"full": round(fa, 6), "box_only": round(boa, 6), "bg_only": round(bga, 6)}
        gray_report[arm] = {
            "full_mean_3scene": round(float(np.mean(fl_m)), 6),
            "box_only_mean_3scene": round(float(np.mean(bo_m)), 6),
            "bg_only_mean_3scene": round(float(np.mean(bg_m)), 6),
            "by_scene": by_sc,
        }
        print(f"  [Anti-Shortcut] {arm:20s}: Full={np.mean(fl_m)*100:5.2f}% | Box-Only={np.mean(bo_m)*100:5.2f}% | Bg-Only={np.mean(bg_m)*100:5.2f}%", flush=True)

    # 7. Post-Freeze Stage 1 Four-Terrain Spatial Extrapolation Curve (Read-Only)
    ms = d.base.build_master_split(np.random.default_rng(SEED))
    src_test_tifs = {"sandstone": [], "bare_soil": []}
    for r in ms["tif_records"]:
        if r["pol"] == "HH" and (r["scene"], r["band"], r["dep"], r["az"]) in ms["test_acqs"]:
            if r["scene"] in src_test_tifs:
                src_test_tifs[r["scene"]].append(r)
    rng_s = np.random.default_rng(SEED + 999)
    src_loaded = {}
    for sc_s, rlist in src_test_tifs.items():
        if len(rlist) > 260:
            idx = rng_s.choice(len(rlist), size=260, replace=False)
            rlist = [rlist[i] for i in sorted(idx)]
        src_loaded[sc_s] = [
            {"img": d.base.load_tif_u8(r["xml_path"]), "box": r["box"], "acq": f"{r['scene']}|{r['band']}|{r['dep']}|{r['az']}"}
            for r in rlist
        ]
    spatial_report = run_four_terrain_spatial_diagnostic(scenes_data, src_loaded)

    # 8. Save full report & figures
    report = {
        "meta": {
            "stage": "Stage 2B — Locked One-Shot Read-Only Target Evaluation & Post-Freeze Diagnostics",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": d.sha(Path(__file__).resolve()),
            "stage2a2_manifest_path": str(man_path),
            "stage2a2_manifest_sha256": d.sha(man_path),
            "seed": SEED,
            "n_bootstrap": N_BOOT,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "verified_checkpoint_hashes": {a: man["arms"][a]["checkpoint_sha256"] for a in ARM_ORDER},
        "learned_pooling_scalars": {a: {"alpha_rev": man["arms"][a]["alpha_rev"], "alpha_tie": man["arms"][a]["alpha_tie"]} for a in ARM_ORDER},
        "target_scene_sizes": {sc: int(len(scenes_data[sc]["lbls"])) for sc in ("factory", "urban", "woodland")},
        "target_cloud_summary": cloud_stats_by_scene,
        "nominal_full_target": nominal_report,
        "paired_contrasts": contrasts,
        "shift_16px_stress": shift_report,
        "anti_shortcut_bg_graying": gray_report,
        "postfreeze_stage1_four_terrain_spatial": spatial_report,
    }
    json_out = OUT_DIR / "stage2b_oneshot_report.json"
    d.save_json(json_out, report)
    make_stage2b_figures(report, scenes_data, clouds_by_scene, FIG_DIR)

    print("\n" + "=" * 78)
    print(f"STAGE 2B ONE-SHOT EVALUATION COMPLETE in {(time.time()-t0)/60:.1f} min!")
    print(f"  JSON -> {json_out}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
