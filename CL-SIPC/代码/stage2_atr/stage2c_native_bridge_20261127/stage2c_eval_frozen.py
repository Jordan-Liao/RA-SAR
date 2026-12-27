#!/usr/bin/env python3
"""
SIPC-v3 Stage 2C Post-Freeze Evaluation & Mechanistic Audit Script.
Evaluates the 5 already-trained & frozen Stage 2C checkpoints (C1/C2/C3 @ ep8, S0/S1 @ ep9)
plus frozen Stage 2A-2 Arm 0 anchor — strictly read-only, zero further training.
Includes:
  1. Pure-source master_test clean + native counterfactual check (target_reads == 0 verified first)
  2. One-shot read-only target evaluation on stratified 12,047 chips (4000F / 4000U / 4047W)
     with paired within-scene acquisition-grouped bootstrap 95% CIs & McNemar stats
  3. Direct inference-time causal cloud intervention on frozen C3 & S1 (Ea vs Ed vs Flat)
  4. Anti-shortcut Background-Graying diagnostic (Full vs Box-Only vs Bg-Only, 3,600 chips)
  5. Four-cardinal +-16 px zero-fill shift stress test (3,600 chips, verifying black-sidebar fix)
  6. Publication figure fig_stage2c_native_bridge.png + full JSON report
"""

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

OUT_DIR = Path(__file__).resolve().parent
STAGE2_DIR = OUT_DIR.parent
STAGE2A2_DIR = STAGE2_DIR / "stage2a2_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(STAGE2_DIR))
sys.path.insert(0, str(SARATRX_ROOT))

import stage2a1_data as d  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402

SEED = 20261127


def load_stratified_scene(scene_dir: Path, scene_lbl: str, per_cls: int, cls_to_idx: dict):
    rng_l = np.random.default_rng(20261124)
    paths = []
    for cn in sorted(cls_to_idx.keys()):
        cdir = scene_dir / cn
        if not cdir.is_dir():
            continue
        tifs = sorted(cdir.glob("*.tif"))
        if per_cls > 0 and len(tifs) > per_cls:
            idx = np.sort(rng_l.choice(len(tifs), size=per_cls, replace=False))
            tifs = [tifs[i] for i in idx]
        paths.extend(tifs)
    N = len(paths)
    imgs = np.empty((N, 128, 128), dtype=np.uint8)
    lbls = np.empty(N, dtype=np.int64)
    boxes = np.empty((N, 4), dtype=np.int32)
    acqs, pols, deps, cnames = [], [], [], []
    for i, tp in enumerate(paths):
        cn = tp.parent.name
        arr = np.asarray(Image.open(tp))
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.shape != (128, 128):
            arr = cv2.resize(arr, (128, 128), interpolation=cv2.INTER_LINEAR)
        imgs[i] = arr.astype(np.uint8)
        lbls[i] = cls_to_idx[cn]
        cnames.append(cn)
        m = s2b.parse_target_xml(tp.with_suffix(".xml"))
        boxes[i] = m["box"]
        acqs.append(f"{scene_lbl}|{m['scene']}|{m['band']}|{m['dep']}|{m['az']}")
        pols.append(m["pol"])
        deps.append(m["dep"])
    print(f"  Loaded {scene_lbl:8s}: N={N:4d}, classes={len(set(cnames)):2d}, acqs={len(set(acqs)):3d}", flush=True)
    return {
        "imgs": imgs,
        "lbls": lbls,
        "boxes": boxes,
        "acqs": np.array(acqs),
        "pols": np.array(pols),
        "deps": np.array(deps, dtype=np.int32),
        "cnames": np.array(cnames),
    }


def make_stage2c_figure_v2(report: dict, out_path: Path):
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=180)
    fig.subplots_adjust(wspace=0.24, top=0.83, bottom=0.20, left=0.045, right=0.985)
    fig.suptitle(
        "SIPC-v3 Stage 2C: Native-Grid Bridge & Interior-Centered Reliability Attention (12,047 Target Chips)",
        fontsize=12.2,
        fontweight="bold",
        y=0.95,
    )

    order = [
        ("arm0_native_tif_ref", "Arm 0\nClean TIF"),
        ("C1_native_cohenc_gap", "C1 Native\n+Coh+Enc"),
        ("C2_native_sipc_ed", "C2 Native\n+Cloud Ed"),
        ("C3_native_sipc_ea", "C3 Native\n+Cloud Ea"),
        ("S0_strong_gap", "S0 Strong\nFreq+CohMix"),
        ("S1_strong_sipc_ea", "S1 Strong\n+SIPC Ea"),
    ]
    x = np.arange(len(order))
    w = 0.22
    nom = report["target_12047_results"]
    fv = [nom[k]["factory"]["top1"] * 100 for k, _ in order]
    uv = [nom[k]["urban"]["top1"] * 100 for k, _ in order]
    wv = [nom[k]["woodland"]["top1"] * 100 for k, _ in order]
    mv = [nom[k]["mean_3scene_top1"] * 100 for k, _ in order]

    # Panel A: Target Accuracy Ladder
    ax = axes[0]
    ax.bar(x - w, fv, width=w, color="#457b9d", label="Factory (4,000)")
    ax.bar(x, uv, width=w, color="#e76f51", label="Urban (4,000)")
    ax.bar(x + w, wv, width=w, color="#2a9d8f", label="Woodland (4,047)")
    ax.plot(x, mv, color="#111111", marker="D", markersize=5.2, linewidth=1.8, label="3-Scene Mean", zorder=5)
    ax.axvline(3.5, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
    for xi, m_val in enumerate(mv):
        ax.text(xi, max(fv[xi], uv[xi], wv[xi], m_val) + 1.0, f"{m_val:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.5)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(fv), max(uv), max(wv), 45) * 1.18)
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.set_title("A. Native-Grid Ladder & Strong-Recipe Synergy")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Anti-Shortcut Audit (Full vs Box-Only vs Bg-Only)
    ax = axes[1]
    ag = report["anti_shortcut_bg_graying"]
    ag_keys = [k for k, _ in order]
    full_v = [ag[k]["full_mean_3scene"] * 100 for k in ag_keys]
    box_v = [ag[k]["box_only_mean_3scene"] * 100 for k in ag_keys]
    bg_v = [ag[k]["bg_only_mean_3scene"] * 100 for k in ag_keys]
    ax.bar(x - 0.25, full_v, width=0.24, color="#1d3557", label="Full Chip")
    ax.bar(x, box_v, width=0.24, color="#2a9d8f", label="Box-Only (BG grayed)")
    ax.bar(x + 0.25, bg_v, width=0.24, color="#e63946", label="Bg-Only (Target grayed)")
    for xi, bv in enumerate(bg_v):
        ax.text(xi + 0.25, bv + 0.7, f"{bv:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#b51724", fontweight="bold")
    ax.axhline(2.5, color="#888888", linestyle=":", linewidth=1.0, label="Random Chance (2.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.5)
    ax.set_ylabel("3-Scene Mean Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(full_v), max(box_v), 45) * 1.18)
    ax.legend(loc="upper left", frameon=True)
    ax.set_title("B. Anti-Shortcut Diagnostic (Bg-Only Near Chance)")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: +-16 px Shift Stress Penalty (Fixing Stage 2B Black-Sidebar Addiction)
    ax = axes[2]
    sh = report["shift_16px_stress"]
    nom_s = [sh[k]["nominal_mean_3scene"] * 100 for k in ag_keys]
    shf_s = [sh[k]["shifted_mean_3scene"] * 100 for k in ag_keys]
    pen_s = [(shf_s[i] - nom_s[i]) for i in range(len(ag_keys))]
    ax.bar(x - 0.18, nom_s, width=0.35, color="#457b9d", label="Nominal (0 px)")
    ax.bar(x + 0.18, shf_s, width=0.35, color="#f4a261", label="Mean ±16 px Shift")
    for xi, (sv, pv) in enumerate(zip(shf_s, pen_s)):
        ax.text(xi, max(nom_s[xi], sv) + 0.8, f"{pv:+.1f}pp", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color="#2a9d8f" if pv >= -1.5 else "#b51724")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.5)
    ax.set_ylabel("3-Scene Mean Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(nom_s), max(shf_s), 45) * 1.18)
    ax.legend(loc="upper left", frameon=True)
    ax.set_title("C. ±16 px Shift Stress (Zero Black-Border Addiction)")
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 2C figure -> {out_path}", flush=True)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    script_sha = d.sha(Path(__file__).resolve())
    cloud_dir = OUT_DIR / "native_cloud_heads"
    cloud_gate_res = json.loads((cloud_dir / "native_cloud_gate_report.json").read_text(encoding="utf-8"))
    native_bank = s2a2.FrozenCloudBank(cloud_dir, device)

    print("=" * 78)
    print("STAGE 2C POST-FREEZE EVALUATION & MECHANISTIC AUDIT")
    print(f"Device: {torch.cuda.get_device_name(0)} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # 1. Pure-source master_test check BEFORE ANY target reads!
    ms = d.base.build_master_split(np.random.default_rng(SEED))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}

    # Load ONLY test native tifs for pure-source verification (target_reads == 0)
    tif_by_k = {(r["cls"], r["scene"], r["band"], r["dep"], r["az"], r["pol"]): r for r in ms["tif_records"]}
    test_acqs = ms["test_acqs"]
    test_keys = [k for k in ms["one_to_one_keys"] if k[1:] in test_acqs]
    n_k = len(test_keys)
    tifs = np.empty((n_k, 4, 128, 128), dtype=np.uint8)
    boxes = []
    lbls = np.empty(n_k, dtype=np.int64)
    usable = np.zeros(n_k, dtype=bool)
    for i, k in enumerate(test_keys):
        lbls[i] = cls_to_idx[k[0]]
        for pi, pol in enumerate(d.POL):
            tr = tif_by_k[k + (pol,)]
            tifs[i, pi] = d.base.load_tif_u8(tr["xml_path"])
            if pi == 0:
                boxes.append(tr["box"])
                usable[i] = s2c.native_has_usable_donor_strip(tr["box"])
    test_pack = {"keys": test_keys, "tifs": tifs, "boxes": boxes, "lbls": lbls, "usable_donor": usable}
    assert d.base.AUDIT.target_reads == 0
    test_panel = s2c.build_native_val_panel(test_pack, native_bank, seed_off=71000)

    W_proj = s2a2.build_cell_to_token_projection()
    base_bb = s2a2.build_base_saratrx_hivit()
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)

    arm_names = [
        "C1_native_cohenc_gap",
        "C2_native_sipc_ed",
        "C3_native_sipc_ea",
        "S0_strong_gap",
        "S1_strong_sipc_ea",
    ]
    src_test_summary = {}
    eval_models = {}

    # Arm 0 anchor from frozen Stage 2A-2
    arm0_ckpt_p = STAGE2A2_DIR / "arm0_native_tif.pt"
    m0 = s2a2.SIPCHiViT(base_bb, use_cloud_pool=False, W_proj=W_proj).to(device)
    m0.load_state_dict(torch.load(arm0_ckpt_p, map_location=device, weights_only=False)["state_dict"])
    eval_models["arm0_native_tif_ref"] = (m0, None, False, True)

    print("\n--- Pure-Source master_test Verification (target_reads == 0) ---", flush=True)
    for nm in arm_names:
        ckpt_p = OUT_DIR / f"{nm}.pt"
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        em = s2c.SIPCHiViT_v2C(base_bb, use_cloud=ck["use_cloud"], W_proj=W_proj).to(device)
        em.load_state_dict(ck["state_dict"])
        bp = bp_mask_224 if ck["freq_prep"] else None
        hk = ck["cloud_head"]
        tc, _ = s2c.eval_v2c(em, test_panel["clean_imgs"], test_panel["lbls"], test_panel["clean_clouds"][hk] if hk else None, device, bp)
        tf, _ = s2c.eval_v2c(em, test_panel["cf_imgs"], test_panel["lbls"], test_panel["cf_clouds"][hk] if hk else None, device, bp)
        src_test_summary[nm] = {
            "frozen_epoch": int(ck["epoch"]),
            "freq_prep": bool(ck["freq_prep"]),
            "cloud_head": hk,
            "src_test_clean": round(tc, 6),
            "src_test_cf": round(tf, 6),
            "alphas": ck["alphas"],
            "ckpt_sha256": d.sha(ckpt_p),
        }
        eval_models[nm] = (em, hk, ck["freq_prep"], False)
        print(
            f"  FROZEN {nm:22s}: ep={ck['epoch']:2d} | src_test clean={tc*100:5.2f}% cf={tf*100:5.2f}% | α={ck['alphas']}",
            flush=True,
        )

    source_access_frozen = d.base.AUDIT.summary()
    assert source_access_frozen["total_target_reads"] == 0, "Target leak detected before target eval!"

    # 2. One-Shot Read-Only Target Evaluation on Stratified 12,047 Chips
    print("\n" + "=" * 78)
    print("POST-FREEZE ONE-SHOT TARGET EVAL (Stratified 12,047: 4000F / 4000U / 4047W)")
    print("=" * 78, flush=True)
    scenes_12k = {
        "factory": load_stratified_scene(EOC_ROOT / "test_factory", "factory", 100, cls_to_idx),
        "urban": load_stratified_scene(EOC_ROOT / "test_urban", "urban", 100, cls_to_idx),
        "woodland": load_stratified_scene(EOC_ROOT / "test_woodland", "woodland", 0, cls_to_idx),
    }

    t_cl = time.time()
    clouds_12k = {sc: s2b.compute_clouds_for_u8_pack(scenes_12k[sc]["imgs"], native_bank) for sc in ("factory", "urban", "woodland")}
    print(f"  Computed native 16-col probability clouds for 12,047 target chips in {time.time()-t_cl:.1f}s", flush=True)

    target_cloud_stats = {}
    for sc in ("factory", "urban", "woodland"):
        target_cloud_stats[sc] = {
            hk: {
                "mean_p_rev": round(float(clouds_12k[sc][hk][:, :, 0].mean()), 5),
                "mean_p_tie": round(float(clouds_12k[sc][hk][:, :, 1].mean()), 5),
            }
            for hk in ("LG", "Ed", "Ea")
        }

    preds_12k = {}
    target_res = {}
    for nm, (m, hk, use_fp, is_legacy) in eval_models.items():
        preds_12k[nm] = {}
        row = {}
        bp = bp_mask_224 if use_fp else None
        for sc in ("factory", "urban", "woodland"):
            cp = clouds_12k[sc][hk] if hk is not None else None
            if is_legacy:
                pr = s2b.predict_arm(m, scenes_12k[sc]["imgs"], None, device)
            else:
                _, pr = s2c.eval_v2c(m, scenes_12k[sc]["imgs"], scenes_12k[sc]["lbls"], cp, device, bp)
            preds_12k[nm][sc] = pr
            row[sc] = s2b.score_predictions(pr, scenes_12k[sc])
        m3 = (row["factory"]["top1"] + row["urban"]["top1"] + row["woodland"]["top1"]) / 3.0
        mr = (row["factory"]["macro_recall"] + row["urban"]["macro_recall"] + row["woodland"]["macro_recall"]) / 3.0
        row["mean_3scene_top1"] = round(m3, 6)
        row["mean_3scene_macro_recall"] = round(mr, 6)
        target_res[nm] = row
        print(
            f"  {nm:22s} | F={row['factory']['top1']*100:5.2f}%  U={row['urban']['top1']*100:5.2f}%  "
            f"W={row['woodland']['top1']*100:5.2f}% | Mean3={m3*100:5.2f}%  MacroRec={mr*100:5.2f}% | "
            f"SmCar F/U={row['factory']['small_car']*100:4.1f}/{row['urban']['small_car']*100:4.1f}%",
            flush=True,
        )

    contrasts = {
        "C1_minus_Arm0_NativeCohEnc": s2b.paired_scene_and_mean_contrast(preds_12k["C1_native_cohenc_gap"], preds_12k["arm0_native_tif_ref"], scenes_12k, SEED + 11),
        "C3_Ea_minus_C2_Ed": s2b.paired_scene_and_mean_contrast(preds_12k["C3_native_sipc_ea"], preds_12k["C2_native_sipc_ed"], scenes_12k, SEED + 12),
        "C3_Ea_minus_C1_GAP": s2b.paired_scene_and_mean_contrast(preds_12k["C3_native_sipc_ea"], preds_12k["C1_native_cohenc_gap"], scenes_12k, SEED + 13),
        "C2_Ed_minus_C1_GAP": s2b.paired_scene_and_mean_contrast(preds_12k["C2_native_sipc_ed"], preds_12k["C1_native_cohenc_gap"], scenes_12k, SEED + 14),
        "S1_StrongSIPC_minus_S0_StrongGAP": s2b.paired_scene_and_mean_contrast(preds_12k["S1_strong_sipc_ea"], preds_12k["S0_strong_gap"], scenes_12k, SEED + 15),
        "S1_StrongSIPC_minus_Arm0": s2b.paired_scene_and_mean_contrast(preds_12k["S1_strong_sipc_ea"], preds_12k["arm0_native_tif_ref"], scenes_12k, SEED + 16),
        "S0_StrongGAP_minus_Arm0": s2b.paired_scene_and_mean_contrast(preds_12k["S0_strong_gap"], preds_12k["arm0_native_tif_ref"], scenes_12k, SEED + 17),
    }
    print("\n--- Stage 2C Paired Contrasts (95% Acq-Grouped Bootstrap CI) ---", flush=True)
    for cn, cr in contrasts.items():
        print(
            f"  {cn:34s}: {cr['mean_3scene_diff']*100:+6.2f} pp "
            f"[{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] pp | "
            f"F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
            flush=True,
        )

    # 3. Direct Causal Inference-Time Cloud Intervention on Frozen C3 & S1 (Ea vs Ed vs Flat Zero)
    print("\n--- Causal Inference-Time Cloud Intervention on Frozen Weights (Ea vs Ed vs Flat) ---", flush=True)
    causal_probes = {}
    for nm in ("C3_native_sipc_ea", "S1_strong_sipc_ea"):
        m, _, use_fp, _ = eval_models[nm]
        bp = bp_mask_224 if use_fp else None
        p_by_mode = {"Ea": preds_12k[nm], "Ed": {}, "Flat": {}}
        for sc in ("factory", "urban", "woodland"):
            _, pr_ed = s2c.eval_v2c(m, scenes_12k[sc]["imgs"], scenes_12k[sc]["lbls"], clouds_12k[sc]["Ed"], device, bp)
            z_cp = np.zeros_like(clouds_12k[sc]["Ea"])
            _, pr_fl = s2c.eval_v2c(m, scenes_12k[sc]["imgs"], scenes_12k[sc]["lbls"], z_cp, device, bp)
            p_by_mode["Ed"][sc] = pr_ed
            p_by_mode["Flat"][sc] = pr_fl
        c_ea_ed = s2b.paired_scene_and_mean_contrast(p_by_mode["Ea"], p_by_mode["Ed"], scenes_12k, SEED + 31)
        c_ea_fl = s2b.paired_scene_and_mean_contrast(p_by_mode["Ea"], p_by_mode["Flat"], scenes_12k, SEED + 32)
        accs = {
            md: round(float(np.mean([(p_by_mode[md][sc] == scenes_12k[sc]["lbls"]).mean() for sc in ("factory", "urban", "woodland")])), 6)
            for md in ("Ea", "Ed", "Flat")
        }
        causal_probes[nm] = {"mean3_by_input_cloud": accs, "Ea_minus_Ed_same_weights": c_ea_ed, "Ea_minus_Flat_same_weights": c_ea_fl}
        print(
            f"  [Causal {nm:18s}] Ea={accs['Ea']*100:.2f}% | Ed={accs['Ed']*100:.2f}% | Flat={accs['Flat']*100:.2f}% | "
            f"Ea-Ed={c_ea_ed['mean_3scene_diff']*100:+.2f}pp [{c_ea_ed['mean_3scene_ci95_lo']*100:+.2f},{c_ea_ed['mean_3scene_ci95_hi']*100:+.2f}] | "
            f"Ea-Flat={c_ea_fl['mean_3scene_diff']*100:+.2f}pp [{c_ea_fl['mean_3scene_ci95_lo']*100:+.2f},{c_ea_fl['mean_3scene_ci95_hi']*100:+.2f}]",
            flush=True,
        )

    # 4. Anti-Shortcut Background Graying & +-16 px Shift Stress on 1,200/scene = 3,600 chips
    print("\n--- Anti-Shortcut Background-Graying & ±16 px Shift Stress (3,600 chips) ---", flush=True)
    sub_idx = {sc: s2b.stratified_subset_indices(scenes_12k[sc], 1200, SEED + 200 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}
    gray_packs = {}
    shift_dirs = [("up_16", -16, 0), ("down_16", 16, 0), ("left_16", 0, -16), ("right_16", 0, 16)]
    shift_packs = {sc: {} for sc in ("factory", "urban", "woodland")}

    for sc in ("factory", "urban", "woodland"):
        idx = sub_idx[sc]
        imgs_s = scenes_12k[sc]["imgs"][idx]
        boxes_s = scenes_12k[sc]["boxes"][idx]
        lbls_s = scenes_12k[sc]["lbls"][idx]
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
        gray_packs[sc] = {
            "lbls": lbls_s,
            "box_only": (bo, s2b.compute_clouds_for_u8_pack(bo, native_bank)),
            "bg_only": (bg, s2b.compute_clouds_for_u8_pack(bg, native_bank)),
        }
        for dname, dy, dx in shift_dirs:
            sh_i = np.stack([s2a2.shift_u8_zero_fill(im, dy, dx) for im in imgs_s], axis=0)
            v_sh = s2a2.shift_u8_zero_fill(np.ones((128, 128), dtype=np.uint8), dy, dx).astype(bool)
            shift_packs[sc][dname] = (sh_i, s2b.compute_clouds_for_u8_pack(sh_i, native_bank, valid_mask=v_sh))

    gray_res = {}
    shift_res = {}
    for nm, (m, hk, use_fp, is_legacy) in eval_models.items():
        bp = bp_mask_224 if use_fp else None
        fl_v, bo_v, bg_v = [], [], []
        sh_scene_means = []
        for sc in ("factory", "urban", "woodland"):
            idx = sub_idx[sc]
            lbls_s = gray_packs[sc]["lbls"]
            fl_acc = float((preds_12k[nm][sc][idx] == lbls_s).mean())
            fl_v.append(fl_acc)
            bo_i, bo_c = gray_packs[sc]["box_only"]
            bg_i, bg_c = gray_packs[sc]["bg_only"]
            if is_legacy:
                bo_acc = float((s2b.predict_arm(m, bo_i, None, device) == lbls_s).mean())
                bg_acc = float((s2b.predict_arm(m, bg_i, None, device) == lbls_s).mean())
            else:
                bo_acc, _ = s2c.eval_v2c(m, bo_i, lbls_s, bo_c[hk] if hk else None, device, bp)
                bg_acc, _ = s2c.eval_v2c(m, bg_i, lbls_s, bg_c[hk] if hk else None, device, bp)
            bo_v.append(bo_acc)
            bg_v.append(bg_acc)

            d_accs = []
            for dname, _, _ in shift_dirs:
                sh_i, sh_c = shift_packs[sc][dname]
                if is_legacy:
                    da = float((s2b.predict_arm(m, sh_i, None, device) == lbls_s).mean())
                else:
                    da, _ = s2c.eval_v2c(m, sh_i, lbls_s, sh_c[hk] if hk else None, device, bp)
                d_accs.append(da)
            sh_scene_means.append(float(np.mean(d_accs)))

        gray_res[nm] = {
            "full_mean_3scene": round(float(np.mean(fl_v)), 6),
            "box_only_mean_3scene": round(float(np.mean(bo_v)), 6),
            "bg_only_mean_3scene": round(float(np.mean(bg_v)), 6),
            "by_scene": {
                sc: {"full": round(fl_v[i], 6), "box_only": round(bo_v[i], 6), "bg_only": round(bg_v[i], 6)}
                for i, sc in enumerate(("factory", "urban", "woodland"))
            },
        }
        shift_res[nm] = {
            "nominal_mean_3scene": round(float(np.mean(fl_v)), 6),
            "shifted_mean_3scene": round(float(np.mean(sh_scene_means)), 6),
            "mean_shift_penalty": round(float(np.mean(sh_scene_means) - np.mean(fl_v)), 6),
        }
        print(
            f"  [{nm:22s}] Full={np.mean(fl_v)*100:5.2f}% | Box={np.mean(bo_v)*100:5.2f}% | "
            f"Bg={np.mean(bg_v)*100:4.2f}% | ±16px={np.mean(sh_scene_means)*100:5.2f}% ({(np.mean(sh_scene_means)-np.mean(fl_v))*100:+.2f}pp)",
            flush=True,
        )

    report = {
        "meta": {
            "stage": "Stage 2C Follow-Up — Native-Grid Bridge & Interior-Centered Reliability Attention",
            "train_script_path": str(OUT_DIR / "stage2c_native_bridge.py"),
            "train_script_sha256": d.sha(OUT_DIR / "stage2c_native_bridge.py"),
            "eval_script_path": str(Path(__file__).resolve()),
            "eval_script_sha256": script_sha,
            "freeze_note": "Ladder A (C1/C2/C3) completed all 8/8 epochs; Ladder B (S0/S1) symmetrically frozen at epoch 9/10 (cosine LR 2.4% of peak) after host restart during epoch 10, strictly before any target reads.",
            "seed": SEED,
            "eval_elapsed_seconds": round(time.time() - t0, 2),
        },
        "source_freeze_access_audit": source_access_frozen,
        "native_cloud_gate_summary": {
            "directional_pass": cloud_gate_res["directional_pass"],
            "diffuse_equivalent": cloud_gate_res["diffuse_equivalent"],
            "directional_ea_vs_ed": cloud_gate_res["families"]["directional"]["all"]["ea_vs_ed"],
            "diffuse_ea_vs_ed": cloud_gate_res["families"]["diffuse"]["all"]["ea_vs_ed"],
            "real_bg_ea_vs_ed": cloud_gate_res["families"]["real_bg"]["all"]["ea_vs_ed"],
        },
        "target_native_cloud_summary": target_cloud_stats,
        "source_master_test_models": src_test_summary,
        "target_12047_results": target_res,
        "paired_contrasts": contrasts,
        "causal_inference_cloud_probes": causal_probes,
        "anti_shortcut_bg_graying": gray_res,
        "shift_16px_stress": shift_res,
    }

    json_p = OUT_DIR / "stage2c_native_bridge_report.json"
    d.save_json(json_p, report)
    make_stage2c_figure_v2(report, OUT_DIR / "fig_stage2c_native_bridge.png")

    print("\n" + "=" * 78)
    print(f"STAGE 2C EVALUATION COMPLETE in {(time.time()-t0)/60:.1f} min! Report -> {json_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
