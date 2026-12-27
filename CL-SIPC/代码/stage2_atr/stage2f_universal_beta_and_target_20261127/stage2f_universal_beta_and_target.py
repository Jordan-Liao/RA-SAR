#!/usr/bin/env python3
"""
Stage 2F: Universal Deployable Beta Lock (Pure Source, target_reads == 0)
        + Frozen-Backbone Real Target Re-Evaluation (Full 77,791 EOC_scene + 12,047 Subset).

Strictly follows reviewer protocol:
  Phase 1 (100% Pure Source, assert total_target_reads == 0 before Phase 2):
    - For each (backbone in {S1 [Primary], C3 [Replication]}, cloud_family in {M1_MLP_v2 [Primary], M2_Cloud2D_v2 [Contrast]}):
      * Freeze ONE single deployable universal beta* strictly on pure-source master_val (32 acqs)
        maximizing equal-weight 3-panel accuracy J(beta) = (Acc_A + Acc_B + Acc_C) / 3
        (tie-broken by equal-weight 3-panel margin).
      * Re-report all 3 pure-source master_test panels (A, B, C; 4,896 chips / 48 acqs each)
        under that SINGLE universal beta* to verify whether one beta preserves mild Panel A
        while retaining Panel B & Panel C gains!
      * Write universal_beta_lock.json & assert total_target_reads == 0 BEFORE opening any target file!

  Phase 2 (Frozen Read-Only Real Target Re-Evaluation — ZERO training, ZERO target beta tuning):
    - Explicitly labeled as "Frozen Re-Evaluation on Previously Evaluated EOC_scene Benchmark"
      (all 77,791 real target chips: Factory 31,843 / Urban 41,901 / Woodland 4,047, plus exact
      Stage 2C 12,047-chip parity subset). Zero unseen target acquisitions remain in EOC_scene.
    - Evaluates on identical target chips:
      * S0_strong_gap (independent plain GAP strong baseline)
      * C1_native_cohenc_gap (independent plain GAP raw-8bit baseline for C3 replication)
      * Frozen S1 & C3 (Attn+Pool) with: Pure_GAP (dp_rev=0, dp_tie=0), Flat_rev (dp_rev=0, shared p_tie),
        and for both M1_MLP_v2 & M2_Cloud2D_v2 at locked pure-source universal beta*:
        LG, Ed_rand, Ea, Ea_infer_disp (all sharing identical p_tie map!).
    - Reports Equal-Weight (F+U+W)/3 Top-1, Macro-Recall, SmallCar/LargeTruck, paired within-scene
      acquisition-grouped bootstrap 95% CIs (2,000 draws), 3-region real-target cloud physics audit
      (Vehicle / Bright Clutter / Quiet BG), and anti-shortcut background-graying (3,600 chips).

Output dir:
  F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage2f_universal_beta_and_target_20261127\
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
STAGE2C_DIR = STAGE2_DIR / "stage2c_native_bridge_20261127"
STAGE2D_DIR = STAGE2_DIR / "stage2d_oracle_reversal_gate_20261127"
STAGE2E_DIR = STAGE2_DIR / "stage2e_cloudhead_v2_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

sys.path.insert(0, str(STAGE2E_DIR))
sys.path.insert(0, str(STAGE2D_DIR))
sys.path.insert(0, str(STAGE2C_DIR))
sys.path.insert(0, str(STAGE2_DIR))
sys.path.insert(0, str(SARATRX_ROOT))

import stage2a1_data as d  # noqa: E402
import stage2a1_run as r2a1  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2d_oracle_reversal_gate as s2d  # noqa: E402
import stage2e_cloudhead_v2 as s2e  # noqa: E402

SEED = 20261127
BETA_UNIV_GRID = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0]
RAND_SHIFTS = np.array([2, 3, 4, 5, 6], dtype=np.int64)


# =============================================================================
# LOAD FROZEN STAGE 2E M1 & M2 CLOUD HEADS WITH SHA-256 VERIFICATION
# =============================================================================
def load_frozen_m1_bank(m1_dir: Path, device: torch.device) -> dict:
    meta = json.loads((m1_dir / "frozen_heads.json").read_text(encoding="utf-8"))
    sc = np.load(m1_dir / "feature_scalers.npz")
    norm = {k: (sc[k + "_mean"], sc[k + "_scale"]) for k in ("lg", "ext", "gate")}
    n_lg, n_ext, n_gt = int(sc["lg_mean"].shape[0]), int(sc["ext_mean"].shape[0]), int(sc["gate_mean"].shape[0])
    models = {}
    for arm in ("LG", "Ed_fix4", "Ed_rand", "Ea"):
        p = m1_dir / f"{arm}.pt"
        assert d.sha(p) == meta[arm]["sha256"], f"M1 hash mismatch on {arm}"
        m = r2a1.CloudHead(n_lg, n_ext, n_gt).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        models[arm] = m
    return {"models": models, "meta": meta, "norm": norm}


def load_frozen_m2_bank(m2_dir: Path, device: torch.device) -> dict:
    meta = json.loads((m2_dir / "frozen_heads.json").read_text(encoding="utf-8"))
    sc = np.load(m2_dir / "glob_scaler.npz")
    g_norm = (sc["g_mean"], sc["g_scale"])
    models = {}
    for arm in ("LG", "Ed_fix4", "Ed_rand", "Ea"):
        p = m2_dir / f"{arm}.pt"
        assert d.sha(p) == meta[arm]["sha256"], f"M2 hash mismatch on {arm}"
        m = s2e.Cloud2D_v2(n_glob=22).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        models[arm] = m
    return {"models": models, "meta": meta, "g_norm": g_norm}


# =============================================================================
# STREAMED TARGET EVALUATION (LOW RAM, FULL 77,791 CHIPS!)
# =============================================================================
def compute_target_clouds_chunk(imgs_u8: np.ndarray, rsh: np.ndarray, m0_bank, m1_bank, m2_bank, device: torch.device):
    """Compute M0 shared p_tie + M1 & M2 (LG, Ed_rand, Ea, Ea_infer_disp) p_rev maps for a chunk of native chips."""
    N = len(imgs_u8)
    v_full = np.ones((128, 128), dtype=bool)
    lg_a = ea_a = ed4_a = edr_a = gt_a = None
    gv_a = np.empty((N, 22), dtype=np.float32)
    for i in range(N):
        lg, ea, ed4, edr, gt, gv = s2e.extract_obs_all_m1_m2(imgs_u8[i], v_full, int(rsh[i, 0]), int(rsh[i, 1]))
        if lg_a is None:
            lg_a = np.empty((N, *lg.shape), dtype=np.float32)
            ea_a = np.empty((N, *ea.shape), dtype=np.float32)
            ed4_a = np.empty((N, *ed4.shape), dtype=np.float32)
            edr_a = np.empty((N, *edr.shape), dtype=np.float32)
            gt_a = np.empty((N, *gt.shape), dtype=np.float32)
        gv_a[i] = gv
        lg_a[i], ea_a[i], ed4_a[i], edr_a[i], gt_a[i] = lg, ea, ed4, edr, gt

    xi, xs = s2e.build_m2_tensors(imgs_u8, np.ones((N, 128, 128), dtype=bool))
    p_m0 = s2e.infer_legacy_bank_full(m0_bank, lg_a, ea_a, ed4_a, edr_a, gt_a)
    p_m1 = s2e.infer_m1_all(m1_bank, lg_a, ea_a, ed4_a, edr_a, gt_a, device)
    p_m2 = s2e.infer_m2_all(m2_bank, xi, xs, gv_a, rsh, device)
    return {
        "shared_tie": p_m0["Ea"][:, :, 2].astype(np.float32),
        "M1": {k: p_m1[k][:, :, 1].astype(np.float32) for k in ("LG", "Ed_rand", "Ea", "Ea_infer_disp")},
        "M2": {k: p_m2[k][:, :, 1].astype(np.float32) for k in ("LG", "Ed_rand", "Ea", "Ea_infer_disp")},
        "M1_tie": p_m1["Ea"][:, :, 2].astype(np.float32),
        "M2_tie": p_m2["Ea"][:, :, 2].astype(np.float32),
    }


def make_stage2f_figure(report: dict, out_path: Path):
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
    fig.subplots_adjust(wspace=0.27, top=0.83, bottom=0.22, left=0.05, right=0.985)
    fig.suptitle(
        "Stage 2F: Pure-Source Universal β* Deployability & Frozen Real Target Re-Evaluation (77,791 Chips)",
        fontsize=11.8,
        fontweight="bold",
        y=0.95,
    )

    # Panel A: Pure-Source Universal beta* across Panel A / B / C for Primary S1 (M1 vs M2 vs Oracle)
    ax = axes[0]
    pnames = ["panel_a_std", "panel_b_hard_dir", "panel_c_unseen"]
    plbls = ["Panel A\n(Mild Std)", "Panel B\n(Hard Dir)", "Panel C\n(Unseen)"]
    x = np.arange(len(pnames))
    w = 0.25
    s1_src = report["phase1_source_universal_beta"]["test_results"]["S1_strong_sipc_ea"]
    m1_v = [s1_src[p]["M1_MLP_v2"]["Ea_minus_Flat"]["acc_diff"]["diff"] * 100 for p in pnames]
    m2_v = [s1_src[p]["M2_Cloud2D_v2"]["Ea_minus_Flat"]["acc_diff"]["diff"] * 100 for p in pnames]
    or_v = [s1_src[p]["Oracle_per_panel_ref"]["acc_diff"]["diff"] * 100 for p in pnames]
    ax.bar(x - w, m1_v, width=w, color="#1d3557", label=f"M1 Universal β*={report['phase1_source_universal_beta']['locked_universal_betas']['S1_strong_sipc_ea']['M1_MLP_v2']}")
    ax.bar(x, m2_v, width=w, color="#e76f51", label=f"M2 Universal β*={report['phase1_source_universal_beta']['locked_universal_betas']['S1_strong_sipc_ea']['M2_Cloud2D_v2']}")
    ax.bar(x + w, or_v, width=w, color="#2a9d8f", label="Oracle (Per-Panel Ref)")
    for xi in x:
        ax.text(xi - w, m1_v[xi] + 0.12, f"{m1_v[xi]:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi, m2_v[xi] + 0.12, f"{m2_v[xi]:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi + w, or_v[xi] + 0.12, f"{or_v[xi]:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls, fontsize=8.0)
    ax.set_ylabel("Paired ΔTop-1 vs Flat (pp, Pure Source)")
    ax.set_title("A. Pure Source: Single Universal β* Across A / B / C")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Full 77,791 Real Target Chips — S0 vs S1 (Flat, M1 LG/Ed/Ea, M2 LG/Ed/Ea)
    ax = axes[1]
    t77 = report["phase2_target_full_77791"]["arms"]
    keys_b = [
        ("S0_strong_gap", "S0\nGAP"),
        ("S1_Flat_rev", "S1\nFlat"),
        ("S1_M1_LG", "S1 M1\nLG"),
        ("S1_M1_Ed_rand", "S1 M1\nEd_rnd"),
        ("S1_M1_Ea", "S1 M1\nEa"),
        ("S1_M2_LG", "S1 M2\nLG"),
        ("S1_M2_Ed_rand", "S1 M2\nEd_rnd"),
        ("S1_M2_Ea", "S1 M2\nEa"),
    ]
    xb = np.arange(len(keys_b))
    wb = 0.22
    fv = [t77[k]["factory"]["top1"] * 100 for k, _ in keys_b]
    uv = [t77[k]["urban"]["top1"] * 100 for k, _ in keys_b]
    wv = [t77[k]["woodland"]["top1"] * 100 for k, _ in keys_b]
    mv = [t77[k]["mean_3scene_top1"] * 100 for k, _ in keys_b]
    ax.bar(xb - wb, fv, width=wb, color="#457b9d", label="Factory (31,843)")
    ax.bar(xb, uv, width=wb, color="#e76f51", label="Urban (41,901)")
    ax.bar(xb + wb, wv, width=wb, color="#2a9d8f", label="Woodland (4,047)")
    ax.plot(xb, mv, color="#111111", marker="D", markersize=4.8, linewidth=1.7, label="3-Scene Mean", zorder=5)
    for xi, m_val in enumerate(mv):
        ax.text(xi, max(fv[xi], uv[xi], wv[xi], m_val) + 0.6, f"{m_val:.2f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in keys_b], fontsize=7.0)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(fv), max(uv), max(wv)) * 1.18)
    ax.set_title("B. Full 77,791 Target Re-Eval (Primary S1 + S0)")
    ax.legend(loc="lower right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Paired Real-Target 3-Scene Contrasts (77,791 Chips, Acq-Grouped 95% CI)
    ax = axes[2]
    tc = report["phase2_target_full_77791"]["contrasts"]
    c_specs = [
        ("S1_M1_Ea_minus_Flat", "S1 M1: Ea − Flat"),
        ("S1_M1_Ea_minus_Ed_rand", "S1 M1: Ea − Ed_rand"),
        ("S1_M1_Ea_minus_S0", "S1 M1: Ea − S0 GAP"),
        ("S1_M2_Ea_minus_Flat", "S1 M2: Ea − Flat"),
        ("S1_M2_Ea_minus_Ed_rand", "S1 M2: Ea − Ed_rand"),
        ("S1_M2_Ea_minus_M1_Ea", "S1: M2_Ea − M1_Ea"),
        ("C3_M1_Ea_minus_Flat", "C3 M1: Ea − Flat"),
        ("C3_M1_Ea_minus_Ed_rand", "C3 M1: Ea − Ed_rand"),
        ("C3_M2_Ea_minus_Flat", "C3 M2: Ea − Flat"),
        ("C3_M2_Ea_minus_M1_Ea", "C3: M2_Ea − M1_Ea"),
    ]
    yc = np.arange(len(c_specs))
    diffs = [tc[k]["mean_3scene_diff"] * 100 for k, _ in c_specs]
    el = [(tc[k]["mean_3scene_diff"] - tc[k]["mean_3scene_ci95_lo"]) * 100 for k, _ in c_specs]
    eh = [(tc[k]["mean_3scene_ci95_hi"] - tc[k]["mean_3scene_diff"]) * 100 for k, _ in c_specs]
    cols = ["#2a9d8f" if tc[k]["mean_3scene_ci95_lo"] > 0 else ("#e63946" if tc[k]["mean_3scene_ci95_hi"] < 0 else "#457b9d") for k, _ in c_specs]
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    ax.errorbar(diffs, yc, xerr=[el, eh], fmt="o", color="#111111", ecolor="#444444", elinewidth=1.3, capsize=2.8, zorder=5)
    ax.scatter(diffs, yc, c=cols, s=36, zorder=6)
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in c_specs], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("Paired 3-Scene Mean ΔTop-1 (pp, Acq-Grouped 95% CI)")
    ax.set_title("C. Real Target Paired Contrasts (77,791 Chips)")
    ax.grid(axis="x", alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 2F figure -> {out_path}", flush=True)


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
    print("STAGE 2F: UNIVERSAL BETA LOCK (PURE SOURCE) + FROZEN TARGET RE-EVALUATION")
    print(f"Device: {torch.cuda.get_device_name(0)} | script_sha={script_sha[:16]}...")
    print("=" * 78, flush=True)

    # 1. Load frozen cloud banks & recognition backbones with SHA-256 verification
    m0_bank = s2a2.FrozenCloudBank(STAGE2C_DIR / "native_cloud_heads", device)
    m1_bank = load_frozen_m1_bank(STAGE2E_DIR / "M1_MLP_v2", device)
    m2_bank = load_frozen_m2_bank(STAGE2E_DIR / "M2_Cloud2D_v2", device)

    W_proj = s2a2.build_cell_to_token_projection()
    base_bb = s2a2.build_base_saratrx_hivit()
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)

    def load_s2c_model(name: str):
        p = STAGE2C_DIR / f"{name}.pt"
        ck = torch.load(p, map_location=device, weights_only=False)
        m = s2c.SIPCHiViT_v2C(base_bb, use_cloud=ck["use_cloud"], W_proj=W_proj).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m, (bp_mask_224 if ck["freq_prep"] else None), d.sha(p)

    m_s0, bp_s0, sha_s0 = load_s2c_model("S0_strong_gap")
    m_s1, bp_s1, sha_s1 = load_s2c_model("S1_strong_sipc_ea")
    m_c1, bp_c1, sha_c1 = load_s2c_model("C1_native_cohenc_gap")
    m_c3, bp_c3, sha_c3 = load_s2c_model("C3_native_sipc_ea")
    rec_pair = {"S1_strong_sipc_ea": (m_s1, bp_s1), "C3_native_sipc_ea": (m_c3, bp_c3)}

    # =========================================================================
    # PHASE 1: PURE-SOURCE UNIVERSAL BETA* LOCK & 3-PANEL RE-REPORT (target_reads == 0!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 1: Pure-Source Universal β* Selection (Equal-Weight A/B/C on master_val)")
    print("=" * 78, flush=True)
    ms = d.base.build_master_split(np.random.default_rng(SEED))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    tif_splits = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    panels_spec = [("panel_a_std", 91000, 92000), ("panel_b_hard_dir", 93000, 94000), ("panel_c_unseen", 105000, 106000)]
    panels = {}
    p_preds = {}
    for pname, sv, st in panels_spec:
        vp = s2e.build_eval_panel_full(tif_splits["val"], pname, sv)
        ep = s2e.build_eval_panel_full(tif_splits["test"], pname, st)
        panels[pname] = {"val": vp, "test": ep}
        p_preds[pname] = {}
        for sp, pk in (("val", vp), ("test", ep)):
            p_preds[pname][sp] = {
                "M0_2C": s2e.infer_legacy_bank_full(m0_bank, pk["lg"], pk["ea"], pk["ed4"], pk["edr"], pk["gate"]),
                "M1_MLP_v2": s2e.infer_m1_all(m1_bank, pk["lg"], pk["ea"], pk["ed4"], pk["edr"], pk["gate"], device),
                "M2_Cloud2D_v2": s2e.infer_m2_all(m2_bank, pk["x_int"], pk["x_strips"], pk["g_vecs"], pk["rand_shifts"], device),
            }
    assert d.base.AUDIT.target_reads == 0

    locked_univ_betas = {}
    val_univ_curves = {}
    src_test_univ = {}

    for bname, (m, bp) in rec_pair.items():
        locked_univ_betas[bname] = {}
        val_univ_curves[bname] = {}
        src_test_univ[bname] = {p: {} for p, _, _ in panels_spec}

        # Pre-extract val & test pre24 tokens for all 3 panels
        val_p24 = {p: s2d.extract_pre24_and_final_tokens(m, panels[p]["val"]["imgs"], device, bp)[0] for p, _, _ in panels_spec}
        tst_p24 = {p: s2d.extract_pre24_and_final_tokens(m, panels[p]["test"]["imgs"], device, bp)[0] for p, _, _ in panels_spec}

        # 1. Select universal beta* on master_val equal-weight (A+B+C)/3 for M1 & M2
        for fkey in ("M1_MLP_v2", "M2_Cloud2D_v2"):
            curve = []
            best = (-1.0, -1e9, 1.0)
            for b in BETA_UNIV_GRID:
                accs, mars, tvs = {}, {}, {}
                for p, _, _ in panels_spec:
                    stie = p_preds[p]["val"]["M0_2C"]["Ea"][:, :, 2]
                    lg_v, tv_v, _, _ = s2d.forward_from_pre24_attn_and_pool(m, val_p24[p], p_preds[p]["val"][fkey]["Ea"][:, :, 1], stie, b, True, device)
                    cv, mv = s2d.score_logits(lg_v, panels[p]["val"]["lbls"])
                    accs[p], mars[p], tvs[p] = float(cv.mean()), float(mv.mean()), tv_v
                mean_acc = float(np.mean(list(accs.values())))
                mean_mar = float(np.mean(list(mars.values())))
                curve.append(
                    {
                        "beta": b,
                        "mean3_val_top1": round(mean_acc, 6),
                        "mean3_val_margin": round(mean_mar, 6),
                        "by_panel_val_top1": {k: round(v, 6) for k, v in accs.items()},
                        "by_panel_val_tv": {k: round(v, 5) for k, v in tvs.items()},
                    }
                )
                if (mean_acc > best[0] + 1e-9) or (abs(mean_acc - best[0]) <= 1e-9 and mean_mar > best[1]):
                    best = (mean_acc, mean_mar, b)
            locked_univ_betas[bname][fkey] = float(best[2])
            val_univ_curves[bname][fkey] = curve
            print(
                f"  [LOCKED UNIVERSAL β*] {bname[:2]} + {fkey:13s}: β*={best[2]:4.2f} | "
                f"val Mean3={best[0]*100:5.2f}% (A={curve[[c['beta'] for c in curve].index(best[2])]['by_panel_val_top1']['panel_a_std']*100:.2f}%, "
                f"B={curve[[c['beta'] for c in curve].index(best[2])]['by_panel_val_top1']['panel_b_hard_dir']*100:.2f}%, "
                f"C={curve[[c['beta'] for c in curve].index(best[2])]['by_panel_val_top1']['panel_c_unseen']*100:.2f}%)",
                flush=True,
            )

        # 2. Re-report ALL 3 master_test panels using that SINGLE universal beta*!
        for p, _, _ in panels_spec:
            ep = panels[p]["test"]
            stie_t = p_preds[p]["test"]["M0_2C"]["Ea"][:, :, 2]
            z_t = np.zeros_like(ep["f_rev_oracle"])
            lg_flat, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_p24[p], z_t, stie_t, 0.0, True, device)
            # Per-panel oracle reference (val-locked)
            b_o_best = (-1.0, 1.0)
            for b in BETA_UNIV_GRID:
                lg_v, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m, val_p24[p], panels[p]["val"]["f_rev_oracle"], p_preds[p]["val"]["M0_2C"]["Ea"][:, :, 2], b, True, device)
                av = float(s2d.score_logits(lg_v, panels[p]["val"]["lbls"])[0].mean())
                if av > b_o_best[0]:
                    b_o_best = (av, b)
            lg_ora, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_p24[p], ep["f_rev_oracle"], stie_t, b_o_best[1], True, device)
            src_test_univ[bname][p]["Oracle_per_panel_ref"] = s2d.paired_contrast_full(lg_ora, lg_flat, ep["lbls"], ep["acqs"], SEED + 9)

            for fkey in ("M1_MLP_v2", "M2_Cloud2D_v2"):
                bu = locked_univ_betas[bname][fkey]
                prt = p_preds[p]["test"][fkey]
                lg_ea, tv_ea, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_p24[p], prt["Ea"][:, :, 1], stie_t, bu, True, device)
                lg_edr, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_p24[p], prt["Ed_rand"][:, :, 1], stie_t, bu, True, device)
                lg_lg, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_p24[p], prt["LG"][:, :, 1], stie_t, bu, True, device)
                lg_eid, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m, tst_p24[p], prt["Ea_infer_disp"][:, :, 1], stie_t, bu, True, device)
                c_ef = s2d.paired_contrast_full(lg_ea, lg_flat, ep["lbls"], ep["acqs"], SEED + 11)
                c_er = s2d.paired_contrast_full(lg_ea, lg_edr, ep["lbls"], ep["acqs"], SEED + 12)
                c_el = s2d.paired_contrast_full(lg_ea, lg_lg, ep["lbls"], ep["acqs"], SEED + 13)
                c_ei = s2d.paired_contrast_full(lg_ea, lg_eid, ep["lbls"], ep["acqs"], SEED + 14)
                src_test_univ[bname][p][fkey] = {
                    "beta_universal": bu,
                    "tv_ea": round(tv_ea, 5),
                    "top1_flat": c_ef["top1_b"],
                    "top1_ea": c_ef["top1_a"],
                    "Ea_minus_Flat": c_ef,
                    "Ea_minus_Ed_rand": c_er,
                    "Ea_minus_LG": c_el,
                    "Ea_minus_Ea_infer_disp": c_ei,
                }
                print(
                    f"    [SrcTest {bname[:2]} {p:16s} {fkey:13s} β*={bu:4.2f} TV={tv_ea:.3f}] "
                    f"Flat={c_ef['top1_b']*100:5.2f}% Ea={c_ef['top1_a']*100:5.2f}% | "
                    f"Ea−Flat={c_ef['acc_diff']['diff']*100:+5.2f}pp [{c_ef['acc_diff']['ci95_lo']*100:+5.2f},{c_ef['acc_diff']['ci95_hi']*100:+5.2f}] | "
                    f"Ea−Ed_rand={c_er['acc_diff']['diff']*100:+5.2f}pp [{c_er['acc_diff']['ci95_lo']*100:+5.2f},{c_er['acc_diff']['ci95_hi']*100:+5.2f}]",
                    flush=True,
                )
        del val_p24, tst_p24
        torch.cuda.empty_cache()

    # Freeze universal beta lock BEFORE touching a single target file!
    source_access_pre_target = d.base.AUDIT.summary()
    assert source_access_pre_target["total_target_reads"] == 0, "Target leak before Phase 2!"
    lock_payload = {
        "locked_universal_betas": locked_univ_betas,
        "source_access_pre_target": source_access_pre_target,
        "val_universal_curves": val_univ_curves,
    }
    lock_p = OUT_DIR / "universal_beta_lock.json"
    d.save_json(lock_p, lock_payload)
    lock_sha = d.sha(lock_p)
    print(f"\n  [FROZEN PRE-TARGET LOCK] {lock_p} (sha={lock_sha[:16]}..., target_reads=0)", flush=True)

    # Free source arrays before loading full 77,791 real target chips
    del tif_splits, panels, p_preds

    # =========================================================================
    # PHASE 2: FROZEN READ-ONLY REAL TARGET RE-EVALUATION (FULL 77,791 CHIPS!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PHASE 2: FROZEN RE-EVALUATION ON PREVIOUSLY EVALUATED EOC_scene (77,791 CHIPS)")
    print("  NOTE: Zero unseen target acquisitions remain in EOC_scene; zero training/tuning.")
    print("=" * 78, flush=True)

    full_scenes = {
        "factory": s2b.load_full_scene(EOC_ROOT / "test_factory", cls_to_idx, "factory"),
        "urban": s2b.load_full_scene(EOC_ROOT / "test_urban", cls_to_idx, "urban"),
        "woodland": s2b.load_full_scene(EOC_ROOT / "test_woodland", cls_to_idx, "woodland"),
    }

    # Exact Stage 2C 12,047-chip parity mask inside full_scenes (same seed=20261124 stratified selection!)
    subset_12k_idx = {}
    for sc, per_cls in [("factory", 100), ("urban", 100), ("woodland", 0)]:
        rng_l = np.random.default_rng(20261124)
        pths = full_scenes[sc]["paths"]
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

    arm_keys = [
        "S0_strong_gap",
        "C1_native_cohenc_gap",
        "S1_Pure_GAP",
        "S1_Flat_rev",
        "S1_M1_LG",
        "S1_M1_Ed_rand",
        "S1_M1_Ea",
        "S1_M1_Ea_infer_disp",
        "S1_M2_LG",
        "S1_M2_Ed_rand",
        "S1_M2_Ea",
        "S1_M2_Ea_infer_disp",
        "C3_Pure_GAP",
        "C3_Flat_rev",
        "C3_M1_LG",
        "C3_M1_Ed_rand",
        "C3_M1_Ea",
        "C3_M1_Ea_infer_disp",
        "C3_M2_LG",
        "C3_M2_Ed_rand",
        "C3_M2_Ea",
        "C3_M2_Ea_infer_disp",
    ]
    preds_full = {ak: {} for ak in arm_keys}
    tv_stats_target = {sc: {k: [] for k in ("S1_M1_Ea", "S1_M2_Ea", "C3_M1_Ea", "C3_M2_Ea")} for sc in ("factory", "urban", "woodland")}
    cloud_3region = {}

    CHUNK = 4096
    rng_sh = np.random.default_rng(SEED + 5555)
    for sc in ("factory", "urban", "woodland"):
        t_sc = time.time()
        pack = full_scenes[sc]
        N = len(pack["lbls"])
        for ak in arm_keys:
            preds_full[ak][sc] = np.empty(N, dtype=np.int64)
        rsh_sc = rng_sh.choice(RAND_SHIFTS, size=(N, 2))

        # 3-region physical cloud accumulators on real target chips (first 1,000 stratified or all Woodland)
        r3_acc = {mk: {"veh": [], "bc": [], "qb": [], "std": []} for mk in ("M1", "M2")}

        for s in range(0, N, CHUNK):
            e = min(N, s + CHUNK)
            imgs_c = pack["imgs"][s:e]
            lbls_c = pack["lbls"][s:e]
            rsh_c = rsh_sc[s:e]
            cl = compute_target_clouds_chunk(imgs_c, rsh_c, m0_bank, m1_bank, m2_bank, device)
            stie_c = cl["shared_tie"]
            z_c = np.zeros_like(stie_c)

            # Accumulate 3-region stats on sampled chips (every 10th chip for F/U, every chip for W)
            stride = 1 if sc == "woodland" else 10
            for i in range(0, e - s, stride):
                im = imgs_c[i]
                cell_m = im[16:112, 16:112].reshape(8, 12, 8, 12).transpose(0, 2, 1, 3).mean(axis=(2, 3))
                x1, y1, x2, y2 = pack["boxes"][s + i]
                mbox = np.zeros((8, 8), dtype=bool)
                for r in range(8):
                    for c in range(8):
                        if max(16 + c * 12, x1) < min(16 + (c + 1) * 12, x2) and max(16 + r * 12, y1) < min(16 + (r + 1) * 12, y2):
                            mbox[r, c] = True
                outm = ~mbox
                if mbox.any() and outm.sum() >= 8:
                    om = cell_m[outm]
                    mbc = outm & (cell_m >= np.percentile(om, 75))
                    mqb = outm & (cell_m <= np.percentile(om, 50))
                    for mk in ("M1", "M2"):
                        rv = cl[mk]["Ea"][i].reshape(8, 8)
                        r3_acc[mk]["veh"].append(float(rv[mbox].mean()))
                        r3_acc[mk]["bc"].append(float(rv[mbc].mean()))
                        r3_acc[mk]["qb"].append(float(rv[mqb].mean()))
                        r3_acc[mk]["std"].append(float(rv.std()))

            # Plain GAP baselines (S0 & C1)
            _, preds_full["S0_strong_gap"][sc][s:e] = s2c.eval_v2c(m_s0, imgs_c, lbls_c, None, device, bp_s0)
            _, preds_full["C1_native_cohenc_gap"][sc][s:e] = s2c.eval_v2c(m_c1, imgs_c, lbls_c, None, device, bp_c1)

            # S1 & C3 via pre24 token cache (fast exact Attn+Pool across all 10 cloud variants!)
            for bpre, bname, (bm, bbp) in [("S1", "S1_strong_sipc_ea", (m_s1, bp_s1)), ("C3", "C3_native_sipc_ea", (m_c3, bp_c3))]:
                p24, _ = s2d.extract_pre24_and_final_tokens(bm, imgs_c, device, bbp)
                lg_pg, _, _, _ = s2d.forward_from_pre24_attn_and_pool(bm, p24, z_c, stie_c, 0.0, False, device)
                lg_fl, _, _, _ = s2d.forward_from_pre24_attn_and_pool(bm, p24, z_c, stie_c, 0.0, True, device)
                preds_full[f"{bpre}_Pure_GAP"][sc][s:e] = lg_pg.argmax(axis=1)
                preds_full[f"{bpre}_Flat_rev"][sc][s:e] = lg_fl.argmax(axis=1)

                for mtag, fkey in [("M1", "M1_MLP_v2"), ("M2", "M2_Cloud2D_v2")]:
                    bu = locked_univ_betas[bname][fkey]
                    for vtag in ("LG", "Ed_rand", "Ea", "Ea_infer_disp"):
                        lg_v, tv_v, _, _ = s2d.forward_from_pre24_attn_and_pool(bm, p24, cl[mtag][vtag], stie_c, bu, True, device)
                        preds_full[f"{bpre}_{mtag}_{vtag}"][sc][s:e] = lg_v.argmax(axis=1)
                        if vtag == "Ea":
                            tv_stats_target[sc][f"{bpre}_{mtag}_Ea"].append((tv_v, e - s))
                del p24
            torch.cuda.empty_cache()

        cloud_3region[sc] = {
            mk: {
                "mean_p_rev_vehicle": round(float(np.mean(r3_acc[mk]["veh"])), 5),
                "mean_p_rev_bright_clutter": round(float(np.mean(r3_acc[mk]["bc"])), 5),
                "mean_p_rev_quiet_bg": round(float(np.mean(r3_acc[mk]["qb"])), 5),
                "within_chip_std_p_rev": round(float(np.mean(r3_acc[mk]["std"])), 5),
                "n_audited": int(len(r3_acc[mk]["veh"])),
            }
            for mk in ("M1", "M2")
        }
        print(
            f"  Evaluated FULL {sc:8s} ({N:5d} chips, {time.time()-t_sc:.1f}s) | "
            f"M1 p_rev Veh/BrCl/QBG={cloud_3region[sc]['M1']['mean_p_rev_vehicle']:.4f}/{cloud_3region[sc]['M1']['mean_p_rev_bright_clutter']:.4f}/{cloud_3region[sc]['M1']['mean_p_rev_quiet_bg']:.4f} (std={cloud_3region[sc]['M1']['within_chip_std_p_rev']:.4f}) | "
            f"M2={cloud_3region[sc]['M2']['mean_p_rev_vehicle']:.4f}/{cloud_3region[sc]['M2']['mean_p_rev_bright_clutter']:.4f}/{cloud_3region[sc]['M2']['mean_p_rev_quiet_bg']:.4f} (std={cloud_3region[sc]['M2']['within_chip_std_p_rev']:.4f})",
            flush=True,
        )

    # Score full 77,791 AND exact Stage 2C 12,047 subset
    def score_suite(scene_packs: dict, pred_dict: dict, label: str):
        print(f"\n--- {label} ---", flush=True)
        arms_sc = {}
        for ak in arm_keys:
            row = {}
            for sc in ("factory", "urban", "woodland"):
                row[sc] = s2b.score_predictions(pred_dict[ak][sc], scene_packs[sc])
            m3 = (row["factory"]["top1"] + row["urban"]["top1"] + row["woodland"]["top1"]) / 3.0
            mr = (row["factory"]["macro_recall"] + row["urban"]["macro_recall"] + row["woodland"]["macro_recall"]) / 3.0
            row["mean_3scene_top1"] = round(m3, 6)
            row["mean_3scene_macro_recall"] = round(mr, 6)
            arms_sc[ak] = row
            print(
                f"  {ak:22s} | F={row['factory']['top1']*100:5.2f}%  U={row['urban']['top1']*100:5.2f}%  "
                f"W={row['woodland']['top1']*100:5.2f}% | Mean3={m3*100:5.2f}%  MacroRec={mr*100:5.2f}%",
                flush=True,
            )

        contrast_pairs = [
            ("S1_M1_Ea_minus_Flat", "S1_M1_Ea", "S1_Flat_rev"),
            ("S1_M1_Ea_minus_Ed_rand", "S1_M1_Ea", "S1_M1_Ed_rand"),
            ("S1_M1_Ea_minus_LG", "S1_M1_Ea", "S1_M1_LG"),
            ("S1_M1_Ea_minus_InferDisp", "S1_M1_Ea", "S1_M1_Ea_infer_disp"),
            ("S1_M1_Ea_minus_S0", "S1_M1_Ea", "S0_strong_gap"),
            ("S1_M2_Ea_minus_Flat", "S1_M2_Ea", "S1_Flat_rev"),
            ("S1_M2_Ea_minus_Ed_rand", "S1_M2_Ea", "S1_M2_Ed_rand"),
            ("S1_M2_Ea_minus_LG", "S1_M2_Ea", "S1_M2_LG"),
            ("S1_M2_Ea_minus_InferDisp", "S1_M2_Ea", "S1_M2_Ea_infer_disp"),
            ("S1_M2_Ea_minus_S0", "S1_M2_Ea", "S0_strong_gap"),
            ("S1_M2_Ea_minus_M1_Ea", "S1_M2_Ea", "S1_M1_Ea"),
            ("C3_M1_Ea_minus_Flat", "C3_M1_Ea", "C3_Flat_rev"),
            ("C3_M1_Ea_minus_Ed_rand", "C3_M1_Ea", "C3_M1_Ed_rand"),
            ("C3_M1_Ea_minus_LG", "C3_M1_Ea", "C3_M1_LG"),
            ("C3_M1_Ea_minus_C1", "C3_M1_Ea", "C1_native_cohenc_gap"),
            ("C3_M2_Ea_minus_Flat", "C3_M2_Ea", "C3_Flat_rev"),
            ("C3_M2_Ea_minus_Ed_rand", "C3_M2_Ea", "C3_M2_Ed_rand"),
            ("C3_M2_Ea_minus_M1_Ea", "C3_M2_Ea", "C3_M1_Ea"),
        ]
        ctrs = {}
        print(f"\n  Paired Contrasts ({label}, Acq-Grouped 95% CI):", flush=True)
        for ci, (cname, ka, kb) in enumerate(contrast_pairs):
            cr = s2b.paired_scene_and_mean_contrast(pred_dict[ka], pred_dict[kb], scene_packs, SEED + 100 + ci)
            ctrs[cname] = cr
            print(
                f"    {cname:26s}: {cr['mean_3scene_diff']*100:+6.2f}pp [{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] | "
                f"F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
                flush=True,
            )
        return {"arms": arms_sc, "contrasts": ctrs}

    res_full_77k = score_suite(full_scenes, preds_full, "FULL 77,791 REAL TARGET CHIPS (Frozen Re-Eval)")

    # Build exact 12,047 view
    sub12_scenes = {
        sc: {k: full_scenes[sc][k][subset_12k_idx[sc]] for k in ("lbls", "acqs", "pols", "deps", "cnames")}
        for sc in ("factory", "urban", "woodland")
    }
    preds_12k = {ak: {sc: preds_full[ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in arm_keys}
    res_sub_12k = score_suite(sub12_scenes, preds_12k, "EXACT STAGE 2C 12,047-CHIP SUBSET (Frozen Re-Eval)")

    # Summarize weighted mean TV on real target chips
    tv_summary = {
        sc: {
            k: round(float(sum(v * n for v, n in lst) / max(sum(n for _, n in lst), 1)), 5)
            for k, lst in d_sc.items()
        }
        for sc, d_sc in tv_stats_target.items()
    }
    print("\n--- Real Target Mean Softmax Weight Displacement TV(w_Ea, Flat) at Locked Universal β* ---", flush=True)
    for sc, tvd in tv_summary.items():
        print(f"  {sc:8s}: {tvd}", flush=True)

    # Anti-Shortcut Background Graying on 1,200/scene = 3,600 chips for S0, S1_Flat, S1_M1_Ea, S1_M2_Ea
    print("\n--- Anti-Shortcut Background-Graying Audit (3,600 Chips: Full / Box-Only / Bg-Only) ---", flush=True)
    gray_res = {}
    sub36 = {sc: s2b.stratified_subset_indices(full_scenes[sc], 1200, SEED + 200 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}
    for ak in ("S0_strong_gap", "S1_Flat_rev", "S1_M1_Ea", "S1_M2_Ea"):
        gray_res[ak] = {"full": [], "box_only": [], "bg_only": []}
    for sc in ("factory", "urban", "woodland"):
        idx = sub36[sc]
        imgs_s = full_scenes[sc]["imgs"][idx]
        boxes_s = full_scenes[sc]["boxes"][idx]
        lbls_s = full_scenes[sc]["lbls"][idx]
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
        rsh_g = np.full((len(idx), 2), 4, dtype=np.int64)
        cl_bo = compute_target_clouds_chunk(bo, rsh_g, m0_bank, m1_bank, m2_bank, device)
        cl_bg = compute_target_clouds_chunk(bg, rsh_g, m0_bank, m1_bank, m2_bank, device)
        p24_bo, _ = s2d.extract_pre24_and_final_tokens(m_s1, bo, device, bp_s1)
        p24_bg, _ = s2d.extract_pre24_and_final_tokens(m_s1, bg, device, bp_s1)
        z_g = np.zeros_like(cl_bo["shared_tie"])

        # Full accuracies on exact 3,600 subset
        for ak in ("S0_strong_gap", "S1_Flat_rev", "S1_M1_Ea", "S1_M2_Ea"):
            gray_res[ak]["full"].append(float((preds_full[ak][sc][idx] == lbls_s).mean()))

        # S0
        bo_s0, _ = s2c.eval_v2c(m_s0, bo, lbls_s, None, device, bp_s0)
        bg_s0, _ = s2c.eval_v2c(m_s0, bg, lbls_s, None, device, bp_s0)
        gray_res["S0_strong_gap"]["box_only"].append(bo_s0)
        gray_res["S0_strong_gap"]["bg_only"].append(bg_s0)
        # S1 Flat, M1_Ea, M2_Ea
        for ak, rev_bo, rev_bg, bu in [
            ("S1_Flat_rev", z_g, z_g, 0.0),
            ("S1_M1_Ea", cl_bo["M1"]["Ea"], cl_bg["M1"]["Ea"], locked_univ_betas["S1_strong_sipc_ea"]["M1_MLP_v2"]),
            ("S1_M2_Ea", cl_bo["M2"]["Ea"], cl_bg["M2"]["Ea"], locked_univ_betas["S1_strong_sipc_ea"]["M2_Cloud2D_v2"]),
        ]:
            lbo, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m_s1, p24_bo, rev_bo, cl_bo["shared_tie"], bu, True, device)
            lbg, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m_s1, p24_bg, rev_bg, cl_bg["shared_tie"], bu, True, device)
            gray_res[ak]["box_only"].append(float((lbo.argmax(1) == lbls_s).mean()))
            gray_res[ak]["bg_only"].append(float((lbg.argmax(1) == lbls_s).mean()))

    gray_summary = {}
    for ak, d_g in gray_res.items():
        gray_summary[ak] = {
            "full_mean_3scene": round(float(np.mean(d_g["full"])), 6),
            "box_only_mean_3scene": round(float(np.mean(d_g["box_only"])), 6),
            "bg_only_mean_3scene": round(float(np.mean(d_g["bg_only"])), 6),
        }
        print(
            f"  [Bg-Gray] {ak:16s}: Full={gray_summary[ak]['full_mean_3scene']*100:5.2f}% | "
            f"Box-Only={gray_summary[ak]['box_only_mean_3scene']*100:5.2f}% | "
            f"Bg-Only={gray_summary[ak]['bg_only_mean_3scene']*100:4.2f}%",
            flush=True,
        )

    report = {
        "meta": {
            "stage": "Stage 2F — Universal Deployable β* Lock & Frozen Real Target Re-Evaluation",
            "evaluation_status_label": "Frozen Re-Evaluation on Previously Evaluated EOC_scene Target Benchmark (zero unseen target acquisitions remain; zero training or target β tuning)",
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "universal_beta_lock_sha256": lock_sha,
            "seed": SEED,
            "frozen_backbone_hashes": {"S0_strong_gap": sha_s0, "S1_strong_sipc_ea": sha_s1, "C1_native_cohenc_gap": sha_c1, "C3_native_sipc_ea": sha_c3},
            "source_access_pre_target": source_access_pre_target,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "phase1_source_universal_beta": {
            "locked_universal_betas": locked_univ_betas,
            "val_universal_curves": val_univ_curves,
            "test_results": src_test_univ,
        },
        "phase2_target_full_77791": res_full_77k,
        "phase2_target_subset_12047": res_sub_12k,
        "phase2_target_tv_summary": tv_summary,
        "phase2_target_cloud_3region_audit": cloud_3region,
        "phase2_anti_shortcut_bg_graying": gray_summary,
    }

    json_p = OUT_DIR / "stage2f_universal_beta_and_target_report.json"
    d.save_json(json_p, report)
    make_stage2f_figure(report, OUT_DIR / "fig_stage2f_universal_target.png")

    print("\n" + "=" * 78)
    print(f"STAGE 2F COMPLETE in {(time.time()-t0)/60:.1f} min! Report -> {json_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
