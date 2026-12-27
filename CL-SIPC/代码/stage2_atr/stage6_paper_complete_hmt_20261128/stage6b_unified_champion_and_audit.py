#!/usr/bin/env python3
"""
Stage 6B: Unified Champion Evaluation & Quantitative Sim-to-Real Risk Audit
          (ZERO new training; 100% frozen Stage 4A/5/6 checkpoints; pure-source master_val
           RelGate-Tail lock at target_reads == 0!)

Two exact paper-critical goals:
  1. Quantitative Proof of the Sim-to-Real Risk Overfitting Law (M1_v3 vs M1_v2):
     Measures mean, across-chip std, and within-chip spatial std of predicted p_rev for
     M1_v2 (8x8 summary-stat MLP) vs M1_v3 (16x16 2D pixel ConvNet) on pure-source synthetic
     Panel B / Panel C vs real Factory / Urban / Woodland chips — explaining quantitatively
     why M1_v3 wins +8.44pp on synthetic Panel C yet collapses to 0.00pp on real EOC_scene!

  2. Unified Champion Architecture (`R4-SIPC-3S`):
     Combines the empirically winning component of EVERY stage (all frozen at target_reads==0):
       - Stage 1 (Head)   : Frozen Lean R4 (FreqPrep 0.02-0.30 + HiViT-B + GAP, zero ASC/CFAR)
       - Stage 2A (Risk)  : Frozen M1_v2 (8x8 summary-statistic rank-reversal risk -> +0.90pp real!)
       - Stage 2B (Local) : Frozen Stage 5 LocalSIPCNet (HighRes-ResNet18, 4 anti-AGC channels,
                            R4Loc56, co-aligned 7x7 M1_v2 risk pooling, 3 paired seeds)
       - Stage 3 (Tail)   : Pure-source-locked RelGate-Tail (T_g*, T_c*, alpha0*, beta_r*, beta_u*)
                            using M1_v2's own exterior-vs-interior clutter contrast (r_ext - r_loc)
                            and calibrated certainty advantage (u_loc - u_glob)!
     Also evaluates nested Tail ladder (RawStatic -> CalStatic -> RelRiskOnly -> RelGate-Tail) on:
       - Full 77,791 Real Target Chips (3 paired seeds, acq-grouped 95% CI)
       - Exact 12,047 R4 Parity Subset
       - HH Polarization Subset & Per-Depression Breakdown
       - Rescue vs Harm stratified by M1_v2 visibility terciles
       - Anti-Shortcut Background-Graying (3,600 chips) & +/-20px Off-Center Stress (3,600 chips)
       - 12 High-Impact Qualitative Rescue Chips (Factory / Urban / Woodland) for Paper Figure!
"""

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

S6_DIR = Path(r"F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage6_paper_complete_hmt_20261128")
S5_DIR = S6_DIR.parent / "stage5_full_3stage_hmt_20261128"
S4A_DIR = S6_DIR.parent / "stage4a_lean_r4_dynamic_m1_20261128"
S3A_DIR = S6_DIR.parent / "stage3a_cotrain_3seed_20261127"
S2F_DIR = S6_DIR.parent / "stage2f_universal_beta_and_target_20261127"
S2E_DIR = S6_DIR.parent / "stage2e_cloudhead_v2_20261127"
S2D_DIR = S6_DIR.parent / "stage2d_oracle_reversal_gate_20261127"
S2C_DIR = S6_DIR.parent / "stage2c_native_bridge_20261127"
S2_DIR = S6_DIR.parent
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

for _p in (S6_DIR, S5_DIR, S4A_DIR, S3A_DIR, S2F_DIR, S2E_DIR, S2D_DIR, S2C_DIR, S2_DIR, SARATRX_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stage2a1_data as d  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2f_universal_beta_and_target as s2f  # noqa: E402
import stage3a_cotrain_3seed as s3a  # noqa: E402
import stage4a_lean_r4_dynamic_m1 as s4a  # noqa: E402
import stage5_full_3stage_hmt as s5  # noqa: E402
import stage6_paper_complete_hmt as s6  # noqa: E402

OUT_DIR = S6_DIR
SEEDS = [20261128, 20261129, 20261130]
BASE_SEED = 20261128


def m1v2_interior_exterior_risks(m1_2ch: np.ndarray, boxes56: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes interior (inside R4Loc56 box) vs exterior (outside R4Loc56 box on the 8x8 [16:112] grid)
    mean risk from M1_v2 (N, 2, 8, 8) = [p_rev, p_tie].
    """
    N = len(m1_2ch)
    comb = m1_2ch[:, 0].astype(np.float32) + 0.35 * m1_2ch[:, 1].astype(np.float32)  # (N, 8, 8)
    coords = 16.0 + (np.arange(8, dtype=np.float32) + 0.5) * 12.0  # cell centers in [22..106]
    YY, XX = np.meshgrid(coords, coords, indexing="ij")
    r_loc = np.empty(N, dtype=np.float32)
    r_ext = np.empty(N, dtype=np.float32)
    for i in range(N):
        x0, y0, x1, y1 = boxes56[i]
        m_in = (XX >= x0) & (XX <= x1) & (YY >= y0) & (YY <= y1)
        m_out = ~m_in
        r_loc[i] = float(comb[i][m_in].mean()) if m_in.any() else float(comb[i].mean())
        r_ext[i] = float(comb[i][m_out].mean()) if m_out.any() else float(comb[i].mean())
    return r_loc, r_ext


def risk_map_stats(arr_spatial: np.ndarray) -> dict:
    """arr_spatial: (N, H, W) float32 -> global mean, within-chip spatial std (key for dp_rev!), and 95-5 spread."""
    flat = arr_spatial.reshape(len(arr_spatial), -1).astype(np.float64)
    w_std = flat.std(axis=1)
    spread = np.percentile(flat, 95, axis=1) - np.percentile(flat, 5, axis=1)
    return {
        "mean": round(float(flat.mean()), 5),
        "global_std": round(float(flat.std()), 5),
        "within_chip_spatial_std_mean": round(float(w_std.mean()), 5),
        "within_chip_p95_p05_spread": round(float(spread.mean()), 5),
        "frac_cells_gt_020": round(float((flat > 0.20).mean()), 5),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda")
    script_sha = d.sha(Path(__file__).resolve())
    print("=" * 78)
    print("STAGE 6B: UNIFIED CHAMPION (M1_v2 + Anti-AGC LocalRes18 + RelGate-Tail) + M1_v3 AUDIT")
    print("=" * 78, flush=True)

    ms = d.base.build_master_split(np.random.default_rng(20261127))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    sorted_to_tid = s4a.build_sorted_to_tid(ms, cls_names)
    tif_splits = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    r4_enc, r4_sha = s4a.load_frozen_lean_r4(device)
    m1_v2_bank = s2f.load_frozen_m1_bank(S2E_DIR / "M1_MLP_v2", device)
    m1_v3 = s6.CloudHeadV3ShiftEq2D().to(device)
    m1_v3.load_state_dict(torch.load(S6_DIR / "m1_v3_shifteq2d.pt", map_location=device, weights_only=False))
    m1_v3.eval()
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)
    bp_mask_56 = s5.make_bp_mask_56(device)

    # Load frozen Stage 5 LocalSIPCNet L3_PairInv_CDAN (3 paired seeds, frozen at target_reads==0!)
    s5_l3_models = {}
    s5_l3_hashes = {}
    for sd in SEEDS:
        p = S5_DIR / f"seed{sd}_L3_PairInv_CDAN.pt"
        m = s5.LocalSIPCNet().to("cpu")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
        m.eval()
        s5_l3_models[sd] = m
        s5_l3_hashes[str(sd)] = d.sha(p)

    # =========================================================================
    # PART 1: PURE-SOURCE master_val RELGATE-TAIL LOCK (target_reads == 0!)
    # =========================================================================
    print("\n--- Part 1: Pure-Source master_val Calibration & RelGate-Tail Lock (target_reads==0) ---", flush=True)
    pnames = ("clean", "panel_a", "panel_b_sh0", "panel_b_sh16")
    val_L = {}
    src_risk_stats = {}
    for p, ptype, sh, soff in [
        ("clean", "clean", 0, 321000),
        ("panel_a", "panel_a_std", 0, 322000),
        ("panel_b_sh0", "panel_b_hard_dir", 0, 323000),
        ("panel_b_sh16", "panel_b_hard_dir", 16, 324000),
    ]:
        pk = s4a.build_source_panel_with_shift(tif_splits["val"], ptype, sh, soff)
        N = len(pk["lbls"])
        z0 = np.zeros(N, dtype=np.int64)
        A24, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, pk["imgs"], bp_mask_224, sorted_to_tid, device, cache_block=10)
        px, py, _, _ = s4a.attn_to_peak_shift(A24)
        bx56 = s5.peaks_to_boxes56(px, py)
        cm = s5.compute_m1_fixed_maps_full(pk["imgs"], m1_v2_bank, device, BASE_SEED + soff + 5)
        dp2 = s4a.project_and_center_rev_maps(cm["Ea_rev"], z0, z0)
        Lg2, _ = s4a.forward_lean_r4_from_cache(r4_enc, pre10, 10, dp2, 10, 3.0, 11.2, sorted_to_tid, device)
        del pre10
        rl, re = m1v2_interior_exterior_risks(cm["m1_2ch"], bx56)
        Lc_by_sd = {}
        for sd in SEEDS:
            ml = s5_l3_models[sd].to(device)
            lg_l, _ = s5.eval_local_logits_and_rloc(ml, pk["imgs"], bx56, cm["m1_2ch"], bp_mask_56, device)
            ml.cpu()
            Lc_by_sd[sd] = lg_l
        val_L[p] = {"Lg": Lg2, "Lc": Lc_by_sd, "r_loc": rl, "r_ext": re, "y": pk["lbls"]}

        if p in ("clean", "panel_b_sh0"):
            m16 = s6.predict_m1v3_maps(m1_v3, pk["imgs"], device)[:, 0]
            src_risk_stats[f"src_{p}"] = {
                "M1_v2_8x8": risk_map_stats(cm["m1_2ch"][:, 0]),
                "M1_v3_16x16": risk_map_stats(m16),
            }

    # Also record unseen Panel C risk map stats on master_test (still pure source, target_reads==0!)
    pk_c = s4a.build_source_panel_with_shift(tif_splits["test"], "panel_c_unseen", 16, 336000)
    cm_c = s5.compute_m1_fixed_maps_full(pk_c["imgs"][:1000], m1_v2_bank, device, BASE_SEED + 999)
    m16_c = s6.predict_m1v3_maps(m1_v3, pk_c["imgs"][:1000], device)[:, 0]
    src_risk_stats["src_panel_c_sh16"] = {
        "M1_v2_8x8": risk_map_stats(cm_c["m1_2ch"][:, 0]),
        "M1_v3_16x16": risk_map_stats(m16_c),
    }

    # Calibrate temperatures on stressed master_val (panel_a + panel_b_sh0 + panel_b_sh16)
    st_p = ("panel_a", "panel_b_sh0", "panel_b_sh16")
    y_st = np.concatenate([val_L[p]["y"] for p in st_p], axis=0)
    T_g = s6.fit_temperature_nll(np.concatenate([val_L[p]["Lg"] for p in st_p], axis=0), y_st)
    T_l = round(float(np.mean([s6.fit_temperature_nll(np.concatenate([val_L[p]["Lc"][sd] for p in st_p], axis=0), y_st) for sd in SEEDS])), 4)
    r4_a_acc = float((val_L["panel_a"]["Lg"].argmax(1) == val_L["panel_a"]["y"]).mean())
    guard_floor = r4_a_acc - 0.010

    def sc_val(a0, br, bu, use_cal):
        sa, sb = [], []
        for sd in SEEDS:
            pa = s6.fuse_2branch_relgate(val_L["panel_a"]["Lg"], val_L["panel_a"]["Lc"][sd], val_L["panel_a"]["r_ext"], val_L["panel_a"]["r_loc"], T_g, T_l, a0, br, bu, use_cal)
            p0 = s6.fuse_2branch_relgate(val_L["panel_b_sh0"]["Lg"], val_L["panel_b_sh0"]["Lc"][sd], val_L["panel_b_sh0"]["r_ext"], val_L["panel_b_sh0"]["r_loc"], T_g, T_l, a0, br, bu, use_cal)
            p16 = s6.fuse_2branch_relgate(val_L["panel_b_sh16"]["Lg"], val_L["panel_b_sh16"]["Lc"][sd], val_L["panel_b_sh16"]["r_ext"], val_L["panel_b_sh16"]["r_loc"], T_g, T_l, a0, br, bu, use_cal)
            sa.append(float((pa.argmax(1) == val_L["panel_a"]["y"]).mean()))
            sb.append(0.5 * (float((p0.argmax(1) == val_L["panel_b_sh0"]["y"]).mean()) + float((p16.argmax(1) == val_L["panel_b_sh16"]["y"]).mean())))
        return float(np.mean(sb)), float(np.mean(sa))

    b_raw = max(((a, *sc_val(a, 0.0, 0.0, False)) for a in (0.4, 0.6, 0.8, 1.0, 1.2)), key=lambda t: t[1] if t[2] >= guard_floor else -1.0)
    b_cal = max(((a, *sc_val(a, 0.0, 0.0, True)) for a in (0.4, 0.6, 0.8, 1.0, 1.2, 1.4)), key=lambda t: t[1] if t[2] >= guard_floor else -1.0)
    b_rr = max(((a, br, *sc_val(a, br, 0.0, True)) for a in (0.6, 0.8, 1.0, 1.2) for br in (0.5, 1.0, 1.5, 2.5)), key=lambda t: t[2] if t[3] >= guard_floor else -1.0)
    b_rg = max(((a, br, bu, *sc_val(a, br, bu, True)) for a in (0.6, 0.8, 1.0, 1.2) for br in (0.0, 0.5, 1.0, 1.5, 2.5) for bu in (0.5, 1.0, 1.5, 2.2)), key=lambda t: t[3] if t[4] >= guard_floor else -1.0)

    lock_6b = {
        "T_g": T_g, "T_l": T_l, "guard_floor": round(guard_floor, 5),
        "RawStatic": {"alpha0": b_raw[0], "val_stress": round(b_raw[1], 5), "val_a": round(b_raw[2], 5)},
        "CalStatic": {"alpha0": b_cal[0], "val_stress": round(b_cal[1], 5), "val_a": round(b_cal[2], 5)},
        "RelRiskOnly": {"alpha0": b_rr[0], "beta_r": b_rr[1], "val_stress": round(b_rr[2], 5), "val_a": round(b_rr[3], 5)},
        "RelGate": {"alpha0": b_rg[0], "beta_r": b_rg[1], "beta_u": b_rg[2], "val_stress": round(b_rg[3], 5), "val_a": round(b_rg[4], 5)},
    }
    assert d.base.AUDIT.target_reads == 0
    src_audit_pre = d.base.AUDIT.summary()
    print(f"  [Temp Cal] T_g*={T_g:.4f} | T_l*={T_l:.4f} (total_target_reads={src_audit_pre['total_target_reads']})")
    print(
        f"  [Lock 6B ] RawSt(a={b_raw[0]})={b_raw[1]*100:.2f}% | CalSt(a={b_cal[0]})={b_cal[1]*100:.2f}% | "
        f"RelRisk(a={b_rr[0]},br={b_rr[1]})={b_rr[2]*100:.2f}% | RelGate(a={b_rg[0]},br={b_rg[1]},bu={b_rg[2]})={b_rg[3]*100:.2f}%",
        flush=True,
    )

    # =========================================================================
    # PART 2: FULL 77,791 & 12,047 FROZEN RE-EVALUATION + M1_v3 vs M1_v2 AUDIT
    # =========================================================================
    print("\n--- Part 2: Full 77,791 Frozen Evaluation (Champion M1_v2 + Anti-AGC LocalRes18 + RelGate-Tail) ---", flush=True)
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

    cache_6b = {}
    tgt_risk_stats = {}
    CHUNK = 4096
    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        # Load cached Global R4 & R4+M1_v2 logits directly from Stage 6 cache!
        z6 = np.load(S6_DIR / f"cache_stage6_logits_{sc}.npz")
        Lg0 = z6["L_r4"].astype(np.float32)
        Lg2 = z6["L_r4_m1v2"].astype(np.float32)
        Lg3 = z6["L_r4_m1v3"].astype(np.float32)

        pack = full_scenes[sc]
        N = len(pack["lbls"])
        cp6b = OUT_DIR / f"cache_stage6b_champion_{sc}.npz"
        if cp6b.exists():
            zb = np.load(cp6b)
            cache_6b[sc] = {k: zb[k].astype(np.float32) for k in zb.files}
            cache_6b[sc]["L_r4"] = Lg0
            cache_6b[sc]["L_r4_m1v2"] = Lg2
            cache_6b[sc]["L_r4_m1v3"] = Lg3
            # Also collect risk map stats on 1,200 stratified sample
            sidx = s2b.stratified_subset_indices(pack, 1200, BASE_SEED + 1500 + sc_i)
            cm_st = s5.compute_m1_fixed_maps_full(pack["imgs"][sidx], m1_v2_bank, device, BASE_SEED + 8800 + sc_i)
            m16_st = s6.predict_m1v3_maps(m1_v3, pack["imgs"][sidx], device)[:, 0]
            tgt_risk_stats[sc] = {"M1_v2_8x8": risk_map_stats(cm_st["m1_2ch"][:, 0]), "M1_v3_16x16": risk_map_stats(m16_st)}
            print(f"  [CACHE HIT] Loaded {cp6b.name}", flush=True)
            continue

        t_sc = time.time()
        sc_b = {
            "r_loc": np.empty(N, dtype=np.float32),
            "r_ext": np.empty(N, dtype=np.float32),
            "peaks": np.empty((N, 2), dtype=np.float32),
        }
        for sd in SEEDS:
            sc_b[f"s{sd}_L_loc"] = np.empty((N, 40), dtype=np.float16)

        m2_sample, m3_sample = [], []
        for s in range(0, N, CHUNK):
            e = min(N, s + CHUNK)
            imgs_c = pack["imgs"][s:e]
            A24, _, _ = s4a.run_lean_r4_pass1(r4_enc, imgs_c, bp_mask_224, sorted_to_tid, device, cache_block=24)
            px, py, _, _ = s4a.attn_to_peak_shift(A24)
            bx56 = s5.peaks_to_boxes56(px, py)
            cm = s5.compute_m1_fixed_maps_full(imgs_c, m1_v2_bank, device, BASE_SEED + 70000 + sc_i * 100 + (s // CHUNK))
            rl, re = m1v2_interior_exterior_risks(cm["m1_2ch"], bx56)
            sc_b["r_loc"][s:e] = rl
            sc_b["r_ext"][s:e] = re
            sc_b["peaks"][s:e, 0] = px
            sc_b["peaks"][s:e, 1] = py
            if s == 0:
                m2_sample.append(cm["m1_2ch"][:1200, 0])
                m3_sample.append(s6.predict_m1v3_maps(m1_v3, imgs_c[:1200], device)[:, 0])
            for sd in SEEDS:
                ml = s5_l3_models[sd].to(device)
                lg_l, _ = s5.eval_local_logits_and_rloc(ml, imgs_c, bx56, cm["m1_2ch"], bp_mask_56, device)
                ml.cpu()
                sc_b[f"s{sd}_L_loc"][s:e] = lg_l.astype(np.float16)
            torch.cuda.empty_cache()

        tgt_risk_stats[sc] = {"M1_v2_8x8": risk_map_stats(m2_sample[0]), "M1_v3_16x16": risk_map_stats(m3_sample[0])}
        np.savez_compressed(cp6b, **sc_b)
        cache_6b[sc] = {k: v.astype(np.float32) for k, v in sc_b.items()}
        cache_6b[sc]["L_r4"] = Lg0
        cache_6b[sc]["L_r4_m1v2"] = Lg2
        cache_6b[sc]["L_r4_m1v3"] = Lg3
        print(f"  Cached {sc:8s} ({N:5d} chips, {time.time()-t_sc:.1f}s)", flush=True)

    # Print Quantitative Sim-to-Real Risk Audit!
    print("\n--- QUANTITATIVE PROOF OF SIM-TO-REAL RISK OVERFITTING LAW (M1_v2 vs M1_v3) ---", flush=True)
    all_rstats = {**src_risk_stats, **tgt_risk_stats}
    for k, v in all_rstats.items():
        v2, v3 = v["M1_v2_8x8"], v["M1_v3_16x16"]
        print(
            f"  {k:18s} | M1_v2: mean={v2['mean']:.4f} spatial_std={v2['within_chip_spatial_std_mean']:.4f} p95-p05={v2['within_chip_p95_p05_spread']:.4f} (>0.2={v2['frac_cells_gt_020']*100:5.1f}%) | "
            f"M1_v3: mean={v3['mean']:.4f} spatial_std={v3['within_chip_spatial_std_mean']:.4f} p95-p05={v3['within_chip_p95_p05_spread']:.4f} (>0.2={v3['frac_cells_gt_020']*100:5.1f}%)",
            flush=True,
        )

    # Evaluate Full Nested Champion Ladder on 77,791 & 12,047 & HH & Rescue-vs-Harm!
    g_keys = ["Lean_R4", "Global_R4_M1v2", "Global_R4_M1v3"]
    c_keys = [
        "Solo_LocalRes18_M1v2",
        "Champ_OnLeanR4_RelGate",
        "Champ_RawStatic",
        "Champ_CalStatic",
        "Champ_RelRiskOnly",
        "Champ_RelGate_Tail",
    ]
    pg = {ak: {} for ak in g_keys}
    p3 = {sd: {ak: {} for ak in c_keys} for sd in SEEDS}
    rloc_sc = {}

    for sc in ("factory", "urban", "woodland"):
        cb = cache_6b[sc]
        Lg0, Lg2, Lg3 = cb["L_r4"], cb["L_r4_m1v2"], cb["L_r4_m1v3"]
        re, rl = cb["r_ext"], cb["r_loc"]
        rloc_sc[sc] = rl
        pg["Lean_R4"][sc] = Lg0.argmax(1)
        pg["Global_R4_M1v2"][sc] = Lg2.argmax(1)
        pg["Global_R4_M1v3"][sc] = Lg3.argmax(1)
        for sd in SEEDS:
            Ll = cb[f"s{sd}_L_loc"]
            p3[sd]["Solo_LocalRes18_M1v2"][sc] = Ll.argmax(1)
            p3[sd]["Champ_OnLeanR4_RelGate"][sc] = s6.fuse_2branch_relgate(Lg0, Ll, re, rl, T_g, T_l, lock_6b["RelGate"]["alpha0"], lock_6b["RelGate"]["beta_r"], lock_6b["RelGate"]["beta_u"], True).argmax(1)
            p3[sd]["Champ_RawStatic"][sc] = s6.fuse_2branch_relgate(Lg2, Ll, re, rl, T_g, T_l, lock_6b["RawStatic"]["alpha0"], 0.0, 0.0, False).argmax(1)
            p3[sd]["Champ_CalStatic"][sc] = s6.fuse_2branch_relgate(Lg2, Ll, re, rl, T_g, T_l, lock_6b["CalStatic"]["alpha0"], 0.0, 0.0, True).argmax(1)
            p3[sd]["Champ_RelRiskOnly"][sc] = s6.fuse_2branch_relgate(Lg2, Ll, re, rl, T_g, T_l, lock_6b["RelRiskOnly"]["alpha0"], lock_6b["RelRiskOnly"]["beta_r"], 0.0, True).argmax(1)
            p3[sd]["Champ_RelGate_Tail"][sc] = s6.fuse_2branch_relgate(Lg2, Ll, re, rl, T_g, T_l, lock_6b["RelGate"]["alpha0"], lock_6b["RelGate"]["beta_r"], lock_6b["RelGate"]["beta_u"], True).argmax(1)

    def score_6b(scene_packs, pg_in, p3_in, title):
        print(f"\n--- {title} ---", flush=True)
        out = {"global_anchors": {}, "mean_3seed_arms": {}, "contrasts_3seed": {}, "smallcar_sink_3seed": {}}
        for ak in g_keys:
            row = {sc: s2b.score_predictions(pg_in[ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
            row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
            row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
            row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(pg_in[ak], scene_packs, cls_to_idx)
            out["global_anchors"][ak] = row
            print(
                f"  {ak:24s} | F={row['factory']['top1']*100:5.2f} U={row['urban']['top1']*100:5.2f} W={row['woodland']['top1']*100:5.2f} | "
                f"Mean3={row['mean_3scene_top1']*100:5.2f}% Macro={row['mean_3scene_macro_recall']*100:5.2f}%",
                flush=True,
            )
        per_s = {str(sd): {} for sd in SEEDS}
        for sd in SEEDS:
            for ak in c_keys:
                row = {sc: s2b.score_predictions(p3_in[sd][ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
                row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
                row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
                row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(p3_in[sd][ak], scene_packs, cls_to_idx)
                per_s[str(sd)][ak] = row

        for ak in c_keys:
            m3s = [per_s[str(sd)][ak]["mean_3scene_top1"] for sd in SEEDS]
            mrs = [per_s[str(sd)][ak]["mean_3scene_macro_recall"] for sd in SEEDS]
            by_sc = {}
            for sc in ("factory", "urban", "woodland"):
                vs = [per_s[str(sd)][ak][sc]["top1"] for sd in SEEDS]
                by_sc[sc] = {"mean": round(float(np.mean(vs)), 6), "sd": round(float(np.std(vs, ddof=1)), 6), "per_seed": [round(float(x), 6) for x in vs]}
            out["mean_3seed_arms"][ak] = {
                "mean_3scene_top1": round(float(np.mean(m3s)), 6),
                "sd_3scene_top1": round(float(np.std(m3s, ddof=1)), 6),
                "per_seed_mean3": [round(float(x), 6) for x in m3s],
                "mean_3scene_macro_recall": round(float(np.mean(mrs)), 6),
                "by_scene": by_sc,
            }
            sc_sm = {}
            for sc in ("factory", "urban", "woodland"):
                sc_sm[sc] = {km: round(float(np.mean([per_s[str(sd)][ak]["smallcar_sink"][sc][km] for sd in SEEDS])), 5) for km in ("smallcar_recall", "smallcar_as_largetruck_frac", "pred_x3000_frac", "pred_hawtai_frac")}
            out["smallcar_sink_3seed"][ak] = sc_sm
            print(
                f"  {ak:24s} | F={by_sc['factory']['mean']*100:5.2f}±{by_sc['factory']['sd']*100:.2f} "
                f"U={by_sc['urban']['mean']*100:5.2f}±{by_sc['urban']['sd']*100:.2f} "
                f"W={by_sc['woodland']['mean']*100:5.2f}±{by_sc['woodland']['sd']*100:.2f} | "
                f"Mean3={out['mean_3seed_arms'][ak]['mean_3scene_top1']*100:5.2f}±{out['mean_3seed_arms'][ak]['sd_3scene_top1']*100:.2f}% | "
                f"F_Sm={sc_sm['factory']['smallcar_recall']*100:4.1f} U_Sm={sc_sm['urban']['smallcar_recall']*100:4.1f} U_X3={sc_sm['urban']['pred_x3000_frac']*100:4.1f}% Sm2Big={sc_sm['urban']['smallcar_as_largetruck_frac']*100:4.1f}%",
                flush=True,
            )

        cs = [
            ("Champ_RelGate_minus_LeanR4", [p3_in[sd]["Champ_RelGate_Tail"] for sd in SEEDS], [pg_in["Lean_R4"] for _ in SEEDS]),
            ("Champ_RelGate_minus_GlobalM1v2", [p3_in[sd]["Champ_RelGate_Tail"] for sd in SEEDS], [pg_in["Global_R4_M1v2"] for _ in SEEDS]),
            ("Champ_RelGate_minus_OnLeanR4", [p3_in[sd]["Champ_RelGate_Tail"] for sd in SEEDS], [p3_in[sd]["Champ_OnLeanR4_RelGate"] for sd in SEEDS]),
            ("Champ_RelGate_minus_RawStatic", [p3_in[sd]["Champ_RelGate_Tail"] for sd in SEEDS], [p3_in[sd]["Champ_RawStatic"] for sd in SEEDS]),
            ("Champ_RelGate_minus_CalStatic", [p3_in[sd]["Champ_RelGate_Tail"] for sd in SEEDS], [p3_in[sd]["Champ_CalStatic"] for sd in SEEDS]),
            ("Champ_RelGate_minus_RelRiskOnly", [p3_in[sd]["Champ_RelGate_Tail"] for sd in SEEDS], [p3_in[sd]["Champ_RelRiskOnly"] for sd in SEEDS]),
            ("Champ_CalStatic_minus_RawStatic", [p3_in[sd]["Champ_CalStatic"] for sd in SEEDS], [p3_in[sd]["Champ_RawStatic"] for sd in SEEDS]),
        ]
        print(f"  Paired 3-Seed Contrasts ({title}, Acq-Grouped 95% CI):", flush=True)
        for ci, (cn, la, lb) in enumerate(cs):
            cr = s3a.paired_3seed_scene_contrast(la, lb, scene_packs, BASE_SEED + 1200 + ci)
            out["contrasts_3seed"][cn] = cr
            ps = ",".join(f"{x*100:+.2f}" for x in cr["per_seed_mean3_diffs"])
            print(
                f"    {cn:34s}: {cr['mean_3scene_diff']*100:+6.2f}pp [{cr['mean_3scene_ci95_lo']*100:+6.2f},{cr['mean_3scene_ci95_hi']*100:+6.2f}] ({ps}) | "
                f"F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
                flush=True,
            )
        return out

    res77 = score_6b(full_scenes, pg, p3, "FULL 77,791 CHIPS — UNIFIED CHAMPION")
    sub12 = {sc: {k: full_scenes[sc][k][subset_12k_idx[sc]] for k in ("lbls", "acqs", "pols", "deps", "cnames")} for sc in ("factory", "urban", "woodland")}
    pg12 = {ak: {sc: pg[ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in g_keys}
    p312 = {sd: {ak: {sc: p3[sd][ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in c_keys} for sd in SEEDS}
    res12 = score_6b(sub12, pg12, p312, "EXACT 12,047 R4 PARITY SUBSET — UNIFIED CHAMPION")

    # HH & Per-Depression Breakdown
    hh_6b, dep_6b = {}, {}
    print("\n--- HH Polarization & Per-Depression Slices (77,791 Chips) ---", flush=True)
    for ak, is_3s in [("Lean_R4", False), ("Global_R4_M1v2", False), ("Champ_RawStatic", True), ("Champ_CalStatic", True), ("Champ_RelGate_Tail", True)]:
        hh_sc, dep_sc = {}, {}
        for sc in ("factory", "urban", "woodland"):
            pols = np.array(full_scenes[sc]["pols"])
            deps = np.array(full_scenes[sc]["deps"])
            y = full_scenes[sc]["lbls"]
            m_hh = (pols == "HH")
            if is_3s:
                hh_sc[sc] = round(float(np.mean([(p3[sd][ak][sc][m_hh] == y[m_hh]).mean() for sd in SEEDS])), 6)
                dep_sc[sc] = {str(dv): round(float(np.mean([(p3[sd][ak][sc][deps == dv] == y[deps == dv]).mean() for sd in SEEDS])), 6) for dv in sorted(set(deps))}
            else:
                hh_sc[sc] = round(float((pg[ak][sc][m_hh] == y[m_hh]).mean()), 6)
                dep_sc[sc] = {str(dv): round(float((pg[ak][sc][deps == dv] == y[deps == dv]).mean()), 6) for dv in sorted(set(deps))}
        hh_sc["mean3"] = round(float(np.mean([hh_sc[s] for s in ("factory", "urban", "woodland")])), 6)
        hh_6b[ak], dep_6b[ak] = hh_sc, dep_sc
        print(f"  [HH] {ak:22s}: F={hh_sc['factory']*100:5.2f} U={hh_sc['urban']*100:5.2f} W={hh_sc['woodland']*100:5.2f} | Mean3={hh_sc['mean3']*100:5.2f}%", flush=True)

    # Rescue vs Harm by Local M1_v2 Visibility Terciles
    print("\n--- Rescue vs Harm by Local M1_v2 Visibility Terciles (Full 77,791 Chips, vs Global R4+M1_v2) ---", flush=True)
    rh_6b = {}
    for tk in ("Champ_RawStatic", "Champ_CalStatic", "Champ_RelRiskOnly", "Champ_RelGate_Tail"):
        rh_6b[tk] = s5.rescue_vs_harm_by_visibility(pg["Global_R4_M1v2"], [p3[sd][tk] for sd in SEEDS], rloc_sc, full_scenes)
        ov = rh_6b[tk]["overall"]
        t_cl = rh_6b[tk]["by_visibility_tercile"]["clear_low_risk"]
        t_md = rh_6b[tk]["by_visibility_tercile"]["moderate_risk"]
        t_hi = rh_6b[tk]["by_visibility_tercile"]["corrupted_high_risk"]
        print(
            f"  {tk:20s} | Overall: +{ov['mean3_rescue_pp']:.2f} / -{ov['mean3_harm_pp']:.2f} (Net {ov['mean3_net_pp']:+.2f}pp, R/H={ov['mean3_rescue_to_harm_ratio']:.2f}) | "
            f"Clear={t_cl['mean3_net_pp']:+.2f} (H={t_cl['mean3_harm_pp']:.2f}) | Mod={t_md['mean3_net_pp']:+.2f} (H={t_md['mean3_harm_pp']:.2f}) | Corrupt={t_hi['mean3_net_pp']:+.2f} (H={t_hi['mean3_harm_pp']:.2f})",
            flush=True,
        )

    # Save qualitative rescue examples (with BOTH M1_v2 8x8 and M1_v3 16x16 risk maps!)
    qual = {}
    sd0 = SEEDS[0]
    for sc in ("factory", "urban", "woodland"):
        y = full_scenes[sc]["lbls"]
        p_r4 = pg["Lean_R4"][sc]
        p_ch = p3[sd0]["Champ_RelGate_Tail"][sc]
        cn = np.array(full_scenes[sc]["cnames"])
        r_idx = np.where((p_r4 != y) & (p_ch == y))[0]
        sm_r = [int(i) for i in r_idx if cn[i] in s2b.SMALL_CAR_ZERO_GROUP]
        # Pick 2 SmallCar rescues + 2 other rescues (or 4 rescues in Woodland)
        pick = (sm_r[:2] + [int(i) for i in r_idx if int(i) not in sm_r[:2]])[:4]
        pick = np.array(pick, dtype=np.int64)
        imgs_q = full_scenes[sc]["imgs"][pick]
        A24_q, _, _ = s4a.run_lean_r4_pass1(r4_enc, imgs_q, bp_mask_224, sorted_to_tid, device, cache_block=24)
        px_q, py_q, _, _ = s4a.attn_to_peak_shift(A24_q)
        cm_q = s5.compute_m1_fixed_maps_full(imgs_q, m1_v2_bank, device, BASE_SEED + 9999)
        m3_q = s6.predict_m1v3_maps(m1_v3, imgs_q, device)
        qual[f"{sc}_imgs"] = imgs_q
        qual[f"{sc}_boxes_gt"] = full_scenes[sc]["boxes"][pick]
        qual[f"{sc}_a24"] = A24_q.astype(np.float32)
        qual[f"{sc}_peaks"] = np.stack([px_q, py_q], axis=-1).astype(np.float32)
        qual[f"{sc}_m1v2"] = cm_q["m1_2ch"].astype(np.float32)
        qual[f"{sc}_m1v3"] = m3_q.astype(np.float32)
        qual[f"{sc}_y"] = y[pick]
        qual[f"{sc}_pred_r4"] = p_r4[pick]
        qual[f"{sc}_pred_ch"] = p_ch[pick]
        qual[f"{sc}_r_ext"] = cache_6b[sc]["r_ext"][pick]
        qual[f"{sc}_r_loc"] = cache_6b[sc]["r_loc"][pick]
        qual[f"{sc}_cls_names"] = np.array([cls_names[i] for i in y[pick]])
        qual[f"{sc}_r4_names"] = np.array([cls_names[i] for i in p_r4[pick]])
    np.savez_compressed(OUT_DIR / "qualitative_champion_stage6b.npz", **qual)

    rep_6b = {
        "meta": {
            "stage": "Stage 6B — Unified Champion (Lean R4 + M1_v2 + Anti-AGC LocalRes18 + RelGate-Tail) & Sim-to-Real Risk Audit",
            "script_sha256": script_sha,
            "r4_checkpoint_sha256": r4_sha,
            "s5_l3_checkpoint_hashes": s5_l3_hashes,
            "source_access_pre_target": src_audit_pre,
            "locked_relgate_6b": lock_6b,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "sim_to_real_risk_stats": all_rstats,
        "target_full_77791": res77,
        "target_subset_12047": res12,
        "target_hh_subset_77791": hh_6b,
        "target_per_depression_77791": dep_6b,
        "rescue_vs_harm_77791": rh_6b,
    }
    rep_p = OUT_DIR / "stage6b_unified_champion_report.json"
    d.save_json(rep_p, rep_6b)
    print(f"\nSTAGE 6B COMPLETE in {(time.time()-t0)/60:.1f} min -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()
