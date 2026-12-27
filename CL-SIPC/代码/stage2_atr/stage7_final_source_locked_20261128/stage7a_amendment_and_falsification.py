#!/usr/bin/env python3
"""
Stage 7A-Amendment: Pre-Target Written Manifest Amendment & Pure-Source Falsification Suite
STRICTLY SOURCE-ONLY: `assert d.base.AUDIT.target_reads == 0` enforced throughout!
Preserves original `stage7_pre_target_freeze_manifest.json` (SHA: 9919d07a...acfde9b6) UNTOUCHED,
and writes cryptographically chained `stage7_pre_target_amendment_manifest.json`.

Settles ALL 5 pre-target audit & bold falsification items strictly on pure source:
  1. Locks exact fusion calibration (`T_g`, `T_l`, `T_l_ens`, `CalStatic`, `CertGate`, `Probe_Br1`)
     for `V1_Pass2_56` and `S5_L3_56` (both NoDebias & WithDebias), while preserving `V2_Pass2_Dual56_84`
     as the original `master_val` rule winner.
  2. Unconfounds `C1` Crop Control on pure-source `master_test`:
     Separates `Rot90Peak_CropOnly` (rotated-M1 peak + ORIGINAL ALIGNED local M1 pooling/gate risk!)
     from `Rot90_Both` (joint peak + pooling misalignment).
  3. Adds explicit `C3` `beta_r = 1.0` probe at FIXED `(a0*, bu*, T_g*, T_l*)` alongside `CertGate (br=0)`.
  4. Executes BOLD SOURCE-ONLY `C4` FALSIFICATION (`PairedRisk` vs `ConstSourceMeanRisk` vs `ShuffledRisk`)
     both on Global branch AND on unconfounded Same-Gate Fused (`S5_L3_56` Pass-2, fixed `T_g, T_l, gate`),
     evaluated both within individual panels AND across a realistic Mixed-Severity Pool (`Clean + Panel B + Panel C`)!
  5. Executes DIRECT CAUSAL TEST of `C5` Outer-Ring Wall Contamination (`84x84 \ 56x56` ring swap on
     Unseen `Panel C`: keeps perturbed inner `56x56` intact, swaps ONLY outer `14px` ring with matched clean chip)!
"""

import hashlib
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

OUT_DIR = Path(r"F:\sar_working\SIPC_Physics_Audit_20261126\stage2_atr\stage7_final_source_locked_20261128")
S2_DIR = OUT_DIR.parent
S6_DIR = S2_DIR / "stage6_paper_complete_hmt_20261128"
S5_DIR = S2_DIR / "stage5_full_3stage_hmt_20261128"
S4A_DIR = S2_DIR / "stage4a_lean_r4_dynamic_m1_20261128"
S3A_DIR = S2_DIR / "stage3a_cotrain_3seed_20261127"
S2F_DIR = S2_DIR / "stage2f_universal_beta_and_target_20261127"
S2E_DIR = S2_DIR / "stage2e_cloudhead_v2_20261127"
S2D_DIR = S2_DIR / "stage2d_oracle_reversal_gate_20261127"
S2C_DIR = S2_DIR / "stage2c_native_bridge_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")

for _p in (OUT_DIR, S6_DIR, S5_DIR, S4A_DIR, S3A_DIR, S2F_DIR, S2E_DIR, S2D_DIR, S2C_DIR, S2_DIR, SARATRX_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stage2a1_data as d  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2f_universal_beta_and_target as s2f  # noqa: E402
import stage4a_lean_r4_dynamic_m1 as s4a  # noqa: E402
import stage5_full_3stage_hmt as s5  # noqa: E402
import stage6_paper_complete_hmt as s6  # noqa: E402
import stage7a_source_attribution_and_freeze as s7a  # noqa: E402

SEEDS = [20261128, 20261129, 20261130]
BASE_SEED = 20261128
CROP56 = 56
CROP84 = 84


def build_matched_clean_shifted_imgs(pack: dict, gt_centers_pert: np.ndarray) -> np.ndarray:
    n_k = len(pack["keys"])
    N = n_k * 4
    out = np.empty((N, 128, 128), dtype=np.uint8)
    pos = 0
    for ki in range(n_k):
        x1, y1, x2, y2 = pack["boxes"][ki]
        cx0, cy0 = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        for pi in range(4):
            cx_s, cy_s = float(gt_centers_pert[pos, 0]), float(gt_centers_pert[pos, 1])
            dx = int(round((cx_s - cx0 + 64.0) % 128.0 - 64.0))
            dy = int(round((cy_s - cy0 + 64.0) % 128.0 - 64.0))
            img0 = pack["tifs"][ki, pi]
            if dx != 0 or dy != 0:
                img0 = np.roll(np.roll(img0, dy, axis=0), dx, axis=1)
            out[pos] = img0
            pos += 1
    return out


@torch.no_grad()
def eval_v2_outer_ring_swapped(
    model: torch.nn.Module,
    imgs_pert: np.ndarray,
    imgs_clean_matched: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    m1_2ch: np.ndarray,
    bp56: torch.Tensor,
    bp84: torch.Tensor,
    device: torch.device,
    bs: int = 256,
) -> np.ndarray:
    """
    Direct causal test of outer-ring clutter contamination in `V2_Pass2_Dual56_84`:
      - Inner `56x56` channels (ch 0..3): 100% PERTURBED Panel C image (untouched!).
      - Outer `84x84` crop (ch 4..7): keeps the central `[14:70, 14:70]` (`56x56`) 100% PERTURBED,
        and replaces ONLY the outer `14px` annulus (`84x84 \ 56x56`) with the matched CLEAN image!
    """
    model.eval()
    N = len(imgs_pert)
    bx56 = s7a.peaks_to_boxes_sz(px, py, CROP56)
    bx84 = s7a.peaks_to_boxes_sz(px, py, CROP84)
    c56_p = s7a.extract_crops_sz_u8(imgs_pert, bx56, CROP56)
    c84_p = s7a.extract_crops_sz_u8(imgs_pert, bx84, CROP84)
    c84_c = s7a.extract_crops_sz_u8(imgs_clean_matched, bx84, CROP84)

    # Construct hybrid 84x84: outer 14px annulus from clean, inner [x0_56..x1_56] 100% from perturbed!
    c84_hyb = c84_c.copy()
    for i in range(N):
        ox0 = int(bx56[i, 0] - bx84[i, 0])
        oy0 = int(bx56[i, 1] - bx84[i, 1])
        c84_hyb[i, oy0 : oy0 + CROP56, ox0 : ox0 + CROP56] = c56_p[i]

    out = np.empty((N, 40), dtype=np.float32)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        x4_56 = s7a.build_anti_agc_4ch_sz(torch.from_numpy(c56_p[s:e]).to(device, non_blocking=True), bp56)
        x4_84 = s7a.build_anti_agc_4ch_sz(torch.from_numpy(c84_hyb[s:e]).to(device, non_blocking=True), bp84)
        x_in = torch.cat([x4_56, x4_84], dim=1)
        r7 = s5.sample_m1_to_crop_7x7(
            torch.from_numpy(m1_2ch[s:e]).to(device, non_blocking=True),
            torch.from_numpy(bx56[s:e]).to(device, non_blocking=True),
        )
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg, _, _, _ = model(x_in, r7, grl_lambda=0.0)
        out[s:e] = lg.float().cpu().numpy()
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda")
    script_sha = d.sha(Path(__file__).resolve())

    orig_man_p = OUT_DIR / "stage7_pre_target_freeze_manifest.json"
    orig_man_sha = d.sha(orig_man_p)
    assert orig_man_sha.startswith("9919d07a74c88964") and orig_man_sha.endswith("acfde9b6"), f"Unexpected manifest SHA: {orig_man_sha}"
    orig_man = json.loads(orig_man_p.read_text(encoding="utf-8"))

    print("=" * 84)
    print("STAGE 7A-AMENDMENT: WRITTEN PRE-TARGET AMENDMENT & C4/C5 PURE-SOURCE FALSIFICATIONS")
    print(f"Parent Manifest SHA Verified: {orig_man_sha}")
    print("=" * 84, flush=True)

    ms = d.base.build_master_split(np.random.default_rng(20261127))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    sorted_to_tid = s4a.build_sorted_to_tid(ms, cls_names)
    tif = s2c.preload_native_source_tifs(ms, cls_to_idx)
    assert d.base.AUDIT.target_reads == 0

    r4_enc, r4_sha = s4a.load_frozen_lean_r4(device)
    m1_bank = s2f.load_frozen_m1_bank(S2E_DIR / "M1_MLP_v2", device)
    bp224 = s2c.make_bp_mask_224(device, 0.02, 0.30)
    bp56 = s5.make_bp_mask_56(device)
    bp84 = s7a.make_bp_mask_sz(CROP84, device)
    b_clut = np.load(OUT_DIR / "b_clut_pure_source_40d.npy").astype(np.float32)
    lam_star = float(orig_man["locked_choices"]["lambda_sink_debias"])  # 0.5

    # Load frozen S5_L3_56, V1_Pass2_56, V2_Pass2_Dual56_84 (verifying hashes against parent manifest!)
    s5_l3, v1_m, v2_m = {}, {}, {}
    for sd in SEEDS:
        p_s5 = S5_DIR / f"seed{sd}_L3_PairInv_CDAN.pt"
        assert d.sha(p_s5) == orig_man["checkpoint_hashes"]["S5_L3_56"][str(sd)]
        m0 = s5.LocalSIPCNet(num_classes=40, n_domains=5)
        m0.load_state_dict(torch.load(p_s5, map_location="cpu", weights_only=False)["state_dict"])
        s5_l3[sd] = m0.eval()

        p_v1 = OUT_DIR / f"seed{sd}_V1_Pass2Crop_56.pt"
        assert d.sha(p_v1) == orig_man["checkpoint_hashes"]["V1_Pass2Crop_56"][str(sd)]
        m1 = s5.LocalSIPCNet(num_classes=40, n_domains=5)
        m1.load_state_dict(torch.load(p_v1, map_location="cpu", weights_only=False)["state_dict"])
        v1_m[sd] = m1.eval()

        p_v2 = OUT_DIR / f"seed{sd}_V2_Pass2Crop_Dual56_84.pt"
        assert d.sha(p_v2) == orig_man["checkpoint_hashes"]["V2_Pass2Crop_Dual56_84"][str(sd)]
        m2 = s7a.DualScaleLocalSIPCNet(in_ch=8)
        m2.load_state_dict(torch.load(p_v2, map_location="cpu", weights_only=False)["state_dict"])
        v2_m[sd] = m2.eval()

    def build_panel(split: str, ptype: str, sh: int, soff: int) -> dict:
        pk = s4a.build_source_panel_with_shift(tif[split], ptype, sh, soff)
        imgs, y, acqs, gt_c = pk["imgs"], pk["lbls"], pk["acqs"], pk["gt_centers"]
        N = len(y)
        z0 = np.zeros(N, np.int64)
        A24_p1, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, imgs, bp224, sorted_to_tid, device, cache_block=10)
        px_p1, py_p1, _, _ = s4a.attn_to_peak_shift(A24_p1)
        cm = s5.compute_m1_fixed_maps_full(imgs, m1_bank, device, BASE_SEED + soff + 5)
        m1_rot2ch, rev_rot_flat = s7a.rotate_m1_2ch_consistent(cm["m1_2ch"], BASE_SEED + soff + 77)
        dp_ea = s4a.project_and_center_rev_maps(cm["Ea_rev"], z0, z0)
        dp_rot = s4a.project_and_center_rev_maps(rev_rot_flat, z0, z0)
        Lg_m1, A24_p2 = s7a.forward_lean_r4_pass2_with_a24(r4_enc, pre10, dp_ea, 3.0, 11.2, sorted_to_tid, device)
        _, A24_rot = s7a.forward_lean_r4_pass2_with_a24(r4_enc, pre10, dp_rot, 3.0, 11.2, sorted_to_tid, device)
        del pre10
        px_p2, py_p2, _, _ = s4a.attn_to_peak_shift(A24_p2)
        px_rt, py_rt, _, _ = s4a.attn_to_peak_shift(A24_rot)
        r_chip = (cm["m1_2ch"][:, 0].astype(np.float32) + 0.35 * cm["m1_2ch"][:, 1].astype(np.float32)).mean(axis=(1, 2))
        return {
            "imgs": imgs, "lbls": y, "acqs": acqs, "gt_centers": gt_c,
            "L_r4": L_r4, "Lg_m1": Lg_m1,
            "m1_2ch": cm["m1_2ch"], "m1_rot2ch": m1_rot2ch, "r_chip": r_chip,
            "px_p1": px_p1, "py_p1": py_p1,
            "px_p2": px_p2, "py_p2": py_p2,
            "px_rt": px_rt, "py_rt": py_rt,
        }

    print("\n--- Step 1: Recording Exact Pure-Source Fusion Calibrations for S5_L3, V1_56 & V2_Dual ---", flush=True)
    val_panels = {
        "panel_a": build_panel("val", "panel_a_std", 0, 322000),
        "panel_b_sh0": build_panel("val", "panel_b_hard_dir", 0, 323000),
        "panel_b_sh16": build_panel("val", "panel_b_hard_dir", 16, 324000),
    }
    st_names = ("panel_a", "panel_b_sh0", "panel_b_sh16")
    y_st = np.concatenate([val_panels[k]["lbls"] for k in st_names])
    guard_floor = float((val_panels["panel_a"]["Lg_m1"].argmax(1) == val_panels["panel_a"]["lbls"]).mean()) - 0.010
    val_r_p2 = {k: s7a.rloc_rext_half_open(val_panels[k]["m1_2ch"], s7a.peaks_to_boxes_sz(val_panels[k]["px_p2"], val_panels[k]["py_p2"], CROP56)) for k in st_names}
    # Pure-source reference mean chip risk across stressed validation (zero target statistics!)
    source_val_mean_r_chip = round(float(np.mean([val_panels[k]["r_chip"].mean() for k in st_names])), 5)

    val_loc = {cname: {k: {} for k in st_names} for cname in ("S5_L3_56", "V1_Pass2_56", "V2_Pass2_Dual56_84")}
    for cname, mdict, is_dual in [("S5_L3_56", s5_l3, False), ("V1_Pass2_56", v1_m, False), ("V2_Pass2_Dual56_84", v2_m, True)]:
        for sd in SEEDS:
            ml = mdict[sd].to(device)
            for k in st_names:
                vp = val_panels[k]
                val_loc[cname][k][sd] = s7a.eval_local_any(ml, vp["imgs"], vp["px_p2"], vp["py_p2"], vp["m1_2ch"], bp56, bp84, device, is_dual, False)
            ml.cpu()

    def lock_complete_cal(loc_key: str, use_debias: bool) -> dict:
        Lg_d = {k: val_panels[k]["Lg_m1"] - (lam_star if use_debias else 0.0) * val_panels[k]["r_chip"][:, None] * b_clut[None, :] for k in st_names}
        T_g = s6.fit_temperature_nll(np.concatenate([Lg_d[k] for k in st_names]), y_st)
        T_l = round(float(np.mean([s6.fit_temperature_nll(np.concatenate([val_loc[loc_key][k][sd] for k in st_names]), y_st) for sd in SEEDS])), 4)
        Lens_cat = np.concatenate([np.mean([val_loc[loc_key][k][sd] for sd in SEEDS], axis=0) for k in st_names])
        T_l_ens = s6.fit_temperature_nll(Lens_cat, y_st)

        def _sc(a0, br, bu, uc):
            sa, sb = [], []
            for sd in SEEDS:
                for k in st_names:
                    rl, re = val_r_p2[k]
                    lg_f = s6.fuse_2branch_relgate(Lg_d[k], val_loc[loc_key][k][sd], re, rl, T_g, T_l, a0, br, bu, uc)
                    ak = float((lg_f.argmax(1) == val_panels[k]["lbls"]).mean())
                    (sa if k == "panel_a" else sb).append(ak)
            return float(np.mean(sb)), float(np.mean(sa))

        A_GRID = (0.4, 0.6, 0.8, 1.0, 1.2)
        valid_cal = [(a, *_sc(a, 0.0, 0.0, True)) for a in A_GRID]
        valid_cal = [c for c in valid_cal if c[2] >= guard_floor] or [(0.8, *_sc(0.8, 0.0, 0.0, True))]
        b_cal = max(valid_cal, key=lambda c: c[1])

        valid_jnt = [(a, br, bu, *_sc(a, br, bu, True)) for a in A_GRID for br in (0.0, 0.5, 1.0, 1.5, 2.5) for bu in (0.0, 0.5, 1.0, 1.5, 2.2)]
        valid_jnt = [c for c in valid_jnt if c[4] >= guard_floor] or [(b_cal[0], 0.0, 0.0, b_cal[1], b_cal[2])]
        b_jnt = max(valid_jnt, key=lambda c: c[3])
        a_s, br_s, bu_s = b_jnt[0], b_jnt[1], b_jnt[2]
        probe_br1 = _sc(a_s, 1.0, bu_s, True)
        same_a_cal = _sc(a_s, 0.0, 0.0, True)
        return {
            "T_g": T_g, "T_l": T_l, "T_l_ens_meanlogits": T_l_ens,
            "CalStatic_BestA": {"a0": b_cal[0], "val_b": round(b_cal[1], 5)},
            "Locked_Gate": {"a0": a_s, "br": br_s, "bu": bu_s, "val_b": round(b_jnt[3], 5), "val_a": round(b_jnt[4], 5)},
            "CalStatic_SameA": {"a0": a_s, "br": 0.0, "bu": 0.0, "val_b": round(same_a_cal[0], 5)},
            "Explicit_Probe_Br1_SameABu": {"a0": a_s, "br": 1.0, "bu": bu_s, "val_b": round(probe_br1[0], 5), "val_a": round(probe_br1[1], 5)},
        }

    cal_table = {
        "S5_L3_56_NoDebias": lock_complete_cal("S5_L3_56", False),
        "S5_L3_56_WithDebias": lock_complete_cal("S5_L3_56", True),
        "V1_Pass2_56_NoDebias": lock_complete_cal("V1_Pass2_56", False),
        "V1_Pass2_56_WithDebias": lock_complete_cal("V1_Pass2_56", True),
        "V2_Dual56_84_NoDebias": lock_complete_cal("V2_Pass2_Dual56_84", False),
        "V2_Dual56_84_WithDebias": lock_complete_cal("V2_Pass2_Dual56_84", True),
    }
    for k, v in cal_table.items():
        print(f"  [{k:24s}] T_g={v['T_g']:.4f} T_l={v['T_l']:.4f} | Gate={v['Locked_Gate']} | ProbeBr1_valB={v['Explicit_Probe_Br1_SameABu']['val_b']*100:.2f}%", flush=True)
    del val_panels, val_loc

    # =========================================================================
    # STEP 2: HELD-OUT PURE-SOURCE `master_test` — C1 CROP-ONLY, C4 FALSIFICATION, C5 RING SWAP!
    # =========================================================================
    print("\n--- Step 2: Pure-Source Falsification Tests on Held-Out `master_test` (target_reads == 0) ---", flush=True)
    test_specs = [
        ("clean", "clean", 0, 331000),
        ("panel_a_sh0", "panel_a_std", 0, 332000),
        ("panel_b_sh0", "panel_b_hard_dir", 0, 333000),
        ("panel_b_sh16", "panel_b_hard_dir", 16, 334000),
        ("panel_c_sh0", "panel_c_unseen", 0, 335000),
        ("panel_c_sh16", "panel_c_unseen", 16, 336000),
    ]

    c1_crop_only_report = {}
    c4_falsification_by_panel = {}
    c5_ring_swap_report = {}
    mixed_pool = {k: [] for k in ("acqs", "g_off", "g_pair", "g_const_src", "g_shuf_mix", "f_off", "f_pair", "f_const_src", "f_shuf_mix", "r_chip", "Lg_m1", "y", "Lp2_seeds", "re_p2", "rl_p2")}

    cal_s5 = cal_table["S5_L3_56_NoDebias"]
    Tg0, Tl0 = cal_s5["T_g"], cal_s5["T_l"]
    g0 = cal_s5["Locked_Gate"]  # (1.0, 0.0, 1.0)

    for pname, ptype, sh, soff in test_specs:
        P = build_panel("test", ptype, sh, soff)
        y, acqs = P["lbls"], P["acqs"]
        rl_p1, re_p1 = s7a.rloc_rext_half_open(P["m1_2ch"], s7a.peaks_to_boxes_sz(P["px_p1"], P["py_p1"], CROP56))
        rl_p2, re_p2 = s7a.rloc_rext_half_open(P["m1_2ch"], s7a.peaks_to_boxes_sz(P["px_p2"], P["py_p2"], CROP56))
        # C1 CROP-ONLY CONTROL: uses rotated-M1 peak (px_rt, py_rt), BUT ORIGINAL ALIGNED `P["m1_2ch"]` for pooling & gate!
        rl_rt_aligned, re_rt_aligned = s7a.rloc_rext_half_open(P["m1_2ch"], s7a.peaks_to_boxes_sz(P["px_rt"], P["py_rt"], CROP56))
        rl_rt_both, re_rt_both = s7a.rloc_rext_half_open(P["m1_rot2ch"], s7a.peaks_to_boxes_sz(P["px_rt"], P["py_rt"], CROP56))

        s_p1, s_p2, s_rt_crop, s_rt_both = [], [], [], []
        f_p1, f_p2, f_rt_crop, f_rt_both = [], [], [], []
        Lp2_seeds = []
        for sd in SEEDS:
            ml = s5_l3[sd].to(device)
            lp1 = s7a.eval_local_any(ml, P["imgs"], P["px_p1"], P["py_p1"], P["m1_2ch"], bp56, bp84, device, False, False)
            lp2 = s7a.eval_local_any(ml, P["imgs"], P["px_p2"], P["py_p2"], P["m1_2ch"], bp56, bp84, device, False, False)
            lrt_crop = s7a.eval_local_any(ml, P["imgs"], P["px_rt"], P["py_rt"], P["m1_2ch"], bp56, bp84, device, False, False)
            lrt_both = s7a.eval_local_any(ml, P["imgs"], P["px_rt"], P["py_rt"], P["m1_rot2ch"], bp56, bp84, device, False, False)
            ml.cpu()
            Lp2_seeds.append(lp2)
            s_p1.append((lp1.argmax(1) == y).astype(np.float64))
            s_p2.append((lp2.argmax(1) == y).astype(np.float64))
            s_rt_crop.append((lrt_crop.argmax(1) == y).astype(np.float64))
            s_rt_both.append((lrt_both.argmax(1) == y).astype(np.float64))
            f_p1.append((s6.fuse_2branch_relgate(P["Lg_m1"], lp1, re_p1, rl_p1, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1) == y).astype(np.float64))
            f_p2.append((s6.fuse_2branch_relgate(P["Lg_m1"], lp2, re_p2, rl_p2, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1) == y).astype(np.float64))
            f_rt_crop.append((s6.fuse_2branch_relgate(P["Lg_m1"], lrt_crop, re_rt_aligned, rl_rt_aligned, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1) == y).astype(np.float64))
            f_rt_both.append((s6.fuse_2branch_relgate(P["Lg_m1"], lrt_both, re_rt_both, rl_rt_both, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1) == y).astype(np.float64))

        s_p1, s_p2, s_rt_crop, s_rt_both = map(lambda x: np.mean(x, 0), (s_p1, s_p2, s_rt_crop, s_rt_both))
        f_p1, f_p2, f_rt_crop, f_rt_both = map(lambda x: np.mean(x, 0), (f_p1, f_p2, f_rt_crop, f_rt_both))

        c1_crop_only_report[pname] = {
            "solo_pct": {"Pass1": round(float(s_p1.mean() * 100), 2), "Pass2": round(float(s_p2.mean() * 100), 2), "Rot90_CropOnly": round(float(s_rt_crop.mean() * 100), 2), "Rot90_Both": round(float(s_rt_both.mean() * 100), 2)},
            "fused_pct": {"Pass1": round(float(f_p1.mean() * 100), 2), "Pass2": round(float(f_p2.mean() * 100), 2), "Rot90_CropOnly": round(float(f_rt_crop.mean() * 100), 2), "Rot90_Both": round(float(f_rt_both.mean() * 100), 2)},
            "Solo_Pass2_minus_Rot90CropOnly": s7a.acq_bootstrap_diff(s_p2, s_rt_crop, acqs, BASE_SEED + 201),
            "Fused_Pass2_minus_Rot90CropOnly": s7a.acq_bootstrap_diff(f_p2, f_rt_crop, acqs, BASE_SEED + 202),
            "Fused_Pass2_minus_Pass1": s7a.acq_bootstrap_diff(f_p2, f_p1, acqs, BASE_SEED + 203),
        }

        # C4 FALSIFICATION WITHIN PANEL (holding local logits Lp2_seeds, Tg0, Tl0, gate g0 IDENTICAL!):
        rng_sh = np.random.default_rng(BASE_SEED + 500 + soff)
        r_actual = P["r_chip"]
        r_const_src = np.full_like(r_actual, source_val_mean_r_chip)
        r_const_pnl = np.full_like(r_actual, float(r_actual.mean()))
        r_shuf_pnl = r_actual[rng_sh.permutation(len(r_actual))]

        def _eval_c4(r_vec):
            Lg_c = P["Lg_m1"] - lam_star * r_vec[:, None] * b_clut[None, :]
            cg = (Lg_c.argmax(1) == y).astype(np.float64)
            cf = np.mean([(s6.fuse_2branch_relgate(Lg_c, ls, re_p2, rl_p2, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1) == y).astype(np.float64) for ls in Lp2_seeds], axis=0)
            return cg, cf

        cg_off, cf_off = (P["Lg_m1"].argmax(1) == y).astype(np.float64), f_p2
        cg_pair, cf_pair = _eval_c4(r_actual)
        cg_csrc, cf_csrc = _eval_c4(r_const_src)
        cg_cpnl, cf_cpnl = _eval_c4(r_const_pnl)
        cg_shuf, cf_shuf = _eval_c4(r_shuf_pnl)

        c4_falsification_by_panel[pname] = {
            "global_pct": {
                "Off": round(float(cg_off.mean() * 100), 2),
                "Paired_r": round(float(cg_pair.mean() * 100), 2),
                "ConstSourceMean_r": round(float(cg_csrc.mean() * 100), 2),
                "ConstPanelMean_r": round(float(cg_cpnl.mean() * 100), 2),
                "ShuffledWithinPanel_r": round(float(cg_shuf.mean() * 100), 2),
            },
            "fused_same_gate_pct": {
                "Off": round(float(cf_off.mean() * 100), 2),
                "Paired_r": round(float(cf_pair.mean() * 100), 2),
                "ConstSourceMean_r": round(float(cf_csrc.mean() * 100), 2),
                "ConstPanelMean_r": round(float(cf_cpnl.mean() * 100), 2),
                "ShuffledWithinPanel_r": round(float(cf_shuf.mean() * 100), 2),
            },
            "Global_Paired_minus_Off": s7a.acq_bootstrap_diff(cg_pair, cg_off, acqs, BASE_SEED + 301),
            "Global_Paired_minus_ConstSource": s7a.acq_bootstrap_diff(cg_pair, cg_csrc, acqs, BASE_SEED + 302),
            "Global_Paired_minus_ShuffledPanel": s7a.acq_bootstrap_diff(cg_pair, cg_shuf, acqs, BASE_SEED + 303),
            "Fused_Paired_minus_Off": s7a.acq_bootstrap_diff(cf_pair, cf_off, acqs, BASE_SEED + 304),
            "Fused_Paired_minus_ConstSource": s7a.acq_bootstrap_diff(cf_pair, cf_csrc, acqs, BASE_SEED + 305),
            "Fused_Paired_minus_ShuffledPanel": s7a.acq_bootstrap_diff(cf_pair, cf_shuf, acqs, BASE_SEED + 306),
        }
        print(
            f"  [{pname:12s}] C1 CropOnly(P2-RotCrop): Solo={c1_crop_only_report[pname]['Solo_Pass2_minus_Rot90CropOnly']['diff_pp']:+.2f}pp "
            f"Fused={c1_crop_only_report[pname]['Fused_Pass2_minus_Rot90CropOnly']['diff_pp']:+.2f}pp | "
            f"C4 Fused(Off/Pair/ConstSrc/ShufPnl)={cf_off.mean()*100:.2f}/{cf_pair.mean()*100:.2f}/{cf_csrc.mean()*100:.2f}/{cf_shuf.mean()*100:.2f}",
            flush=True,
        )

        # Accumulate Mixed-Severity Pool (`clean` + `panel_b_sh0` + `panel_c_sh16` = realistic heterogeneous environment!)
        if pname in ("clean", "panel_b_sh0", "panel_c_sh16"):
            mixed_pool["acqs"].append(acqs)
            mixed_pool["y"].append(y)
            mixed_pool["Lg_m1"].append(P["Lg_m1"])
            mixed_pool["r_chip"].append(r_actual)
            mixed_pool["re_p2"].append(re_p2)
            mixed_pool["rl_p2"].append(rl_p2)
            mixed_pool["Lp2_seeds"].append(Lp2_seeds)

        # C5 DIRECT CAUSAL OUTER-RING SWAP ON UNSEEN PANEL C!
        if pname in ("panel_c_sh0", "panel_c_sh16"):
            imgs_cln_m = build_matched_clean_shifted_imgs(tif["test"], P["gt_centers"])
            c_v2_orig, c_v2_hyb, c_v1 = [], [], []
            for sd in SEEDS:
                mv2 = v2_m[sd].to(device)
                mv1 = v1_m[sd].to(device)
                lo = s7a.eval_local_any(mv2, P["imgs"], P["px_p2"], P["py_p2"], P["m1_2ch"], bp56, bp84, device, True, False)
                lh = eval_v2_outer_ring_swapped(mv2, P["imgs"], imgs_cln_m, P["px_p2"], P["py_p2"], P["m1_2ch"], bp56, bp84, device)
                lv1 = s7a.eval_local_any(mv1, P["imgs"], P["px_p2"], P["py_p2"], P["m1_2ch"], bp56, bp84, device, False, False)
                mv2.cpu()
                mv1.cpu()
                c_v2_orig.append((lo.argmax(1) == y).astype(np.float64))
                c_v2_hyb.append((lh.argmax(1) == y).astype(np.float64))
                c_v1.append((lv1.argmax(1) == y).astype(np.float64))
            co, ch, cv1 = np.mean(c_v2_orig, 0), np.mean(c_v2_hyb, 0), np.mean(c_v1, 0)
            c5_ring_swap_report[pname] = {
                "V1_Tight56_pct": round(float(cv1.mean() * 100), 2),
                "V2_Dual56_84_PerturbedOuterRing_pct": round(float(co.mean() * 100), 2),
                "V2_Dual56_84_CleanOuterRing_SamePertInner56_pct": round(float(ch.mean() * 100), 2),
                "OuterRingCleanSwap_minus_Perturbed_pp": s7a.acq_bootstrap_diff(ch, co, acqs, BASE_SEED + 401),
            }
            print(
                f"  [C5 Ring-Swap {pname:12s}] V1_56={cv1.mean()*100:.2f}% | V2_Dual(PertRing)={co.mean()*100:.2f}% -> "
                f"V2_Dual(CleanOuterRing, SAME PertInner56!)={ch.mean()*100:.2f}% "
                f"({c5_ring_swap_report[pname]['OuterRingCleanSwap_minus_Perturbed_pp']['diff_pp']:+.2f}pp!)",
                flush=True,
            )

    # Evaluate Mixed-Severity Heterogeneous Pool (`Clean + Panel B 0px + Unseen Panel C ±16px`, N = 14,688)
    m_acqs = np.concatenate(mixed_pool["acqs"])
    m_y = np.concatenate(mixed_pool["y"])
    m_Lg = np.concatenate(mixed_pool["Lg_m1"])
    m_r = np.concatenate(mixed_pool["r_chip"])
    m_re = np.concatenate(mixed_pool["re_p2"])
    m_rl = np.concatenate(mixed_pool["rl_p2"])
    m_Lloc = [np.concatenate([mixed_pool["Lp2_seeds"][pi][si] for pi in range(3)]) for si in range(len(SEEDS))]
    m_r_const = np.full_like(m_r, float(m_r.mean()))
    m_r_shuf = m_r[np.random.default_rng(BASE_SEED + 999).permutation(len(m_r))]

    def _eval_mix(rv):
        Lgm = m_Lg if rv is None else (m_Lg - lam_star * rv[:, None] * b_clut[None, :])
        cg = (Lgm.argmax(1) == m_y).astype(np.float64)
        cf = np.mean([(s6.fuse_2branch_relgate(Lgm, ls, m_re, m_rl, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1) == m_y).astype(np.float64) for ls in m_Lloc], axis=0)
        return cg, cf

    mg_off, mf_off = _eval_mix(None)
    mg_pair, mf_pair = _eval_mix(m_r)
    mg_cst, mf_cst = _eval_mix(m_r_const)
    mg_shf, mf_shf = _eval_mix(m_r_shuf)
    c4_mixed_pool_report = {
        "n_chips": int(len(m_y)),
        "global_pct": {"Off": round(float(mg_off.mean() * 100), 2), "Paired_r": round(float(mg_pair.mean() * 100), 2), "ConstMean_r": round(float(mg_cst.mean() * 100), 2), "Shuffled_r": round(float(mg_shf.mean() * 100), 2)},
        "fused_pct": {"Off": round(float(mf_off.mean() * 100), 2), "Paired_r": round(float(mf_pair.mean() * 100), 2), "ConstMean_r": round(float(mf_cst.mean() * 100), 2), "Shuffled_r": round(float(mf_shf.mean() * 100), 2)},
        "Global_Paired_minus_ConstMean": s7a.acq_bootstrap_diff(mg_pair, mg_cst, m_acqs, BASE_SEED + 601),
        "Global_Paired_minus_Shuffled": s7a.acq_bootstrap_diff(mg_pair, mg_shf, m_acqs, BASE_SEED + 602),
        "Fused_Paired_minus_Off": s7a.acq_bootstrap_diff(mf_pair, mf_off, m_acqs, BASE_SEED + 603),
        "Fused_Paired_minus_ConstMean": s7a.acq_bootstrap_diff(mf_pair, mf_cst, m_acqs, BASE_SEED + 604),
        "Fused_Paired_minus_Shuffled": s7a.acq_bootstrap_diff(mf_pair, mf_shf, m_acqs, BASE_SEED + 605),
    }
    print(f"\n  [C4 Mixed-Severity Pool N={len(m_y)}] Global(Off/Pair/Const/Shuf)={c4_mixed_pool_report['global_pct']} | Fused={c4_mixed_pool_report['fused_pct']}", flush=True)

    assert d.base.AUDIT.target_reads == 0, "FATAL: target_reads != 0!"

    amendment_manifest = {
        "stage": "Stage 7 Pre-Target Written Amendment Manifest (STRICTLY SOURCE-ONLY)",
        "parent_manifest_path": str(orig_man_p),
        "parent_manifest_sha256": orig_man_sha,
        "amendment_script_sha256": script_sha,
        "source_access_audit": d.base.AUDIT.summary(),
        "primary_endpoint": "Equal-weight 3-scene Top-1 accuracy across all 77,791 EOC_scene target chips (2,000 acquisition-grouped bootstrap 95% CI); 12,047 parity subset and HH polarization reported as overlapping secondary analyses.",
        "sole_primary_comparison_C1": {
            "description": "Same image, frozen S5_L3_56 weights, aligned M1_v2 local risk map, and identical frozen CertGate (T_g=0.4775, T_l=1.0512, a0=1.0, br=0.0, bu=1.0, lam_debias=0.0): Pass-2 M1-modulated peak crop vs Pass-1 peak crop.",
            "controls": [
                "Rot90Peak_CropOnly: peak from 2ch-Rot90 M1 map, local pooling & gate risk from ORIGINAL ALIGNED M1_v2 map",
                "Rot90_Both: joint crop + local pooling misalignment control",
            ],
        },
        "secondary_comparisons": {
            "C2_Local_M1": "Training-time single-factor S5_L1_CE_WithM1 vs L1_CE_NoM1 (Pass-1 crop, 3 seeds) reported separately from inference-time Aligned vs 2ch-Rot90.",
            "C3_Gate_Selection": "CertGate(a0=1.0, br=0.0, bu=1.0) vs CalStatic_SameA(1.0, 0.0, 0.0), CalStatic_BestA(0.8, 0.0, 0.0), RawStatic(0.8), and explicit Probe_Br1(1.0, 1.0, 1.0) at fixed (T_g, T_l, Pass-2 crops).",
            "C4_Debiasing_And_Falsification": {
                "lambda_star": lam_star,
                "source_val_mean_r_chip": source_val_mean_r_chip,
                "arms": [
                    "Off (lam=0)",
                    "PairedRisk (-lam* * r_chip(x) * b_clut)",
                    "ConstSourceMeanRisk (-lam* * source_val_mean_r_chip * b_clut)",
                    "ConstSceneMeanRisk_OracleCtrl (-lam* * mean_scene(r_chip) * b_clut, post-hoc falsification control)",
                    "ShuffledWithinSceneRisk (-lam* * permute(r_chip) * b_clut, post-hoc falsification control)",
                ],
                "evaluated_on": "Both Global R4+M1_v2 branch AND same-gate Fused S5_L3_56(Pass-2) branch; Urban X3000 & SmallCar labeled as previously identified diagnostics.",
            },
            "C5_Local_Variants_And_SeedAgg": {
                "original_val_rule_winner": "V2_Pass2_Dual56_84 (preserved with its exact locked cal_table entry)",
                "source_panelC_amended_56x56": "V1_Pass2_56 (recorded with its exact locked cal_table entry)",
                "frozen_baseline_56x56": "S5_L3_56 (Pass-2 crop)",
                "seed_aggregation": "Primary reporting uses 3-seed mean +/- SD across individual seeds; 3-seed mean-logit ensemble (with locked T_l_ens_meanlogits) reported alongside as deployment ensemble.",
            },
        },
        "locked_calibrations": cal_table,
        "pure_source_falsification_results": {
            "C1_crop_only_master_test": c1_crop_only_report,
            "C4_falsification_by_panel": c4_falsification_by_panel,
            "C4_falsification_mixed_severity_pool_14688": c4_mixed_pool_report,
            "C5_outer_ring_clean_swap_panel_c": c5_ring_swap_report,
        },
    }
    am_p = OUT_DIR / "stage7_pre_target_amendment_manifest.json"
    am_p.write_text(json.dumps(amendment_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[AMENDMENT LOCKED AT total_target_reads=0] -> {am_p} (SHA={d.sha(am_p)[:16]}..., {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
