#!/usr/bin/env python3
"""
Stage 7B: Single One-Shot Frozen Target Re-Evaluation on Previously Examined EOC_scene Benchmark
Runs ONLY AFTER both `stage7_pre_target_freeze_manifest.json` (SHA: 9919d07a...acfde9b6) AND
`stage7_pre_target_amendment_manifest.json` pass cryptographic verification (`total_target_reads == 0`).

ZERO training, ZERO hyperparameter tuning, ZERO post-hoc selection.
Evaluates:
  - Primary Endpoint: Equal-weight 3-scene Top-1 across all 77,791 real chips (2,000 acq-grouped bootstrap 95% CIs)
  - Overlapping Secondary Endpoints: Exact 12,047 R4 parity subset & HH single-polarization slice
  - SOLE PRIMARY COMPARISON (C1): Same image, frozen S5_L3_56, aligned M1_v2 local risk, identical frozen
    CertGate (1.0, 0.0, 1.0) -> Pass-2 M1-modulated peak vs Pass-1 peak (+ CropOnly Rot90 & Joint Rot90 controls!)
  - Secondary C2: Single-factor CE Local M1 (`S5_L1_CE_WithM1 - L1_CE_NoM1`) + Inference `Aligned - 2ch_Rot90`
  - Secondary C3: `CertGate(1,0,1)` vs `CalStatic_SameA(1,0,0)`, `CalStatic_BestA(0.8,0,0)`, `RawStatic(0.8)`, & `Probe_Br1(1,1,1)`
  - Secondary C4: Counterfactual Debiasing (`PairedRisk` vs `Off`, `ConstSourceMean`, `ConstSceneMean`, `ShuffledWithinScene`)
                  on BOTH Global branch and Same-Gate Fused branch (+ Urban X3000 & SmallCar diagnostics)
  - Secondary C5: Original val-winner `V2_Dual56_84` vs `V1_Pass2_56` vs `S5_L3_56` (3-seed mean +/- SD & 3-seed mean-logit ensemble)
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
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

for _p in (OUT_DIR, S6_DIR, S5_DIR, S4A_DIR, S3A_DIR, S2F_DIR, S2E_DIR, S2D_DIR, S2C_DIR, S2_DIR, SARATRX_ROOT):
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
import stage7a_source_attribution_and_freeze as s7a  # noqa: E402

SEEDS = [20261128, 20261129, 20261130]
BASE_SEED = 20261128
CROP56 = 56
CROP84 = 84


def verify_pre_target_manifests() -> tuple[dict, dict, str, str]:
    m1_p = OUT_DIR / "stage7_pre_target_freeze_manifest.json"
    m2_p = OUT_DIR / "stage7_pre_target_amendment_manifest.json"
    assert m1_p.exists() and m2_p.exists(), "Pre-target manifests missing!"
    sha1, sha2 = d.sha(m1_p), d.sha(m2_p)
    m1 = json.loads(m1_p.read_text(encoding="utf-8"))
    m2 = json.loads(m2_p.read_text(encoding="utf-8"))
    assert sha1 == m2["parent_manifest_sha256"], "Amendment parent SHA mismatch!"
    assert m1["source_access_audit"]["total_target_reads"] == 0, "Parent manifest target_reads != 0!"
    assert m2["source_access_audit"]["total_target_reads"] == 0, "Amendment manifest target_reads != 0!"
    assert d.sha(OUT_DIR / "b_clut_pure_source_40d.npy") == m1["b_clut_sha256"], "b_clut SHA mismatch!"
    return m1, m2, sha1, sha2


def load_all_verified_models(m1: dict, device: torch.device) -> dict:
    r4_enc, r4_sha = s4a.load_frozen_lean_r4(device)
    assert r4_sha == m1["r4_checkpoint_sha256"], "Lean R4 SHA mismatch!"
    m1_bank = s2f.load_frozen_m1_bank(S2E_DIR / "M1_MLP_v2", device)

    l1_no, l1_w, s5_l3, v1_m, v2_m = {}, {}, {}, {}, {}
    ch = m1["checkpoint_hashes"]
    for sd in SEEDS:
        sds = str(sd)
        p_no = OUT_DIR / f"seed{sd}_L1_CE_NoM1.pt"
        assert d.sha(p_no) == ch["L1_CE_NoM1"][sds]
        m = s5.LocalSIPCNet(num_classes=40, n_domains=5)
        m.load_state_dict(torch.load(p_no, map_location="cpu", weights_only=False)["state_dict"])
        l1_no[sd] = m.eval()

        p_w = S5_DIR / f"seed{sd}_L1_CE.pt"
        assert d.sha(p_w) == ch["S5_L1_CE_WithM1"][sds]
        m = s5.LocalSIPCNet(num_classes=40, n_domains=5)
        m.load_state_dict(torch.load(p_w, map_location="cpu", weights_only=False)["state_dict"])
        l1_w[sd] = m.eval()

        p_l3 = S5_DIR / f"seed{sd}_L3_PairInv_CDAN.pt"
        assert d.sha(p_l3) == ch["S5_L3_56"][sds]
        m = s5.LocalSIPCNet(num_classes=40, n_domains=5)
        m.load_state_dict(torch.load(p_l3, map_location="cpu", weights_only=False)["state_dict"])
        s5_l3[sd] = m.eval()

        p_v1 = OUT_DIR / f"seed{sd}_V1_Pass2Crop_56.pt"
        assert d.sha(p_v1) == ch["V1_Pass2Crop_56"][sds]
        m = s5.LocalSIPCNet(num_classes=40, n_domains=5)
        m.load_state_dict(torch.load(p_v1, map_location="cpu", weights_only=False)["state_dict"])
        v1_m[sd] = m.eval()

        p_v2 = OUT_DIR / f"seed{sd}_V2_Pass2Crop_Dual56_84.pt"
        assert d.sha(p_v2) == ch["V2_Pass2Crop_Dual56_84"][sds]
        m = s7a.DualScaleLocalSIPCNet(in_ch=8)
        m.load_state_dict(torch.load(p_v2, map_location="cpu", weights_only=False)["state_dict"])
        v2_m[sd] = m.eval()

    return {
        "r4_enc": r4_enc, "m1_bank": m1_bank,
        "l1_no": l1_no, "l1_w": l1_w, "s5_l3": s5_l3, "v1": v1_m, "v2": v2_m,
    }


def extract_or_load_scene_cache(
    sc: str, sc_idx: int, pack: dict, models: dict, sorted_to_tid: np.ndarray, bp224: torch.Tensor, bp56: torch.Tensor, bp84: torch.Tensor, device: torch.device
) -> dict:
    cp = OUT_DIR / f"cache_stage7b_target_{sc}.npz"
    if cp.exists():
        z = np.load(cp)
        print(f"  [CACHE HIT] Loaded {cp.name}", flush=True)
        return {k: z[k].astype(np.float32) for k in z.files}

    t0 = time.time()
    imgs = pack["imgs"]
    N = len(imgs)
    CHUNK = 2048
    out = {
        "L_r4": np.empty((N, 40), dtype=np.float16),
        "Lg_m1": np.empty((N, 40), dtype=np.float16),
        "r_chip": np.empty(N, dtype=np.float32),
        "px_p1": np.empty(N, dtype=np.float32), "py_p1": np.empty(N, dtype=np.float32),
        "px_p2": np.empty(N, dtype=np.float32), "py_p2": np.empty(N, dtype=np.float32),
        "px_rt": np.empty(N, dtype=np.float32), "py_rt": np.empty(N, dtype=np.float32),
        "rl_p1": np.empty(N, dtype=np.float32), "re_p1": np.empty(N, dtype=np.float32),
        "rl_p2": np.empty(N, dtype=np.float32), "re_p2": np.empty(N, dtype=np.float32),
        "rl_rt_crop": np.empty(N, dtype=np.float32), "re_rt_crop": np.empty(N, dtype=np.float32),
        "rl_rt_both": np.empty(N, dtype=np.float32), "re_rt_both": np.empty(N, dtype=np.float32),
    }
    for sd in SEEDS:
        for tag in ("l1_no_p1", "l1_w_p1", "l1_rot_p1", "s5l3_p1", "s5l3_p2", "s5l3_rt_crop", "s5l3_rt_both", "v1_p2", "v2_p2"):
            out[f"s{sd}_{tag}"] = np.empty((N, 40), dtype=np.float16)

    r4_enc, m1_bank = models["r4_enc"], models["m1_bank"]
    for s in range(0, N, CHUNK):
        e = min(N, s + CHUNK)
        im = imgs[s:e]
        z0 = np.zeros(e - s, np.int64)
        A24_p1, L_r4, pre10 = s4a.run_lean_r4_pass1(r4_enc, im, bp224, sorted_to_tid, device, cache_block=10)
        px_p1, py_p1, _, _ = s4a.attn_to_peak_shift(A24_p1)
        cm = s5.compute_m1_fixed_maps_full(im, m1_bank, device, BASE_SEED + 80000 + sc_idx * 100 + (s // CHUNK))
        m1_rot2ch, rev_rot_flat = s7a.rotate_m1_2ch_consistent(cm["m1_2ch"], BASE_SEED + 81000 + sc_idx * 100 + (s // CHUNK))
        dp_ea = s4a.project_and_center_rev_maps(cm["Ea_rev"], z0, z0)
        dp_rot = s4a.project_and_center_rev_maps(rev_rot_flat, z0, z0)
        Lg_m1, A24_p2 = s7a.forward_lean_r4_pass2_with_a24(r4_enc, pre10, dp_ea, 3.0, 11.2, sorted_to_tid, device)
        _, A24_rot = s7a.forward_lean_r4_pass2_with_a24(r4_enc, pre10, dp_rot, 3.0, 11.2, sorted_to_tid, device)
        del pre10
        px_p2, py_p2, _, _ = s4a.attn_to_peak_shift(A24_p2)
        px_rt, py_rt, _, _ = s4a.attn_to_peak_shift(A24_rot)

        out["L_r4"][s:e] = L_r4.astype(np.float16)
        out["Lg_m1"][s:e] = Lg_m1.astype(np.float16)
        out["r_chip"][s:e] = (cm["m1_2ch"][:, 0].astype(np.float32) + 0.35 * cm["m1_2ch"][:, 1].astype(np.float32)).mean(axis=(1, 2))
        out["px_p1"][s:e], out["py_p1"][s:e] = px_p1, py_p1
        out["px_p2"][s:e], out["py_p2"][s:e] = px_p2, py_p2
        out["px_rt"][s:e], out["py_rt"][s:e] = px_rt, py_rt

        out["rl_p1"][s:e], out["re_p1"][s:e] = s7a.rloc_rext_half_open(cm["m1_2ch"], s7a.peaks_to_boxes_sz(px_p1, py_p1, CROP56))
        out["rl_p2"][s:e], out["re_p2"][s:e] = s7a.rloc_rext_half_open(cm["m1_2ch"], s7a.peaks_to_boxes_sz(px_p2, py_p2, CROP56))
        out["rl_rt_crop"][s:e], out["re_rt_crop"][s:e] = s7a.rloc_rext_half_open(cm["m1_2ch"], s7a.peaks_to_boxes_sz(px_rt, py_rt, CROP56))
        out["rl_rt_both"][s:e], out["re_rt_both"][s:e] = s7a.rloc_rext_half_open(m1_rot2ch, s7a.peaks_to_boxes_sz(px_rt, py_rt, CROP56))

        for sd in SEEDS:
            mn = models["l1_no"][sd].to(device)
            mw = models["l1_w"][sd].to(device)
            ml3 = models["s5_l3"][sd].to(device)
            mv1 = models["v1"][sd].to(device)
            mv2 = models["v2"][sd].to(device)

            out[f"s{sd}_l1_no_p1"][s:e] = s7a.eval_local_any(mn, im, px_p1, py_p1, cm["m1_2ch"], bp56, bp84, device, False, True).astype(np.float16)
            out[f"s{sd}_l1_w_p1"][s:e] = s7a.eval_local_any(mw, im, px_p1, py_p1, cm["m1_2ch"], bp56, bp84, device, False, False).astype(np.float16)
            out[f"s{sd}_l1_rot_p1"][s:e] = s7a.eval_local_any(mw, im, px_p1, py_p1, m1_rot2ch, bp56, bp84, device, False, False).astype(np.float16)

            out[f"s{sd}_s5l3_p1"][s:e] = s7a.eval_local_any(ml3, im, px_p1, py_p1, cm["m1_2ch"], bp56, bp84, device, False, False).astype(np.float16)
            out[f"s{sd}_s5l3_p2"][s:e] = s7a.eval_local_any(ml3, im, px_p2, py_p2, cm["m1_2ch"], bp56, bp84, device, False, False).astype(np.float16)
            out[f"s{sd}_s5l3_rt_crop"][s:e] = s7a.eval_local_any(ml3, im, px_rt, py_rt, cm["m1_2ch"], bp56, bp84, device, False, False).astype(np.float16)
            out[f"s{sd}_s5l3_rt_both"][s:e] = s7a.eval_local_any(ml3, im, px_rt, py_rt, m1_rot2ch, bp56, bp84, device, False, False).astype(np.float16)

            out[f"s{sd}_v1_p2"][s:e] = s7a.eval_local_any(mv1, im, px_p2, py_p2, cm["m1_2ch"], bp56, bp84, device, False, False).astype(np.float16)
            out[f"s{sd}_v2_p2"][s:e] = s7a.eval_local_any(mv2, im, px_p2, py_p2, cm["m1_2ch"], bp56, bp84, device, True, False).astype(np.float16)

            mn.cpu(); mw.cpu(); ml3.cpu(); mv1.cpu(); mv2.cpu()
        torch.cuda.empty_cache()

    np.savez_compressed(cp, **out)
    print(f"  Cached {sc:8s} ({N:5d} chips, {time.time()-t0:.1f}s)", flush=True)
    return {k: v.astype(np.float32) for k, v in out.items()}


def main():
    t0 = time.time()
    device = torch.device("cuda")
    script_sha = d.sha(Path(__file__).resolve())
    m1, m2, sha1, sha2 = verify_pre_target_manifests()
    print("=" * 84)
    print("STAGE 7B: SINGLE ONE-SHOT FROZEN TARGET RE-EVALUATION (77,791 CHIPS)")
    print(f"Verified Parent Manifest SHA   : {sha1}")
    print(f"Verified Amendment Manifest SHA: {sha2}")
    print("=" * 84, flush=True)

    ms = d.base.build_master_split(np.random.default_rng(20261127))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    sorted_to_tid = s4a.build_sorted_to_tid(ms, cls_names)

    models = load_all_verified_models(m1, device)
    bp224 = s2c.make_bp_mask_224(device, 0.02, 0.30)
    bp56 = s5.make_bp_mask_56(device)
    bp84 = s7a.make_bp_mask_sz(CROP84, device)
    b_clut = np.load(OUT_DIR / "b_clut_pure_source_40d.npy").astype(np.float32)
    cal = m2["locked_calibrations"]
    lam_star = float(m2["secondary_comparisons"]["C4_Debiasing_And_Falsification"]["lambda_star"])
    r_src_mean = float(m2["secondary_comparisons"]["C4_Debiasing_And_Falsification"]["source_val_mean_r_chip"])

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

    cache = {}
    loc_diag = {}
    for si, sc in enumerate(("factory", "urban", "woodland")):
        cache[sc] = extract_or_load_scene_cache(sc, si, full_scenes[sc], models, sorted_to_tid, bp224, bp56, bp84, device)
        bx = full_scenes[sc]["boxes"].astype(np.float32)
        cb = cache[sc]
        in_p1 = (cb["px_p1"] >= bx[:, 0]) & (cb["px_p1"] < bx[:, 2]) & (cb["py_p1"] >= bx[:, 1]) & (cb["py_p1"] < bx[:, 3])
        in_p2 = (cb["px_p2"] >= bx[:, 0]) & (cb["px_p2"] < bx[:, 2]) & (cb["py_p2"] >= bx[:, 1]) & (cb["py_p2"] < bx[:, 3])
        in_rt = (cb["px_rt"] >= bx[:, 0]) & (cb["px_rt"] < bx[:, 2]) & (cb["py_rt"] >= bx[:, 1]) & (cb["py_rt"] < bx[:, 3])
        disp21 = np.hypot(cb["px_p2"] - cb["px_p1"], cb["py_p2"] - cb["py_p1"])
        loc_diag[sc] = {
            "peak_in_gtbox_Pass1_pct": round(float(in_p1.mean() * 100), 2),
            "peak_in_gtbox_Pass2_pct": round(float(in_p2.mean() * 100), 2),
            "peak_in_gtbox_Rot90_pct": round(float(in_rt.mean() * 100), 2),
            "pass2_vs_pass1_displacement_gt12px_pct": round(float((disp21 > 12.0).mean() * 100), 2),
            "pass2_vs_pass1_displacement_mean_px": round(float(disp21.mean()), 2),
        }
        print(f"  [Loc Diag {sc:8s}] {loc_diag[sc]}", flush=True)

    # =========================================================================
    # CONSTRUCT ALL PRE-SPECIFIED PREDICTION DICTS (1-SEED & 3-SEED)
    # =========================================================================
    pg = {k: {} for k in (
        "Lean_R4", "Global_M1v2_Off", "Global_M1v2_PairedDebias",
        "Global_M1v2_ConstSrcDebias", "Global_M1v2_ConstSceneDebias", "Global_M1v2_ShuffledSceneDebias",
        "Ens3_S5L3_Pass2_CertGate", "Ens3_S5L3_Pass2_WithDebias",
        "Ens3_V1_Pass2_NoDebias", "Ens3_V1_Pass2_WithDebias",
        "Ens3_V2_Dual_NoDebias", "Ens3_V2_Dual_WithDebias",
    )}
    p3 = {sd: {} for sd in SEEDS}

    c_s5_nd = cal["S5_L3_56_NoDebias"]
    c_s5_wd = cal["S5_L3_56_WithDebias"]
    c_v1_nd = cal["V1_Pass2_56_NoDebias"]
    c_v1_wd = cal["V1_Pass2_56_WithDebias"]
    c_v2_nd = cal["V2_Dual56_84_NoDebias"]
    c_v2_wd = cal["V2_Dual56_84_WithDebias"]

    for si, sc in enumerate(("factory", "urban", "woodland")):
        cb = cache[sc]
        Lg0 = cb["L_r4"]
        Lg2 = cb["Lg_m1"]
        rc = cb["r_chip"]
        rng_sh = np.random.default_rng(BASE_SEED + 9100 + si)
        rc_shuf = rc[rng_sh.permutation(len(rc))]
        rc_sc_mean = np.full_like(rc, float(rc.mean()))
        rc_src_mean = np.full_like(rc, r_src_mean)

        Lg_pair = Lg2 - lam_star * rc[:, None] * b_clut[None, :]
        Lg_csrc = Lg2 - lam_star * rc_src_mean[:, None] * b_clut[None, :]
        Lg_cscn = Lg2 - lam_star * rc_sc_mean[:, None] * b_clut[None, :]
        Lg_shuf = Lg2 - lam_star * rc_shuf[:, None] * b_clut[None, :]

        pg["Lean_R4"][sc] = Lg0.argmax(1)
        pg["Global_M1v2_Off"][sc] = Lg2.argmax(1)
        pg["Global_M1v2_PairedDebias"][sc] = Lg_pair.argmax(1)
        pg["Global_M1v2_ConstSrcDebias"][sc] = Lg_csrc.argmax(1)
        pg["Global_M1v2_ConstSceneDebias"][sc] = Lg_cscn.argmax(1)
        pg["Global_M1v2_ShuffledSceneDebias"][sc] = Lg_shuf.argmax(1)

        re_p1, rl_p1 = cb["re_p1"], cb["rl_p1"]
        re_p2, rl_p2 = cb["re_p2"], cb["rl_p2"]
        re_rtc, rl_rtc = cb["re_rt_crop"], cb["rl_rt_crop"]
        re_rtb, rl_rtb = cb["re_rt_both"], cb["rl_rt_both"]

        Tg0, Tl0 = c_s5_nd["T_g"], c_s5_nd["T_l"]
        g0 = c_s5_nd["Locked_Gate"]  # (1.0, 0.0, 1.0)

        for sd in SEEDS:
            d_sd = p3[sd]
            l1_no = cb[f"s{sd}_l1_no_p1"]
            l1_w = cb[f"s{sd}_l1_w_p1"]
            l1_rt = cb[f"s{sd}_l1_rot_p1"]
            s5_p1 = cb[f"s{sd}_s5l3_p1"]
            s5_p2 = cb[f"s{sd}_s5l3_p2"]
            s5_rtc = cb[f"s{sd}_s5l3_rt_crop"]
            s5_rtb = cb[f"s{sd}_s5l3_rt_both"]
            v1_p2 = cb[f"s{sd}_v1_p2"]
            v2_p2 = cb[f"s{sd}_v2_p2"]

            for k in (
                "Solo_L1_NoM1_P1", "Solo_L1_WithM1_P1", "Solo_L1_Rot90_P1",
                "Solo_S5L3_Pass1", "Solo_S5L3_Pass2", "Solo_S5L3_Rot90CropOnly", "Solo_S5L3_Rot90Both",
                "Solo_V1_Pass2", "Solo_V2_Dual_Pass2",
                "C1_Fused_Pass1_SameGate", "C1_Fused_Pass2_SameGate", "C1_Fused_Rot90CropOnly_SameGate", "C1_Fused_Rot90Both_SameGate",
                "C3_RawStatic_08", "C3_CalStatic_BestA_08", "C3_CalStatic_SameA_10", "C3_Probe_Br1_SameABu",
                "C4_Fused_SameGate_PairedDebias", "C4_Fused_SameGate_ConstSrcDebias", "C4_Fused_SameGate_ConstSceneDebias", "C4_Fused_SameGate_ShuffledSceneDebias",
                "C5_S5L3_Pass2_WithDebias_OwnCal", "C5_V1_Pass2_NoDebias_OwnCal", "C5_V1_Pass2_WithDebias_OwnCal",
                "C5_V2_Dual_NoDebias_OwnCal", "C5_V2_Dual_WithDebias_OwnCal",
            ):
                d_sd.setdefault(k, {})

            d_sd["Solo_L1_NoM1_P1"][sc] = l1_no.argmax(1)
            d_sd["Solo_L1_WithM1_P1"][sc] = l1_w.argmax(1)
            d_sd["Solo_L1_Rot90_P1"][sc] = l1_rt.argmax(1)
            d_sd["Solo_S5L3_Pass1"][sc] = s5_p1.argmax(1)
            d_sd["Solo_S5L3_Pass2"][sc] = s5_p2.argmax(1)
            d_sd["Solo_S5L3_Rot90CropOnly"][sc] = s5_rtc.argmax(1)
            d_sd["Solo_S5L3_Rot90Both"][sc] = s5_rtb.argmax(1)
            d_sd["Solo_V1_Pass2"][sc] = v1_p2.argmax(1)
            d_sd["Solo_V2_Dual_Pass2"][sc] = v2_p2.argmax(1)

            # C1: SOLE PRIMARY COMPARISON (identical gate g0, identical Tg0, Tl0, lam=0)
            d_sd["C1_Fused_Pass1_SameGate"][sc] = s6.fuse_2branch_relgate(Lg2, s5_p1, re_p1, rl_p1, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1)
            d_sd["C1_Fused_Pass2_SameGate"][sc] = s6.fuse_2branch_relgate(Lg2, s5_p2, re_p2, rl_p2, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1)
            d_sd["C1_Fused_Rot90CropOnly_SameGate"][sc] = s6.fuse_2branch_relgate(Lg2, s5_rtc, re_rtc, rl_rtc, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1)
            d_sd["C1_Fused_Rot90Both_SameGate"][sc] = s6.fuse_2branch_relgate(Lg2, s5_rtb, re_rtb, rl_rtb, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1)

            # C3: Gate comparisons at fixed Pass-2 crops & fixed Tg0, Tl0
            d_sd["C3_RawStatic_08"][sc] = s6.fuse_2branch_relgate(Lg2, s5_p2, re_p2, rl_p2, Tg0, Tl0, 0.8, 0.0, 0.0, False).argmax(1)
            d_sd["C3_CalStatic_BestA_08"][sc] = s6.fuse_2branch_relgate(Lg2, s5_p2, re_p2, rl_p2, Tg0, Tl0, c_s5_nd["CalStatic_BestA"]["a0"], 0.0, 0.0, True).argmax(1)
            d_sd["C3_CalStatic_SameA_10"][sc] = s6.fuse_2branch_relgate(Lg2, s5_p2, re_p2, rl_p2, Tg0, Tl0, g0["a0"], 0.0, 0.0, True).argmax(1)
            d_sd["C3_Probe_Br1_SameABu"][sc] = s6.fuse_2branch_relgate(Lg2, s5_p2, re_p2, rl_p2, Tg0, Tl0, g0["a0"], 1.0, g0["bu"], True).argmax(1)

            # C4: Unconfounded Same-Gate Fused Debiasing + Falsification Controls (exact same s5_p2, Tg0, Tl0, g0!)
            d_sd["C4_Fused_SameGate_PairedDebias"][sc] = s6.fuse_2branch_relgate(Lg_pair, s5_p2, re_p2, rl_p2, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1)
            d_sd["C4_Fused_SameGate_ConstSrcDebias"][sc] = s6.fuse_2branch_relgate(Lg_csrc, s5_p2, re_p2, rl_p2, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1)
            d_sd["C4_Fused_SameGate_ConstSceneDebias"][sc] = s6.fuse_2branch_relgate(Lg_cscn, s5_p2, re_p2, rl_p2, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1)
            d_sd["C4_Fused_SameGate_ShuffledSceneDebias"][sc] = s6.fuse_2branch_relgate(Lg_shuf, s5_p2, re_p2, rl_p2, Tg0, Tl0, g0["a0"], g0["br"], g0["bu"], True).argmax(1)

            # C5: Own-calibrated systems (S5_L3 WithDebias, V1 No/WithDebias, V2 No/WithDebias)
            gsd = c_s5_wd["Locked_Gate"]
            d_sd["C5_S5L3_Pass2_WithDebias_OwnCal"][sc] = s6.fuse_2branch_relgate(Lg_pair, s5_p2, re_p2, rl_p2, c_s5_wd["T_g"], c_s5_wd["T_l"], gsd["a0"], gsd["br"], gsd["bu"], True).argmax(1)
            gv1n = c_v1_nd["Locked_Gate"]
            d_sd["C5_V1_Pass2_NoDebias_OwnCal"][sc] = s6.fuse_2branch_relgate(Lg2, v1_p2, re_p2, rl_p2, c_v1_nd["T_g"], c_v1_nd["T_l"], gv1n["a0"], gv1n["br"], gv1n["bu"], True).argmax(1)
            gv1d = c_v1_wd["Locked_Gate"]
            d_sd["C5_V1_Pass2_WithDebias_OwnCal"][sc] = s6.fuse_2branch_relgate(Lg_pair, v1_p2, re_p2, rl_p2, c_v1_wd["T_g"], c_v1_wd["T_l"], gv1d["a0"], gv1d["br"], gv1d["bu"], True).argmax(1)
            gv2n = c_v2_nd["Locked_Gate"]
            d_sd["C5_V2_Dual_NoDebias_OwnCal"][sc] = s6.fuse_2branch_relgate(Lg2, v2_p2, re_p2, rl_p2, c_v2_nd["T_g"], c_v2_nd["T_l"], gv2n["a0"], gv2n["br"], gv2n["bu"], True).argmax(1)
            gv2d = c_v2_wd["Locked_Gate"]
            d_sd["C5_V2_Dual_WithDebias_OwnCal"][sc] = s6.fuse_2branch_relgate(Lg_pair, v2_p2, re_p2, rl_p2, c_v2_wd["T_g"], c_v2_wd["T_l"], gv2d["a0"], gv2d["br"], gv2d["bu"], True).argmax(1)

        # 3-Seed Mean-Logit Ensembles (using exact locked T_l_ens_meanlogits!)
        ens_s5 = np.mean([cb[f"s{sd}_s5l3_p2"] for sd in SEEDS], axis=0)
        ens_v1 = np.mean([cb[f"s{sd}_v1_p2"] for sd in SEEDS], axis=0)
        ens_v2 = np.mean([cb[f"s{sd}_v2_p2"] for sd in SEEDS], axis=0)
        pg["Ens3_S5L3_Pass2_CertGate"][sc] = s6.fuse_2branch_relgate(Lg2, ens_s5, re_p2, rl_p2, c_s5_nd["T_g"], c_s5_nd["T_l_ens_meanlogits"], g0["a0"], g0["br"], g0["bu"], True).argmax(1)
        gsd = c_s5_wd["Locked_Gate"]
        pg["Ens3_S5L3_Pass2_WithDebias"][sc] = s6.fuse_2branch_relgate(Lg_pair, ens_s5, re_p2, rl_p2, c_s5_wd["T_g"], c_s5_wd["T_l_ens_meanlogits"], gsd["a0"], gsd["br"], gsd["bu"], True).argmax(1)
        gv1n = c_v1_nd["Locked_Gate"]
        pg["Ens3_V1_Pass2_NoDebias"][sc] = s6.fuse_2branch_relgate(Lg2, ens_v1, re_p2, rl_p2, c_v1_nd["T_g"], c_v1_nd["T_l_ens_meanlogits"], gv1n["a0"], gv1n["br"], gv1n["bu"], True).argmax(1)
        gv1d = c_v1_wd["Locked_Gate"]
        pg["Ens3_V1_Pass2_WithDebias"][sc] = s6.fuse_2branch_relgate(Lg_pair, ens_v1, re_p2, rl_p2, c_v1_wd["T_g"], c_v1_wd["T_l_ens_meanlogits"], gv1d["a0"], gv1d["br"], gv1d["bu"], True).argmax(1)
        gv2n = c_v2_nd["Locked_Gate"]
        pg["Ens3_V2_Dual_NoDebias"][sc] = s6.fuse_2branch_relgate(Lg2, ens_v2, re_p2, rl_p2, c_v2_nd["T_g"], c_v2_nd["T_l_ens_meanlogits"], gv2n["a0"], gv2n["br"], gv2n["bu"], True).argmax(1)
        gv2d = c_v2_wd["Locked_Gate"]
        pg["Ens3_V2_Dual_WithDebias"][sc] = s6.fuse_2branch_relgate(Lg_pair, ens_v2, re_p2, rl_p2, c_v2_wd["T_g"], c_v2_wd["T_l_ens_meanlogits"], gv2d["a0"], gv2d["br"], gv2d["bu"], True).argmax(1)

    def evaluate_suite(scene_packs: dict, pg_in: dict, p3_in: dict, title: str) -> dict:
        print(f"\n=== {title} ===", flush=True)
        out = {"single_arms": {}, "mean_3seed_arms": {}, "contrasts": {}, "smallcar_sink": {}}
        for ak, pd in pg_in.items():
            row = {sc: s2b.score_predictions(pd[sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
            row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
            row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
            sm = s3a.smallcar_and_sink_diagnostics(pd, scene_packs, cls_to_idx)
            out["single_arms"][ak] = row
            out["smallcar_sink"][ak] = sm
            print(f"  {ak:36s} | F={row['factory']['top1']*100:5.2f} U={row['urban']['top1']*100:5.2f} W={row['woodland']['top1']*100:5.2f} | Mean3={row['mean_3scene_top1']*100:5.2f}% | U_Sm={sm['urban']['smallcar_recall']*100:4.1f} U_X3={sm['urban']['pred_x3000_frac']*100:4.1f}%", flush=True)

        arm3_keys = list(p3_in[SEEDS[0]].keys())
        per_s = {str(sd): {} for sd in SEEDS}
        for sd in SEEDS:
            for ak in arm3_keys:
                row = {sc: s2b.score_predictions(p3_in[sd][ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
                row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
                row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
                row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(p3_in[sd][ak], scene_packs, cls_to_idx)
                per_s[str(sd)][ak] = row

        for ak in arm3_keys:
            m3s = [per_s[str(sd)][ak]["mean_3scene_top1"] for sd in SEEDS]
            mrs = [per_s[str(sd)][ak]["mean_3scene_macro_recall"] for sd in SEEDS]
            by_sc = {sc: {"mean": round(float(np.mean([per_s[str(sd)][ak][sc]["top1"] for sd in SEEDS])), 6), "sd": round(float(np.std([per_s[str(sd)][ak][sc]["top1"] for sd in SEEDS], ddof=1)), 6)} for sc in ("factory", "urban", "woodland")}
            out["mean_3seed_arms"][ak] = {"mean_3scene_top1": round(float(np.mean(m3s)), 6), "sd_3scene_top1": round(float(np.std(m3s, ddof=1)), 6), "per_seed_mean3": [round(float(x), 6) for x in m3s], "mean_3scene_macro_recall": round(float(np.mean(mrs)), 6), "by_scene": by_sc}
            sc_sm = {sc: {km: round(float(np.mean([per_s[str(sd)][ak]["smallcar_sink"][sc][km] for sd in SEEDS])), 5) for km in ("smallcar_recall", "smallcar_as_largetruck_frac", "pred_x3000_frac", "pred_hawtai_frac")} for sc in ("factory", "urban", "woodland")}
            out["smallcar_sink"][ak] = sc_sm
            print(f"  {ak:36s} | F={by_sc['factory']['mean']*100:5.2f} U={by_sc['urban']['mean']*100:5.2f} W={by_sc['woodland']['mean']*100:5.2f} | Mean3={np.mean(m3s)*100:5.2f}±{np.std(m3s,ddof=1)*100:.2f}% | F_Sm={sc_sm['factory']['smallcar_recall']*100:4.1f} U_Sm={sc_sm['urban']['smallcar_recall']*100:4.1f} U_X3={sc_sm['urban']['pred_x3000_frac']*100:4.1f}%", flush=True)

        def _S(k):
            return [p3_in[sd][k] for sd in SEEDS]

        def _G(k):
            return [pg_in[k] for _ in SEEDS]

        contrasts = [
            # SOLE PRIMARY C1
            ("PRIMARY_C1_Fused_Pass2_minus_Pass1_SameGate", _S("C1_Fused_Pass2_SameGate"), _S("C1_Fused_Pass1_SameGate")),
            ("C1_Fused_Pass2_minus_Rot90CropOnly_SameGate", _S("C1_Fused_Pass2_SameGate"), _S("C1_Fused_Rot90CropOnly_SameGate")),
            ("C1_Fused_Pass2_minus_Rot90Both_SameGate", _S("C1_Fused_Pass2_SameGate"), _S("C1_Fused_Rot90Both_SameGate")),
            ("C1_Solo_Pass2_minus_Pass1", _S("Solo_S5L3_Pass2"), _S("Solo_S5L3_Pass1")),
            ("C1_Solo_Pass2_minus_Rot90CropOnly", _S("Solo_S5L3_Pass2"), _S("Solo_S5L3_Rot90CropOnly")),
            ("C1_EndToEnd_Pass2CertGate_minus_LeanR4", _S("C1_Fused_Pass2_SameGate"), _G("Lean_R4")),
            ("C1_Pass2CertGate_minus_GlobalM1v2", _S("C1_Fused_Pass2_SameGate"), _G("Global_M1v2_Off")),
            # C2: Table III Local M1
            ("C2_Solo_L1_WithM1_minus_NoM1", _S("Solo_L1_WithM1_P1"), _S("Solo_L1_NoM1_P1")),
            ("C2_Solo_L1_WithM1_minus_2chRot90", _S("Solo_L1_WithM1_P1"), _S("Solo_L1_Rot90_P1")),
            # C3: Gate decomposition at fixed Pass-2 crops
            ("C3_CertGate_minus_CalStatic_SameA", _S("C1_Fused_Pass2_SameGate"), _S("C3_CalStatic_SameA_10")),
            ("C3_CertGate_minus_CalStatic_BestA", _S("C1_Fused_Pass2_SameGate"), _S("C3_CalStatic_BestA_08")),
            ("C3_CertGate_minus_RawStatic_08", _S("C1_Fused_Pass2_SameGate"), _S("C3_RawStatic_08")),
            ("C3_Probe_Br1_minus_CertGate_SameABu", _S("C3_Probe_Br1_SameABu"), _S("C1_Fused_Pass2_SameGate")),
            # C4: Debiasing & Falsification (Global AND Fused Same-Gate!)
            ("C4_Global_PairedDebias_minus_Off", _G("Global_M1v2_PairedDebias"), _G("Global_M1v2_Off")),
            ("C4_Global_Paired_minus_ConstSrcMean", _G("Global_M1v2_PairedDebias"), _G("Global_M1v2_ConstSrcDebias")),
            ("C4_Global_Paired_minus_ConstSceneMean", _G("Global_M1v2_PairedDebias"), _G("Global_M1v2_ConstSceneDebias")),
            ("C4_Global_Paired_minus_ShuffledScene", _G("Global_M1v2_PairedDebias"), _G("Global_M1v2_ShuffledSceneDebias")),
            ("C4_Fused_SameGate_PairedDebias_minus_Off", _S("C4_Fused_SameGate_PairedDebias"), _S("C1_Fused_Pass2_SameGate")),
            ("C4_Fused_SameGate_Paired_minus_ConstSrcMean", _S("C4_Fused_SameGate_PairedDebias"), _S("C4_Fused_SameGate_ConstSrcDebias")),
            ("C4_Fused_SameGate_Paired_minus_ConstSceneMean", _S("C4_Fused_SameGate_PairedDebias"), _S("C4_Fused_SameGate_ConstSceneDebias")),
            ("C4_Fused_SameGate_Paired_minus_ShuffledScene", _S("C4_Fused_SameGate_PairedDebias"), _S("C4_Fused_SameGate_ShuffledSceneDebias")),
            # C5: Local specialists & 3-seed ensembles
            ("C5_Solo_V1_minus_S5L3_Pass2", _S("Solo_V1_Pass2"), _S("Solo_S5L3_Pass2")),
            ("C5_Solo_V2Dual_minus_S5L3_Pass2", _S("Solo_V2_Dual_Pass2"), _S("Solo_S5L3_Pass2")),
            ("C5_Fused_V1_NoDebias_minus_S5L3_Pass2", _S("C5_V1_Pass2_NoDebias_OwnCal"), _S("C1_Fused_Pass2_SameGate")),
            ("C5_Fused_V2Dual_WithDebias_minus_S5L3_Pass2", _S("C5_V2_Dual_WithDebias_OwnCal"), _S("C1_Fused_Pass2_SameGate")),
            ("C5_Ens3_S5L3_Pass2_minus_1SeedMean", _G("Ens3_S5L3_Pass2_CertGate"), _S("C1_Fused_Pass2_SameGate")),
            ("C5_Ens3_V1_NoDebias_minus_LeanR4", _G("Ens3_V1_Pass2_NoDebias"), _G("Lean_R4")),
        ]
        print(f"  --- Paired Contrasts ({title}, 2000 Acq-Grouped Bootstrap 95% CI) ---", flush=True)
        for ci, (cname, la, lb) in enumerate(contrasts):
            cr = s3a.paired_3seed_scene_contrast(la, lb, scene_packs, BASE_SEED + 3000 + ci)
            out["contrasts"][cname] = cr
            print(
                f"    {cname:46s}: {cr['mean_3scene_diff']*100:+6.2f}pp [{cr['mean_3scene_ci95_lo']*100:+6.2f},{cr['mean_3scene_ci95_hi']*100:+6.2f}] | "
                f"F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
                flush=True,
            )
        return out

    res77 = evaluate_suite(full_scenes, pg, p3, "PRIMARY ENDPOINT: ALL 77,791 REAL TARGET CHIPS")

    sub12 = {sc: {k: full_scenes[sc][k][subset_12k_idx[sc]] for k in ("lbls", "acqs", "pols", "deps", "cnames")} for sc in ("factory", "urban", "woodland")}
    pg12 = {ak: {sc: pg[ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in pg}
    p312 = {sd: {ak: {sc: p3[sd][ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in p3[sd]} for sd in SEEDS}
    res12 = evaluate_suite(sub12, pg12, p312, "OVERLAPPING SECONDARY: EXACT 12,047 R4 PARITY SUBSET")

    # HH Polarization Secondary Slice
    hh_res = {}
    for ak, is_3s in [
        ("Lean_R4", False), ("Global_M1v2_Off", False),
        ("C1_Fused_Pass1_SameGate", True), ("C1_Fused_Pass2_SameGate", True),
        ("C4_Fused_SameGate_PairedDebias", True), ("Ens3_S5L3_Pass2_CertGate", False), ("Ens3_V1_Pass2_NoDebias", False),
    ]:
        sc_d = {}
        for sc in ("factory", "urban", "woodland"):
            m_hh = np.array(full_scenes[sc]["pols"]) == "HH"
            y_hh = full_scenes[sc]["lbls"][m_hh]
            if is_3s:
                sc_d[sc] = round(float(np.mean([(p3[sd][ak][sc][m_hh] == y_hh).mean() for sd in SEEDS])), 6)
            else:
                sc_d[sc] = round(float((pg[ak][sc][m_hh] == y_hh).mean()), 6)
        sc_d["mean3"] = round(float(np.mean([sc_d[s] for s in ("factory", "urban", "woodland")])), 6)
        hh_res[ak] = sc_d

    # Rescue vs Harm on 77,791 (relative to Global_M1v2_Off)
    rh_77 = {}
    rloc_p2_sc = {sc: cache[sc]["rl_p2"] for sc in ("factory", "urban", "woodland")}
    for ak in ("C1_Fused_Pass1_SameGate", "C1_Fused_Pass2_SameGate", "C3_CalStatic_SameA_10", "C4_Fused_SameGate_PairedDebias", "C5_V1_Pass2_NoDebias_OwnCal"):
        rh_77[ak] = s5.rescue_vs_harm_by_visibility(pg["Global_M1v2_Off"], [p3[sd][ak] for sd in SEEDS], rloc_p2_sc, full_scenes)

    report = {
        "meta": {
            "stage": "Stage 7B — Single One-Shot Frozen Re-Evaluation on Previously Examined EOC_scene Benchmark",
            "script_sha256": script_sha,
            "verified_parent_manifest_sha256": sha1,
            "verified_amendment_manifest_sha256": sha2,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "retrospective_localization_diagnostics_77791": loc_diag,
        "primary_endpoint_full_77791": res77,
        "secondary_subset_12047": res12,
        "secondary_hh_slice_77791": hh_res,
        "rescue_vs_harm_77791": rh_77,
    }
    rep_p = OUT_DIR / "stage7b_oneshot_target_report.json"
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Stage 7B complete -> {rep_p} (SHA={d.sha(rep_p)[:16]}..., {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
