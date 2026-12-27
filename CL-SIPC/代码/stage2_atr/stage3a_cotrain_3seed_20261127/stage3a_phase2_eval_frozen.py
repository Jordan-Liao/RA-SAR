#!/usr/bin/env python3
"""
Stage 3A Phase 2 & Phase 3: Read-Only Unified Frozen Real Target Evaluation & Reporting.

Operates STRICTLY on the 9 already-frozen, SHA-256-verified pure-source checkpoints
recorded in all9_pre_target_freeze_manifest.json (total_target_reads == 0 prior to Phase 2).
ZERO training, ZERO target hyperparameter tuning, ZERO edits to stage3a_cotrain_3seed.py!

Enhancements over inline Phase 2:
  1. Per-scene prediction caching (cache_preds_{scene}.npz) so a host restart never loses
     a completed scene.
  2. Shared pre-block-10 feature reuse for Flat (5 cloud variants) and Ea (2 cloud variants),
     cutting redundant early-stage FLOPs while remaining 100% mathematically identical.
  3. Evaluates BOTH co-trained (Ea_tr) AND plug-and-play (Flat_tr) alignment controls:
       - Flat_tr__Flat_inf, Flat_tr__LG_inf, Flat_tr__Ed_inf, Flat_tr__Ea_inf, Flat_tr__Ea_infer_disp
       - Ed_tr__Ed_inf
       - Ea_tr__Ed_inf, Ea_tr__Ea_inf
       - S0_strong_gap (Stage 2C anchor)
  4. Runs 3,600-chip Layerwise Attention TV (blocks[10..29]), 20-Block vs Pool-Only
     on BOTH Ea_tr and Flat_tr+Ea_inf, and Anti-Shortcut Bg-Graying, plus publication figure!
"""

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

OUT_DIR = Path(__file__).resolve().parent
STAGE2_DIR = OUT_DIR.parent
STAGE2C_DIR = STAGE2_DIR / "stage2c_native_bridge_20261127"
STAGE2D_DIR = STAGE2_DIR / "stage2d_oracle_reversal_gate_20261127"
STAGE2E_DIR = STAGE2_DIR / "stage2e_cloudhead_v2_20261127"
STAGE2F_DIR = STAGE2_DIR / "stage2f_universal_beta_and_target_20261127"
SARATRX_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")
EOC_ROOT = Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene")

for _p in (OUT_DIR, STAGE2F_DIR, STAGE2E_DIR, STAGE2D_DIR, STAGE2C_DIR, STAGE2_DIR, SARATRX_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stage2a1_data as d  # noqa: E402
import stage2a2_train_and_freeze as s2a2  # noqa: E402
import stage2b_oneshot_target_eval as s2b  # noqa: E402
import stage2c_native_bridge as s2c  # noqa: E402
import stage2d_oracle_reversal_gate as s2d  # noqa: E402
import stage2f_universal_beta_and_target as s2f  # noqa: E402
import stage3a_cotrain_3seed as s3a  # noqa: E402

BASE_SEED = s3a.BASE_SEED
SEEDS = s3a.SEEDS
ARM_SPECS = s3a.ARM_SPECS
RAND_SHIFTS = s3a.RAND_SHIFTS
VALID_FULL = s3a.VALID_FULL

EVAL_ARMS = [
    "Flat_tr__Flat_inf",
    "Flat_tr__LG_inf",
    "Flat_tr__Ed_inf",
    "Flat_tr__Ea_inf",
    "Flat_tr__Ea_infer_disp",
    "Ed_tr__Ed_inf",
    "Ea_tr__Ed_inf",
    "Ea_tr__Ea_inf",
]


@torch.no_grad()
def compute_m1_clouds_full_variants(imgs_u8: np.ndarray, m1_bank: dict, device: torch.device, seed: int):
    """Compute M1 cloud variants {'zero', 'LG', 'Ed_rand', 'Ea', 'Ea_infer_disp'} sharing M1_Ea p_tie."""
    N = len(imgs_u8)
    rng = np.random.default_rng(seed)
    rsh = rng.choice(RAND_SHIFTS, size=(N, 2))
    lg_a = ea_a = edr_a = gt_a = None
    for i in range(N):
        lg, ea, edr, gt = s3a.extract_m1_obs_fast(imgs_u8[i], VALID_FULL, int(rsh[i, 0]), int(rsh[i, 1]))
        if lg_a is None:
            lg_a = np.empty((N, *lg.shape), dtype=np.float32)
            ea_a = np.empty((N, *ea.shape), dtype=np.float32)
            edr_a = np.empty((N, *edr.shape), dtype=np.float32)
            gt_a = np.empty((N, *gt.shape), dtype=np.float32)
        lg_a[i], ea_a[i], edr_a[i], gt_a[i] = lg, ea, edr, gt

    norm = m1_bank["norm"]
    x = torch.from_numpy(((lg_a.reshape(-1, lg_a.shape[-1]) - norm["lg"][0]) / norm["lg"][1]).astype(np.float32)).to(device)
    ea_t = torch.from_numpy(((ea_a.reshape(-1, ea_a.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    edr_t = torch.from_numpy(((edr_a.reshape(-1, edr_a.shape[-1]) - norm["ext"][0]) / norm["ext"][1]).astype(np.float32)).to(device)
    a_t = torch.from_numpy(((gt_a.reshape(-1, gt_a.shape[-1]) - norm["gate"][0]) / norm["gate"][1]).astype(np.float32)).to(device)
    z_e, z_a = torch.zeros_like(ea_t), torch.zeros_like(a_t)

    def run_one(m_k: str, e_in: torch.Tensor, g_in: torch.Tensor):
        m = m1_bank["models"][m_k]
        T = m1_bank["meta"][m_k]["temperature"]
        ps = []
        for s in range(0, len(x), 16384):
            e = min(len(x), s + 16384)
            ps.append(torch.softmax(m(x[s:e], e_in[s:e], g_in[s:e]) / T, dim=1).cpu().numpy())
        return np.concatenate(ps, axis=0).reshape(N, 64, 3).astype(np.float32)

    p_ea = run_one("Ea", ea_t, a_t)
    p_edr = run_one("Ed_rand", edr_t, a_t)
    p_lg = run_one("LG", z_e, z_a)
    p_eid = run_one("Ea", edr_t, a_t)
    stie = p_ea[:, :, 2]
    z = np.zeros_like(stie)
    return {
        "zero": np.stack([z, stie], axis=-1).astype(np.float16),
        "LG": np.stack([p_lg[:, :, 1], stie], axis=-1).astype(np.float16),
        "Ed_rand": np.stack([p_edr[:, :, 1], stie], axis=-1).astype(np.float16),
        "Ea": np.stack([p_ea[:, :, 1], stie], axis=-1).astype(np.float16),
        "Ea_infer_disp": np.stack([p_eid[:, :, 1], stie], axis=-1).astype(np.float16),
    }


@torch.no_grad()
def extract_pre10_v3a(model: s3a.SIPCHiViT_v3A, imgs: np.ndarray, device: torch.device, bp_mask_224: torch.Tensor) -> np.ndarray:
    model.eval()
    bb = model.backbone
    N = len(imgs)
    out = np.empty((N, 196, 512), dtype=np.float16)
    for s in range(0, N, 128):
        e = min(N, s + 128)
        x = s2c.prep_batch_x224(imgs[s:e], device, bp_mask_224)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            x = bb.patch_embed(x)
            for blk in bb.blocks[: -bb.num_main_blocks]:
                x = blk(x)
            x = x[..., 0, 0, :]
            if bb.ape:
                x = x + bb.absolute_pos_embed
            x = bb.pos_drop(x)
        out[s:e] = x.half().cpu().numpy()
    return out


@torch.no_grad()
def forward_from_pre10_v3a(
    model: s3a.SIPCHiViT_v3A,
    pre10: np.ndarray,
    cp: np.ndarray,
    device: torch.device,
    pool_only: bool = False,
) -> np.ndarray:
    model.eval()
    bb = model.backbone
    main_start = len(bb.blocks) - bb.num_main_blocks
    N = len(pre10)
    preds = np.empty(N, dtype=np.int64)
    for s in range(0, N, 192):
        e = min(N, s + 192)
        x = torch.from_numpy(pre10[s:e]).to(device, non_blocking=True)
        cp_b = torch.from_numpy(cp[s:e]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            dp_rev, dp_tie = model._centered_cloud(cp_b)
            if pool_only:
                kb = (-model.a_tie_attn * dp_tie).unsqueeze(1).unsqueeze(2)
            else:
                kb = (-model.a_rev_attn * dp_rev - model.a_tie_attn * dp_tie).unsqueeze(1).unsqueeze(2)
            for bi in range(main_start, len(bb.blocks)):
                x = s3a.SIPCHiViT_v3A._forward_block_sdpa(bb.blocks[bi], x, kb)
            log_w = -model.a_rev_pool * dp_rev - model.a_tie_pool * dp_tie
            w = torch.softmax(log_w, dim=1).to(x.dtype)
            h = torch.sum(x * w.unsqueeze(-1), dim=1)
            lg = bb.head(bb.fc_norm(h))
        preds[s:e] = lg.argmax(dim=1).cpu().numpy()
    return preds


def make_stage3a_figure_v2(report: dict, out_path: Path):
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), dpi=180)
    fig.subplots_adjust(wspace=0.28, hspace=0.35, top=0.91, bottom=0.07, left=0.06, right=0.98)
    fig.suptitle(
        "Stage 3A: 3-Seed Full-Depth (20-Block) Co-Training vs Plug-and-Play M1_MLP_v2 Injection (77,791 Target Chips)",
        fontsize=11.6,
        fontweight="bold",
        y=0.965,
    )

    # Panel A: Pure-Source SmallCar -> X3000 Bright-Wall Falsification Sweep
    ax = axes[0, 0]
    ws = report["phase0_smallcar_wall_probe"]
    amps = ws["amps"]
    s1_fl = [ws["frozen_S1"]["Flat"][str(a)]["mean_logit_x3000_minus_true"] for a in amps]
    s1_ea = [ws["frozen_S1"]["M1_Ea"][str(a)]["mean_logit_x3000_minus_true"] for a in amps]
    s3_fl = [ws["stage3a_3seed_mean"]["Flat"][str(a)]["mean_logit_x3000_minus_true"] for a in amps]
    s3_ea = [ws["stage3a_3seed_mean"]["M1_Ea"][str(a)]["mean_logit_x3000_minus_true"] for a in amps]
    ax.plot(amps, s1_fl, "o--", color="#6c757d", lw=1.6, label="Frozen S1 (Flat)")
    ax.plot(amps, s1_ea, "s--", color="#457b9d", lw=1.6, label="Frozen S1 (M1_Ea)")
    ax.plot(amps, s3_fl, "o-", color="#e76f51", lw=2.0, label="Stage 3A 3-Seed (Flat)")
    ax.plot(amps, s3_ea, "D-", color="#1d3557", lw=2.2, label="Stage 3A 3-Seed (M1_Ea)")
    ax.axhline(0.0, color="#222222", ls=":", lw=1.0)
    ax.set_xlabel("Side-Entering Bright Wall Amplitude (× scale)")
    ax.set_ylabel("Mean logit(X3000) − logit(True SmallCar)")
    ax.set_title("A. Pure-Source Falsification: Bright Wall → X3000 Logit Shift")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Pure-Source master_test Panels A / B / C (3-Seed Mean ± SD)
    ax = axes[0, 1]
    ps = report["phase1_source_3seed_summary"]["by_panel"]
    pkeys = ["clean", "panel_a_std", "panel_b_hard_dir", "panel_c_unseen"]
    plbls = ["Clean", "Panel A\n(Mild)", "Panel B\n(Hard Dir)", "Panel C\n(Unseen)"]
    x = np.arange(len(pkeys))
    w = 0.20
    a_specs = [
        ("Flat_tr__Flat_inf", "Flat + Flat", "#6c757d"),
        ("Flat_tr__Ea_inf", "Flat + Ea_inf", "#457b9d"),
        ("Ed_tr__Ed_inf", "Ed_rnd + Ed_rnd", "#e9c46a"),
        ("Ea_tr__Ea_inf", "Ea + Ea (Co-Tr)", "#1d3557"),
    ]
    for j, (ak, albl, col) in enumerate(a_specs):
        vals = [ps[p]["arms"][ak]["mean_top1"] * 100 for p in pkeys]
        sds = [ps[p]["arms"][ak]["sd_top1"] * 100 for p in pkeys]
        ax.bar(x + (j - 1.5) * w, vals, width=w, yerr=sds, capsize=2.2, color=col, label=albl)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Pure-Source master_test Top-1 (%)")
    ax.set_title("B. Pure-Source 3-Seed Mean ± SD (Panel C 100% Unseen)")
    ax.legend(loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Full 77,791 Real Target Paired 3-Seed Contrasts (Acq-Grouped 95% CI)
    ax = axes[1, 0]
    tc = report["phase2_target_full_77791"]["contrasts_3seed"]
    c_list = [
        ("Ea_minus_FlatTrainEaInf", "Co-Train Net:\n(Ea+Ea) − (Flat+Ea)"),
        ("FlatTrainEaInf_minus_Flat", "Plug-and-Play SIPC:\n(Flat+Ea) − (Flat+Flat)"),
        ("FlatTrainEaInf_minus_FlatTrainEdInf", "Plug-and-Play Align:\n(Flat+Ea) − (Flat+Ed)"),
        ("FlatTrainEaInf_minus_FlatTrainLG", "Plug-and-Play vs LG:\n(Flat+Ea) − (Flat+LG)"),
        ("Ea_minus_Flat", "Co-Trained SIPC:\n(Ea+Ea) − (Flat+Flat)"),
        ("Ea_minus_EdRand", "Co-Trained Align:\n(Ea+Ea) − (Ed+Ed)"),
        ("Ea_minus_EaTrainEdInf", "Co-Trained Swap:\n(Ea+Ea) − (Ea+Ed)"),
        ("FlatTrainEaInf_minus_S0", "Best vs Stage 2C S0:\n(Flat+Ea) − S0_GAP"),
        ("Ea_minus_S0", "Co-Tr vs Stage 2C S0:\n(Ea+Ea) − S0_GAP"),
    ]
    yc = np.arange(len(c_list))
    diffs = [tc[k]["mean_3scene_diff"] * 100 for k, _ in c_list]
    el = [(tc[k]["mean_3scene_diff"] - tc[k]["mean_3scene_ci95_lo"]) * 100 for k, _ in c_list]
    eh = [(tc[k]["mean_3scene_ci95_hi"] - tc[k]["mean_3scene_diff"]) * 100 for k, _ in c_list]
    cols = ["#2a9d8f" if tc[k]["mean_3scene_ci95_lo"] > 0 else ("#e63946" if tc[k]["mean_3scene_ci95_hi"] < 0 else "#457b9d") for k, _ in c_list]
    ax.axvline(0.0, color="#222222", ls="--", lw=1.0)
    ax.errorbar(diffs, yc, xerr=[el, eh], fmt="o", color="#111111", ecolor="#444444", elinewidth=1.3, capsize=2.8, zorder=5)
    ax.scatter(diffs, yc, c=cols, s=38, zorder=6)
    for yi, (k, _) in enumerate(c_list):
        dval = diffs[yi]
        ax.text(tc[k]["mean_3scene_ci95_hi"] * 100 + 0.08, yi, f"{dval:+.2f}pp", va="center", fontsize=7.2, fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in c_list], fontsize=7.1)
    ax.invert_yaxis()
    ax.set_xlabel("3-Seed Mean 3-Scene ΔTop-1 (pp, Acq-Grouped 95% CI)")
    ax.set_title("C. Full 77,791 Real Target Paired Contrasts (3 Seeds)")
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Layerwise Attention TV Across blocks[10..29] on Real Target Scenes
    ax = axes[1, 1]
    ltv = report["phase2_layerwise_attn_tv_target"]
    blocks = np.arange(10, 30)
    for sc, col, lbl in [("factory", "#457b9d", "Factory"), ("urban", "#e76f51", "Urban"), ("woodland", "#2a9d8f", "Woodland")]:
        arr = ltv[sc]["mean_3seed_by_block_10_to_29"]
        ptv = ltv[sc]["mean_3seed_pool_tv"]
        ax.plot(blocks, np.array(arr) * 100, marker="o", ms=3.8, lw=1.8, color=col, label=f"{lbl} Attn TV (Pool TV={ptv*100:.1f}%)")
    ax.set_xticks(np.arange(10, 30, 2))
    ax.set_xlabel("Global Transformer Block Index (blocks[10..29])")
    ax.set_ylabel("Mean Attention-Weight TV Displacement (%)")
    ax.set_title("D. Real-Target Layerwise Attention TV vs Final-Pooling TV")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Stage 3A figure -> {out_path}", flush=True)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    eval_script_sha = d.sha(Path(__file__).resolve())
    train_script_sha = d.sha(OUT_DIR / "stage3a_cotrain_3seed.py")
    cfg_path = OUT_DIR / "phase0_locked_config.json"
    all9_path = OUT_DIR / "all9_pre_target_freeze_manifest.json"
    locked_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    all9_man = json.loads(all9_path.read_text(encoding="utf-8"))
    assert all9_man["source_access_pre_target"]["total_target_reads"] == 0

    seed_manifests = [json.loads((OUT_DIR / f"seed{sd}_frozen_manifest.json").read_text(encoding="utf-8")) for sd in SEEDS]

    # Verify ALL 9 frozen checkpoint SHA-256 hashes strictly!
    for m in seed_manifests:
        sd = m["seed"]
        for aname, _ in ARM_SPECS:
            p = OUT_DIR / f"seed{sd}_{aname}.pt"
            h = d.sha(p)
            assert h == m["checkpoint_hashes"][aname] == all9_man["all9_checkpoint_hashes"][str(sd)][aname], f"Hash mismatch {p}"
    print("=" * 78)
    print("STAGE 3A PHASE 2/3: VERIFIED ALL 9 FROZEN CHECKPOINTS (pre_target target_reads == 0)")
    print(f"Device: {torch.cuda.get_device_name(0)} | train_sha={train_script_sha[:12]} eval_sha={eval_script_sha[:12]}")
    print("=" * 78, flush=True)

    a_rev_attn_star = float(locked_cfg["locked_scalars"]["a_rev_attn"])
    a_rev_pool_star = float(locked_cfg["locked_scalars"]["a_rev_pool"])
    a_tie_attn = float(locked_cfg["locked_scalars"]["a_tie_attn"])
    a_tie_pool = float(locked_cfg["locked_scalars"]["a_tie_pool"])

    ms = d.base.build_master_split(np.random.default_rng(BASE_SEED))
    cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
    cls_to_idx = {c: i for i, c in enumerate(cls_names)}
    m1_bank = s2f.load_frozen_m1_bank(STAGE2E_DIR / "M1_MLP_v2", device)
    W_proj = s2a2.build_cell_to_token_projection()
    base_bb = s2a2.build_base_saratrx_hivit()
    bp_mask_224 = s2c.make_bp_mask_224(device, 0.02, 0.30)

    # Reconstruct Phase 0A frozen S1 SmallCar wall-sweep JSON (20s, pure source master_test ONLY!)
    wall_p = OUT_DIR / "phase0_smallcar_wall_probe.json"
    if wall_p.exists():
        wall_probe_res = json.loads(wall_p.read_text(encoding="utf-8"))
        print("Loaded cached phase0_smallcar_wall_probe.json", flush=True)
    else:
        print("\nRecomputing Phase 0A frozen S1 SmallCar bright-wall probe (pure source master_test only)...", flush=True)
        tif_by_k = {(r["cls"], r["scene"], r["band"], r["dep"], r["az"], r["pol"]): r for r in ms["tif_records"]}
        test_keys = [k for k in ms["one_to_one_keys"] if k[1:] in ms["test_acqs"]]
        sm_set = set(s2b.SMALL_CAR_ZERO_GROUP)
        sel_keys = [k for k in test_keys if k[0] in sm_set]
        n_k = len(sel_keys)
        tifs = np.empty((n_k, 4, 128, 128), dtype=np.uint8)
        boxes, lbls_k = [], np.empty(n_k, dtype=np.int64)
        for i, k in enumerate(sel_keys):
            lbls_k[i] = cls_to_idx[k[0]]
            for pi, pol in enumerate(d.POL):
                tr = tif_by_k[k + (pol,)]
                tifs[i, pi] = d.base.load_tif_u8(tr["xml_path"])
                if pi == 0:
                    boxes.append(tr["box"])
        sm_test_pack = {"keys": sel_keys, "tifs": tifs, "boxes": boxes, "lbls": lbls_k}
        wall_sweep = s3a.build_smallcar_wall_sweep_pack(sm_test_pack, cls_names, m1_bank, device)
        ck_s1 = torch.load(STAGE2C_DIR / "S1_strong_sipc_ea.pt", map_location=device, weights_only=False)
        m_s1_ref = s2c.SIPCHiViT_v2C(base_bb, use_cloud=True, W_proj=W_proj).to(device)
        m_s1_ref.load_state_dict(ck_s1["state_dict"])
        m_s1_ref.eval()
        wall_probe_res = {
            "n_smallcar_chips": wall_sweep["n_chips"],
            "amps": wall_sweep["amps"],
            "cloud_p_rev_by_amp": {
                str(a): {"mean_p_rev_vehicle": wall_sweep["packs"][a]["mean_p_rev_vehicle"], "mean_p_rev_wall": wall_sweep["packs"][a]["mean_p_rev_wall"]}
                for a in wall_sweep["amps"]
            },
            "frozen_S1": {"Flat": {}, "M1_Ea": {}},
            "stage3a_3seed_mean": {"Flat": {}, "M1_Ea": {}},
            "stage3a_per_seed": {str(m["seed"]): m["pure_source_smallcar_wall_sweep"] for m in seed_manifests},
        }
        for amp in wall_sweep["amps"]:
            pk = wall_sweep["packs"][amp]
            p24, _ = s2d.extract_pre24_and_final_tokens(m_s1_ref, pk["imgs"], device, bp_mask_224)
            stie = pk["clouds"]["Ea"][:, :, 1].astype(np.float32)
            lg_fl, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m_s1_ref, p24, np.zeros_like(stie), stie, 0.0, True, device)
            lg_ea, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m_s1_ref, p24, pk["clouds"]["Ea"][:, :, 0].astype(np.float32), stie, 4.0, True, device)
            wall_probe_res["frozen_S1"]["Flat"][str(amp)] = s3a.score_wall_sweep_logits(lg_fl, wall_sweep["lbls"], cls_to_idx)
            wall_probe_res["frozen_S1"]["M1_Ea"][str(amp)] = s3a.score_wall_sweep_logits(lg_ea, wall_sweep["lbls"], cls_to_idx)
            del p24
        for ak in ("Flat", "M1_Ea"):
            for amp in wall_sweep["amps"]:
                sa = str(amp)
                km_list = ("smallcar_top1", "pred_large_truck_frac", "pred_x3000_frac", "mean_logit_x3000_minus_true", "mean_logit_max_largetruck_minus_true")
                wall_probe_res["stage3a_3seed_mean"][ak][sa] = {
                    km: round(float(np.mean([m["pure_source_smallcar_wall_sweep"][ak][sa][km] for m in seed_manifests])), 5)
                    for km in km_list
                }
        del m_s1_ref, wall_sweep, sm_test_pack
        torch.cuda.empty_cache()
        assert d.base.AUDIT.target_reads == 0
        d.save_json(wall_p, wall_probe_res)
        print(f"Saved {wall_p} (target_reads=0)", flush=True)

    # Load all 3 real target scenes (77,791 chips)
    print("\nLoading full 77,791-chip EOC_scene target benchmark...", flush=True)
    full_scenes = {
        "factory": s2b.load_full_scene(EOC_ROOT / "test_factory", cls_to_idx, "factory"),
        "urban": s2b.load_full_scene(EOC_ROOT / "test_urban", cls_to_idx, "urban"),
        "woodland": s2b.load_full_scene(EOC_ROOT / "test_woodland", cls_to_idx, "woodland"),
    }

    # Exact Stage 2C 12,047-chip parity subset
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

    # Load frozen S0 anchor + 9 frozen Stage 3A models on CPU
    ck_s0 = torch.load(STAGE2C_DIR / "S0_strong_gap.pt", map_location="cpu", weights_only=False)
    m_s0 = s2c.SIPCHiViT_v2C(base_bb, use_cloud=False, W_proj=W_proj)
    m_s0.load_state_dict(ck_s0["state_dict"])
    m_s0.eval()
    sha_s0 = d.sha(STAGE2C_DIR / "S0_strong_gap.pt")

    models_9 = {}
    for sd in SEEDS:
        models_9[sd] = {}
        for aname, _ in ARM_SPECS:
            ck = torch.load(OUT_DIR / f"seed{sd}_{aname}.pt", map_location="cpu", weights_only=False)
            m = s3a.SIPCHiViT_v3A(
                base_bb, W_proj,
                a_rev_attn=a_rev_attn_star,
                a_tie_attn=a_tie_attn,
                a_rev_pool=a_rev_pool_star,
                a_tie_pool=a_tie_pool,
                attn_start_block=10,
            )
            m.load_state_dict(ck["state_dict"])
            m.eval()
            models_9[sd][aname] = m

    preds_s0 = {}
    preds_3a = {sd: {ak: {} for ak in EVAL_ARMS} for sd in SEEDS}
    CHUNK = 4096

    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        cache_p = OUT_DIR / f"cache_preds_{sc}.npz"
        pack = full_scenes[sc]
        N = len(pack["lbls"])
        if cache_p.exists():
            z = np.load(cache_p)
            preds_s0[sc] = z["S0_strong_gap"]
            for sd in SEEDS:
                for ak in EVAL_ARMS:
                    preds_3a[sd][ak][sc] = z[f"s{sd}_{ak}"]
            print(f"  [CACHE HIT] Loaded {cache_p.name} ({N} chips)", flush=True)
            continue

        t_sc = time.time()
        preds_s0[sc] = np.empty(N, dtype=np.int64)
        for sd in SEEDS:
            for ak in EVAL_ARMS:
                preds_3a[sd][ak][sc] = np.empty(N, dtype=np.int64)

        for s in range(0, N, CHUNK):
            e = min(N, s + CHUNK)
            imgs_c = pack["imgs"][s:e]
            lbls_c = pack["lbls"][s:e]
            cl_c = compute_m1_clouds_full_variants(imgs_c, m1_bank, device, seed=BASE_SEED + 88000 + sc_i * 100 + (s // CHUNK))

            m_s0.to(device)
            _, preds_s0[sc][s:e] = s2c.eval_v2c(m_s0, imgs_c, lbls_c, None, device, bp_mask_224)
            m_s0.cpu()

            for sd in SEEDS:
                # Flat model: extract pre10 ONCE, score 5 cloud variants!
                mf = models_9[sd]["Flat"].to(device)
                p10_f = extract_pre10_v3a(mf, imgs_c, device, bp_mask_224)
                preds_3a[sd]["Flat_tr__Flat_inf"][sc][s:e] = forward_from_pre10_v3a(mf, p10_f, cl_c["zero"], device)
                preds_3a[sd]["Flat_tr__LG_inf"][sc][s:e] = forward_from_pre10_v3a(mf, p10_f, cl_c["LG"], device)
                preds_3a[sd]["Flat_tr__Ed_inf"][sc][s:e] = forward_from_pre10_v3a(mf, p10_f, cl_c["Ed_rand"], device)
                preds_3a[sd]["Flat_tr__Ea_inf"][sc][s:e] = forward_from_pre10_v3a(mf, p10_f, cl_c["Ea"], device)
                preds_3a[sd]["Flat_tr__Ea_infer_disp"][sc][s:e] = forward_from_pre10_v3a(mf, p10_f, cl_c["Ea_infer_disp"], device)
                del p10_f
                mf.cpu()

                # Ed_rand model
                md = models_9[sd]["M1_Ed_rand"].to(device)
                preds_3a[sd]["Ed_tr__Ed_inf"][sc][s:e] = s3a.eval_v3a_logits(md, imgs_c, cl_c["Ed_rand"], device, bp_mask_224).argmax(1)
                md.cpu()

                # Ea model: extract pre10 ONCE, score Ed_rand and Ea!
                me = models_9[sd]["M1_Ea"].to(device)
                p10_e = extract_pre10_v3a(me, imgs_c, device, bp_mask_224)
                preds_3a[sd]["Ea_tr__Ed_inf"][sc][s:e] = forward_from_pre10_v3a(me, p10_e, cl_c["Ed_rand"], device)
                preds_3a[sd]["Ea_tr__Ea_inf"][sc][s:e] = forward_from_pre10_v3a(me, p10_e, cl_c["Ea"], device)
                del p10_e
                me.cpu()
            torch.cuda.empty_cache()

        # Save scene cache atomically
        save_dict = {"S0_strong_gap": preds_s0[sc]}
        for sd in SEEDS:
            for ak in EVAL_ARMS:
                save_dict[f"s{sd}_{ak}"] = preds_3a[sd][ak][sc]
        np.savez_compressed(cache_p, **save_dict)
        print(
            f"  Evaluated & cached FULL {sc:8s} ({N:5d} chips, {time.time()-t_sc:.1f}s) | "
            f"S0={(preds_s0[sc]==pack['lbls']).mean()*100:.2f}% | "
            f"Flat={np.mean([(preds_3a[sd]['Flat_tr__Flat_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% "
            f"Flat+Ed={np.mean([(preds_3a[sd]['Flat_tr__Ed_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% "
            f"Flat+Ea={np.mean([(preds_3a[sd]['Flat_tr__Ea_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% | "
            f"Ed={np.mean([(preds_3a[sd]['Ed_tr__Ed_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}% "
            f"Ea={np.mean([(preds_3a[sd]['Ea_tr__Ea_inf'][sc]==pack['lbls']).mean() for sd in SEEDS])*100:.2f}%",
            flush=True,
        )

    # Score full 77,791 & exact 12,047 suites
    def score_suite(scene_packs: dict, p_s0: dict, p_3a: dict, title: str):
        print(f"\n--- {title} ---", flush=True)
        res = {"S0_strong_gap": {}, "per_seed": {}, "mean_3seed_arms": {}, "contrasts_3seed": {}, "smallcar_sink_3seed": {}}
        s0_row = {sc: s2b.score_predictions(p_s0[sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
        s0_row["mean_3scene_top1"] = round(float(np.mean([s0_row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
        s0_row["mean_3scene_macro_recall"] = round(float(np.mean([s0_row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
        s0_row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(p_s0, scene_packs, cls_to_idx)
        res["S0_strong_gap"] = s0_row
        print(
            f"  {'S0_strong_gap':24s} | F={s0_row['factory']['top1']*100:5.2f}% U={s0_row['urban']['top1']*100:5.2f}% "
            f"W={s0_row['woodland']['top1']*100:5.2f}% | Mean3={s0_row['mean_3scene_top1']*100:5.2f}% | "
            f"SmCar={s0_row['smallcar_sink']['mean_3scene_smallcar_recall']*100:4.2f}% U_X3={s0_row['smallcar_sink']['urban']['pred_x3000_frac']*100:4.1f}%",
            flush=True,
        )

        for sd in SEEDS:
            res["per_seed"][str(sd)] = {}
            for ak in EVAL_ARMS:
                row = {sc: s2b.score_predictions(p_3a[sd][ak][sc], scene_packs[sc]) for sc in ("factory", "urban", "woodland")}
                row["mean_3scene_top1"] = round(float(np.mean([row[s]["top1"] for s in ("factory", "urban", "woodland")])), 6)
                row["mean_3scene_macro_recall"] = round(float(np.mean([row[s]["macro_recall"] for s in ("factory", "urban", "woodland")])), 6)
                row["smallcar_sink"] = s3a.smallcar_and_sink_diagnostics(p_3a[sd][ak], scene_packs, cls_to_idx)
                res["per_seed"][str(sd)][ak] = row

        for ak in EVAL_ARMS:
            m3s = [res["per_seed"][str(sd)][ak]["mean_3scene_top1"] for sd in SEEDS]
            mrs = [res["per_seed"][str(sd)][ak]["mean_3scene_macro_recall"] for sd in SEEDS]
            by_sc = {}
            for sc in ("factory", "urban", "woodland"):
                vs = [res["per_seed"][str(sd)][ak][sc]["top1"] for sd in SEEDS]
                by_sc[sc] = {"mean": round(float(np.mean(vs)), 6), "sd": round(float(np.std(vs, ddof=1)), 6), "per_seed": [round(float(x), 6) for x in vs]}
            res["mean_3seed_arms"][ak] = {
                "mean_3scene_top1": round(float(np.mean(m3s)), 6),
                "sd_3scene_top1": round(float(np.std(m3s, ddof=1)), 6),
                "per_seed_mean3": [round(float(x), 6) for x in m3s],
                "mean_3scene_macro_recall": round(float(np.mean(mrs)), 6),
                "by_scene": by_sc,
            }
            sc_sm = {}
            for sc in ("factory", "urban", "woodland"):
                sc_sm[sc] = {
                    km: round(float(np.mean([res["per_seed"][str(sd)][ak]["smallcar_sink"][sc][km] for sd in SEEDS])), 5)
                    for km in ("smallcar_recall", "smallcar_as_largetruck_frac", "pred_x3000_frac", "pred_hawtai_frac")
                }
            sc_sm["mean_3scene_smallcar_recall"] = round(float(np.mean([sc_sm[s]["smallcar_recall"] for s in ("factory", "urban", "woodland")])), 5)
            res["smallcar_sink_3seed"][ak] = sc_sm
            print(
                f"  {ak:24s} | F={by_sc['factory']['mean']*100:5.2f}±{by_sc['factory']['sd']*100:.2f} "
                f"U={by_sc['urban']['mean']*100:5.2f}±{by_sc['urban']['sd']*100:.2f} "
                f"W={by_sc['woodland']['mean']*100:5.2f}±{by_sc['woodland']['sd']*100:.2f} | "
                f"Mean3={res['mean_3seed_arms'][ak]['mean_3scene_top1']*100:5.2f}±{res['mean_3seed_arms'][ak]['sd_3scene_top1']*100:.2f}% | "
                f"SmCar={sc_sm['mean_3scene_smallcar_recall']*100:4.2f}% U_X3={sc_sm['urban']['pred_x3000_frac']*100:4.1f}%",
                flush=True,
            )

        ctr_specs = [
            ("Ea_minus_FlatTrainEaInf", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__Ea_inf"] for sd in SEEDS]),
            ("FlatTrainEaInf_minus_Flat", [p_3a[sd]["Flat_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__Flat_inf"] for sd in SEEDS]),
            ("FlatTrainEaInf_minus_FlatTrainEdInf", [p_3a[sd]["Flat_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__Ed_inf"] for sd in SEEDS]),
            ("FlatTrainEaInf_minus_FlatTrainLG", [p_3a[sd]["Flat_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__LG_inf"] for sd in SEEDS]),
            ("FlatTrainEaInf_minus_FlatTrainInferDisp", [p_3a[sd]["Flat_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__Ea_infer_disp"] for sd in SEEDS]),
            ("Ea_minus_Flat", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Flat_tr__Flat_inf"] for sd in SEEDS]),
            ("Ea_minus_EdRand", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Ed_tr__Ed_inf"] for sd in SEEDS]),
            ("Ea_minus_EaTrainEdInf", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_3a[sd]["Ea_tr__Ed_inf"] for sd in SEEDS]),
            ("FlatTrainEaInf_minus_S0", [p_3a[sd]["Flat_tr__Ea_inf"] for sd in SEEDS], [p_s0 for _ in SEEDS]),
            ("Ea_minus_S0", [p_3a[sd]["Ea_tr__Ea_inf"] for sd in SEEDS], [p_s0 for _ in SEEDS]),
            ("Flat_minus_S0", [p_3a[sd]["Flat_tr__Flat_inf"] for sd in SEEDS], [p_s0 for _ in SEEDS]),
        ]
        print(f"\n  3-Seed Paired Contrasts ({title}, Acq-Grouped 95% CI):", flush=True)
        for ci, (cn, la, lb) in enumerate(ctr_specs):
            cr = s3a.paired_3seed_scene_contrast(la, lb, scene_packs, BASE_SEED + 700 + ci)
            res["contrasts_3seed"][cn] = cr
            ps_str = ", ".join(f"{x*100:+.2f}" for x in cr["per_seed_mean3_diffs"])
            print(
                f"    {cn:40s}: {cr['mean_3scene_diff']*100:+6.2f}pp [{cr['mean_3scene_ci95_lo']*100:+6.2f}, {cr['mean_3scene_ci95_hi']*100:+6.2f}] "
                f"(seeds: {ps_str}) | F={cr['by_scene']['factory']['diff']*100:+5.2f} U={cr['by_scene']['urban']['diff']*100:+5.2f} W={cr['by_scene']['woodland']['diff']*100:+5.2f}",
                flush=True,
            )
        return res

    res_full_77k = score_suite(full_scenes, preds_s0, preds_3a, "FULL 77,791 REAL TARGET CHIPS (3-Seed Frozen Re-Eval)")

    sub12_scenes = {sc: {k: full_scenes[sc][k][subset_12k_idx[sc]] for k in ("lbls", "acqs", "pols", "deps", "cnames")} for sc in ("factory", "urban", "woodland")}
    p_s0_12 = {sc: preds_s0[sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")}
    p_3a_12 = {sd: {ak: {sc: preds_3a[sd][ak][sc][subset_12k_idx[sc]] for sc in ("factory", "urban", "woodland")} for ak in EVAL_ARMS} for sd in SEEDS}
    res_sub_12k = score_suite(sub12_scenes, p_s0_12, p_3a_12, "EXACT STAGE 2C 12,047-CHIP SUBSET (3-Seed Frozen Re-Eval)")

    # Phase 2B: 3,600-Chip Diagnostics (Layerwise Attn TV, 20-Block vs Pool-Only on BOTH Flat+Ea & Ea+Ea, Bg-Graying)
    print("\n--- Real-Target Diagnostics on 3,600 Chips (Layerwise Attn TV, 20-Blk vs PoolOnly, Bg-Graying) ---", flush=True)
    sub36 = {sc: s2b.stratified_subset_indices(full_scenes[sc], 1200, BASE_SEED + 900 + i) for i, sc in enumerate(("factory", "urban", "woodland"))}
    ltv_target = {}
    pool_vs_20_target = {}
    bg_gray_res = {
        "Flat_tr__Flat_inf": {"full": [], "box": [], "bg": []},
        "Flat_tr__Ea_inf": {"full": [], "box": [], "bg": []},
        "Ea_tr__Ea_inf": {"full": [], "box": [], "bg": []},
    }

    for sc_i, sc in enumerate(("factory", "urban", "woodland")):
        idx = sub36[sc]
        imgs_s = full_scenes[sc]["imgs"][idx]
        boxes_s = full_scenes[sc]["boxes"][idx]
        lbls_s = full_scenes[sc]["lbls"][idx]
        cl_full = s3a.compute_m1_clouds_for_u8(imgs_s, m1_bank, device, seed=BASE_SEED + 9500 + sc_i)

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
        cl_bo = s3a.compute_m1_clouds_for_u8(bo, m1_bank, device, seed=BASE_SEED + 9600 + sc_i)
        cl_bg = s3a.compute_m1_clouds_for_u8(bg, m1_bank, device, seed=BASE_SEED + 9700 + sc_i)

        tv_ea_sd, tv_fl_sd = [], []
        ea_20_sd, ea_po_sd, fl_20_sd, fl_po_sd = [], [], [], []
        fl_f, fl_bo, fl_bg = [], [], []
        fle_f, fle_bo, fle_bg = [], [], []
        ea_f, ea_bo, ea_bg = [], [], []

        for sd in SEEDS:
            mf = models_9[sd]["Flat"].to(device)
            tv_fl_sd.append(s3a.measure_layerwise_attn_and_pool_tv(mf, imgs_s, cl_full["Ea"], device, bp_mask_224, max_n=600))
            fl_20_sd.append(float((preds_3a[sd]["Flat_tr__Ea_inf"][sc][idx] == lbls_s).mean()))
            fl_po_sd.append(float((s3a.eval_v3a_logits(mf, imgs_s, cl_full["Ea"], device, bp_mask_224, True).argmax(1) == lbls_s).mean()))
            fl_f.append(float((preds_3a[sd]["Flat_tr__Flat_inf"][sc][idx] == lbls_s).mean()))
            fl_bo.append(float((s3a.eval_v3a_logits(mf, bo, cl_bo["zero"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            fl_bg.append(float((s3a.eval_v3a_logits(mf, bg, cl_bg["zero"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            fle_f.append(float((preds_3a[sd]["Flat_tr__Ea_inf"][sc][idx] == lbls_s).mean()))
            fle_bo.append(float((s3a.eval_v3a_logits(mf, bo, cl_bo["Ea"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            fle_bg.append(float((s3a.eval_v3a_logits(mf, bg, cl_bg["Ea"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            mf.cpu()

            me = models_9[sd]["M1_Ea"].to(device)
            tv_ea_sd.append(s3a.measure_layerwise_attn_and_pool_tv(me, imgs_s, cl_full["Ea"], device, bp_mask_224, max_n=600))
            ea_20_sd.append(float((preds_3a[sd]["Ea_tr__Ea_inf"][sc][idx] == lbls_s).mean()))
            ea_po_sd.append(float((s3a.eval_v3a_logits(me, imgs_s, cl_full["Ea"], device, bp_mask_224, True).argmax(1) == lbls_s).mean()))
            ea_f.append(float((preds_3a[sd]["Ea_tr__Ea_inf"][sc][idx] == lbls_s).mean()))
            ea_bo.append(float((s3a.eval_v3a_logits(me, bo, cl_bo["Ea"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            ea_bg.append(float((s3a.eval_v3a_logits(me, bg, cl_bg["Ea"], device, bp_mask_224, False).argmax(1) == lbls_s).mean()))
            me.cpu()
        torch.cuda.empty_cache()

        bg_gray_res["Flat_tr__Flat_inf"]["full"].append(float(np.mean(fl_f)))
        bg_gray_res["Flat_tr__Flat_inf"]["box"].append(float(np.mean(fl_bo)))
        bg_gray_res["Flat_tr__Flat_inf"]["bg"].append(float(np.mean(fl_bg)))
        bg_gray_res["Flat_tr__Ea_inf"]["full"].append(float(np.mean(fle_f)))
        bg_gray_res["Flat_tr__Ea_inf"]["box"].append(float(np.mean(fle_bo)))
        bg_gray_res["Flat_tr__Ea_inf"]["bg"].append(float(np.mean(fle_bg)))
        bg_gray_res["Ea_tr__Ea_inf"]["full"].append(float(np.mean(ea_f)))
        bg_gray_res["Ea_tr__Ea_inf"]["box"].append(float(np.mean(ea_bo)))
        bg_gray_res["Ea_tr__Ea_inf"]["bg"].append(float(np.mean(ea_bg)))

        ltv_target[sc] = {
            "mean_3seed_pool_tv": round(float(np.mean([t["pool_tv"] for t in tv_ea_sd])), 5),
            "mean_3seed_attn_tv_all20": round(float(np.mean([t["attn_tv_mean_all20"] for t in tv_ea_sd])), 5),
            "mean_3seed_by_block_10_to_29": [round(float(np.mean([t["attn_tv_by_block_10_to_29"][bi] for t in tv_ea_sd])), 5) for bi in range(20)],
            "flat_tr_ea_inf_attn_tv_all20": round(float(np.mean([t["attn_tv_mean_all20"] for t in tv_fl_sd])), 5),
        }
        pool_vs_20_target[sc] = {
            "ea_tr_20block_top1": round(float(np.mean(ea_20_sd)), 6),
            "ea_tr_pool_only_top1": round(float(np.mean(ea_po_sd)), 6),
            "ea_tr_diff_20block_minus_pool_only": round(float(np.mean(ea_20_sd) - np.mean(ea_po_sd)), 6),
            "flat_tr_ea_20block_top1": round(float(np.mean(fl_20_sd)), 6),
            "flat_tr_ea_pool_only_top1": round(float(np.mean(fl_po_sd)), 6),
            "flat_tr_ea_diff_20block_minus_pool_only": round(float(np.mean(fl_20_sd) - np.mean(fl_po_sd)), 6),
        }
        print(
            f"  [{sc:8s}] AttnTV={ltv_target[sc]['mean_3seed_attn_tv_all20']*100:.2f}% PoolTV={ltv_target[sc]['mean_3seed_pool_tv']*100:.2f}% | "
            f"Ea_tr 20vPool={pool_vs_20_target[sc]['ea_tr_diff_20block_minus_pool_only']*100:+.2f}pp | "
            f"Flat+Ea 20vPool={pool_vs_20_target[sc]['flat_tr_ea_diff_20block_minus_pool_only']*100:+.2f}pp",
            flush=True,
        )

    bg_gray_summary = {
        ak: {
            "full_mean_3scene": round(float(np.mean(d_g["full"])), 6),
            "box_only_mean_3scene": round(float(np.mean(d_g["box"])), 6),
            "bg_only_mean_3scene": round(float(np.mean(d_g["bg"])), 6),
        }
        for ak, d_g in bg_gray_res.items()
    }
    for ak, d_g in bg_gray_summary.items():
        print(f"  [Bg-Gray 3-Seed] {ak:18s}: Full={d_g['full_mean_3scene']*100:.2f}% | Box-Only={d_g['box_only_mean_3scene']*100:.2f}% | Bg-Only={d_g['bg_only_mean_3scene']*100:.2f}%", flush=True)

    report = {
        "meta": {
            "stage": "Stage 3A — 3-Seed Controlled Full-Depth (20-Block) Co-Training vs Plug-and-Play M1_MLP_v2 Injection",
            "evaluation_status_label": "Frozen Re-Evaluation on Previously Evaluated EOC_scene Target Benchmark (all 9 checkpoints frozen at target_reads==0; zero unseen target acquisitions remain; zero target training or tuning)",
            "train_script_path": str(OUT_DIR / "stage3a_cotrain_3seed.py"),
            "train_script_sha256": train_script_sha,
            "eval_script_path": str(Path(__file__).resolve()),
            "eval_script_sha256": eval_script_sha,
            "phase0_locked_config_sha256": d.sha(cfg_path),
            "all9_pre_target_freeze_manifest_sha256": d.sha(all9_path),
            "s0_anchor_sha256": sha_s0,
            "seeds": SEEDS,
            "epochs": s3a.EPOCHS,
            "locked_scalars": locked_cfg["locked_scalars"],
            "source_access_pre_target": all9_man["source_access_pre_target"],
            "phase2_elapsed_seconds": round(time.time() - t0, 2),
        },
        "phase0_smallcar_wall_probe": wall_probe_res,
        "phase0_locked_config": locked_cfg,
        "phase1_source_3seed_summary": all9_man["pure_source_3seed_summary"],
        "phase1_per_seed_manifests": {
            str(m["seed"]): {
                "checkpoint_hashes": m["checkpoint_hashes"],
                "training_summary": m["training_summary"],
                "pure_source_master_test": m["pure_source_master_test"],
            }
            for m in seed_manifests
        },
        "phase2_target_full_77791": res_full_77k,
        "phase2_target_subset_12047": res_sub_12k,
        "phase2_layerwise_attn_tv_target": ltv_target,
        "phase2_20block_vs_pool_only_target_3600": pool_vs_20_target,
        "phase2_anti_shortcut_bg_graying_3600": bg_gray_summary,
    }

    rep_p = OUT_DIR / "stage3a_cotrain_3seed_report.json"
    d.save_json(rep_p, report)
    fig_p = OUT_DIR / "fig_stage3a_cotrain_3seed.png"
    make_stage3a_figure_v2(report, fig_p)

    print("\n" + "=" * 78)
    print(f"STAGE 3A PHASE 2/3 COMPLETE in {(time.time()-t0)/60:.1f} min! Report -> {rep_p}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
