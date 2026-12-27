#!/usr/bin/env python3
"""Read-only SmallCar confusion & per-class recall forensic audit on frozen S1 + M1_MLP_v2."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
STAGE2_DIR = OUT_DIR.parent
for p in [OUT_DIR, STAGE2_DIR / "stage2e_cloudhead_v2_20261127", STAGE2_DIR / "stage2d_oracle_reversal_gate_20261127", STAGE2_DIR / "stage2c_native_bridge_20261127", STAGE2_DIR, Path(r"E:\projectincollege\code\ATRNet-STAR\ATRBench\Classification\SARatrX")]:
    sys.path.insert(0, str(p))

import stage2a1_data as d
import stage2a2_train_and_freeze as s2a2
import stage2b_oneshot_target_eval as s2b
import stage2c_native_bridge as s2c
import stage2c_eval_frozen as s2ce
import stage2d_oracle_reversal_gate as s2d
import stage2f_universal_beta_and_target as s2f

dev = torch.device("cuda")
ms = d.base.build_master_split(np.random.default_rng(20261127))
cls_names = sorted(set(r["cls"] for r in ms["mat_records"]))
cls_to_idx = {c: i for i, c in enumerate(cls_names)}
W_proj = s2a2.build_cell_to_token_projection()
base_bb = s2a2.build_base_saratrx_hivit()
bp = s2c.make_bp_mask_224(dev, 0.02, 0.30)

m0_bank = s2a2.FrozenCloudBank(STAGE2_DIR / "stage2c_native_bridge_20261127" / "native_cloud_heads", dev)
m1_bank = s2f.load_frozen_m1_bank(STAGE2_DIR / "stage2e_cloudhead_v2_20261127" / "M1_MLP_v2", dev)
m2_bank = s2f.load_frozen_m2_bank(STAGE2_DIR / "stage2e_cloudhead_v2_20261127" / "M2_Cloud2D_v2", dev)

ck = torch.load(STAGE2_DIR / "stage2c_native_bridge_20261127" / "S1_strong_sipc_ea.pt", map_location=dev, weights_only=False)
m_s1 = s2c.SIPCHiViT_v2C(base_bb, use_cloud=True, W_proj=W_proj).to(dev)
m_s1.load_state_dict(ck["state_dict"])
m_s1.eval()

out = {}
for sc in ("factory", "urban"):
    pack = s2ce.load_stratified_scene(Path(r"E:\projectincollege\code\ATRNet-STAR\地距\EOC_scene") / ("test_" + sc), sc, 40, cls_to_idx)
    cl = s2f.compute_target_clouds_chunk(pack["imgs"], np.full((len(pack["lbls"]), 2), 4, np.int64), m0_bank, m1_bank, m2_bank, dev)
    p24, _ = s2d.extract_pre24_and_final_tokens(m_s1, pack["imgs"], dev, bp)
    lg_fl, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m_s1, p24, np.zeros_like(cl["shared_tie"]), cl["shared_tie"], 0.0, True, dev)
    lg_ea, _, _, _ = s2d.forward_from_pre24_attn_and_pool(m_s1, p24, cl["M1"]["Ea"], cl["shared_tie"], 4.0, True, dev)
    pr_fl, pr_ea = lg_fl.argmax(1), lg_ea.argmax(1)
    lbls = pack["lbls"]

    rows = []
    for i in range(40):
        m = lbls == i
        bw = float((pack["boxes"][m, 2] - pack["boxes"][m, 0]).mean())
        bh = float((pack["boxes"][m, 3] - pack["boxes"][m, 1]).mean())
        rows.append({
            "cls": cls_names[i],
            "recall_flat": round(float((pr_fl[m] == i).mean()), 4),
            "recall_m1_ea": round(float((pr_ea[m] == i).mean()), 4),
            "pred_cnt_ea": int((pr_ea == i).sum()),
            "mean_box_wh": [round(bw, 1), round(bh, 1)],
            "mean_p_rev_in_box": round(float(cl["M1"]["Ea"][m].mean()), 4),
        })
    rows_sorted = sorted(rows, key=lambda x: x["recall_m1_ea"])
    top_pred = sorted(rows, key=lambda x: -x["pred_cnt_ea"])
    m_sm = np.isin(pack["cnames"], list(s2b.SMALL_CAR_ZERO_GROUP))
    sm_preds = Counter(cls_names[p] for p in pr_ea[m_sm])
    lg_frac = sum(v for k, v in sm_preds.items() if k in s2b.LARGE_TRUCK_HIGH_GROUP) / max(int(m_sm.sum()), 1)
    n_zero_rec = sum(1 for r in rows if r["recall_m1_ea"] < 0.05)

    out[sc] = {
        "n_chips": int(len(lbls)),
        "classes_with_recall_lt_5pct": n_zero_rec,
        "smallcar_recall_flat": round(float((pr_fl[m_sm] == lbls[m_sm]).mean()), 4),
        "smallcar_recall_m1_ea": round(float((pr_ea[m_sm] == lbls[m_sm]).mean()), 4),
        "smallcar_predicted_as_large_truck_frac": round(lg_frac, 4),
        "smallcar_top8_confused_targets": sm_preds.most_common(8),
        "top8_overpredicted_sink_classes": top_pred[:8],
        "bottom10_recall_classes": rows_sorted[:10],
    }
    print(f"\n=== {sc.upper()} (N={len(lbls)}, 40/cls) ===")
    print(f"  Classes with recall < 5%: {n_zero_rec}/40")
    print(f"  SmallCar recall: Flat={out[sc]['smallcar_recall_flat']*100:.2f}% -> M1_Ea={out[sc]['smallcar_recall_m1_ea']*100:.2f}% | predicted as LargeTruck={lg_frac*100:.1f}%")
    print(f"  SmallCar top 6 confused into: {sm_preds.most_common(6)}")
    print(f"  Top 6 SINK classes (pred_cnt / 40 true): {[(r['cls'], r['pred_cnt_ea'], round(r['recall_m1_ea']*100,1), r['mean_box_wh']) for r in top_pred[:6]]}")

(OUT_DIR / "smallcar_confusion_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nSaved -> {OUT_DIR / 'smallcar_confusion_audit.json'}")
