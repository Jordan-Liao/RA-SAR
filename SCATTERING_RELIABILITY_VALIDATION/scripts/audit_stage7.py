"""Read-only Stage 7B archival mechanism audit. Loads archived logits and label CSVs."""
import json
import csv
import sys
from pathlib import Path

import numpy as np

from analyze import CFG, ROOT, RES, ci, csv_rows, dump

REPO=ROOT.parent
METHOD=REPO/"分类整理/最新论文代码整合包/CL-SIPC_按论文顺序资料"
sys.path.insert(0,str(METHOD/"03_方法/代码"))
from fusion import fuse_2branch_relgate


def accuracy_rows(group, all_counts):
    out={}
    for name,v in group.items():
        scene_scores={scene: row.get("top1",row.get("mean")) for scene,row in
                      (v["by_scene"] if "by_scene" in v else {k:v[k] for k in all_counts}).items()}
        out[name]={**scene_scores, "overall_top1":sum(scene_scores[s]*n for s,n in all_counts.items())/sum(all_counts.values()),
                   "equal_scene_top1":v["mean_3scene_top1"]}
    return out


def hierarchical(diffs, groups):
    by_scene={s:ci(d,f) for s,(d,f) in zip(groups,diffs)}
    rng=np.random.default_rng(CFG["seed"]+4)
    numerator=[]
    denominator=[]
    for d,g in diffs:
        _,idx=np.unique(g,return_inverse=True)
        sums,counts=np.bincount(idx,weights=d),np.bincount(idx)
        ix=rng.integers(0,len(sums),size=(CFG["bootstrap_draws"],len(sums)))
        numerator.append(sums[ix].sum(1)); denominator.append(counts[ix].sum(1))
    def row(mean,boot):
        return {"mean":float(mean),"ci95":np.quantile(boot,[.025,.975]).tolist()}
    return {
        "by_scene":by_scene,
        "scene_mean":row(np.mean([d.mean() for d,g in diffs]),
                         (np.asarray(numerator)/np.asarray(denominator)).mean(0)),
        "overall":row(np.concatenate([d for d,g in diffs]).mean(0), np.sum(numerator,0)/np.sum(denominator,0)),
    }


def main():
    frozen=Path(CFG["frozen_run"])
    stage=frozen/"代码/stage2_atr/stage7_final_source_locked_20261128"
    report=stage/"stage7b_oneshot_target_report.json"
    r=json.loads(report.read_text())
    d=r["primary_endpoint_full_77791"]
    sizes={s:d["single_arms"]["Lean_R4"][s]["n"] for s in ("factory","urban","woodland")}
    acc={**accuracy_rows(d["single_arms"],sizes),**accuracy_rows(d["mean_3seed_arms"],sizes)}
    cal=json.loads((stage/"stage7_pre_target_amendment_manifest.json").read_text())["locked_calibrations"]["S5_L3_56_NoDebias"]
    gate=cal["Locked_Gate"]
    diffs={k:[] for k in ("global_risk_minus_R4","ensemble_same_temperature_minus_seed_average",
                          "ensemble_published_temperature_minus_seed_average","fixed_weights_risk_pooling_minus_zero")}
    for s,n in sizes.items():
        csv_path=METHOD/"04_实验/数据/车辆逐图预测"/f"{s}.csv"
        with csv_path.open(encoding="utf-8-sig") as stream:
            rows=list(csv.DictReader(stream))
        assert [int(i["index"]) for i in rows]==list(range(n))
        rows.sort(key=lambda row: row["chip_relpath"])
        paths = [i["chip_relpath"] for i in rows]
        assert len(set(paths)) == len(paths) == n
        data_root = Path(json.loads((frozen/"配置.json").read_text())["amplitude"])
        live_paths = [p.relative_to(data_root).as_posix() for p in sorted((data_root/f"test_{s}").glob("*/*.tif"))]
        assert live_paths == paths
        # Portable evaluator uses sorted-relative-path order with the same class index.
        y=np.array([int(i["label_id"]) for i in rows])
        g=np.array([i["acquisition"] for i in rows])
        with np.load(stage/f"cache_stage7b_target_{s}.npz") as z:
            r4=z["L_r4"]
            lg=z["Lg_m1"].astype(np.float32)
            a = (r4.argmax(1)==y).astype(float)
            b = (lg.argmax(1)==y).astype(float)
            assert abs(a.mean()-acc["Lean_R4"][s])<1e-6
            assert abs(b.mean()-acc["Global_M1v2_Off"][s])<1e-6
            diffs["global_risk_minus_R4"].append((b-a,g))
            assert len(set(g)) == {"factory":192,"urban":288,"woodland":96}[s]
            locals_=np.stack([z[f"s{sd}_s5l3_p2"].astype(np.float32) for sd in (20261128,20261129,20261130)])
            def fuse(loc, temp):
                return fuse_2branch_relgate(lg,loc,z["re_p2"],z["rl_p2"],cal["T_g"],temp,
                                           gate["a0"],gate["br"],gate["bu"],True).argmax(1)==y
            seeds=np.stack([fuse(loc,cal["T_l"]) for loc in locals_]).mean(0)
            assert abs(seeds.mean()-acc["C1_Fused_Pass2_SameGate"][s])<1e-6
            for key,temp in (("ensemble_same_temperature_minus_seed_average",cal["T_l"]),
                             ("ensemble_published_temperature_minus_seed_average",cal["T_l_ens_meanlogits"])):
                pred=fuse(locals_.mean(0),temp)
                diffs[key].append((pred.astype(float)-seeds,g))
                if key=="ensemble_published_temperature_minus_seed_average":
                    assert abs(pred.mean()-acc["Ens3_S5L3_Pass2_CertGate"][s])<1e-6
    contrasts={k:hierarchical(v,sizes) for k,v in diffs.items() if v}
    notes={
        "global_risk_minus_R4":"Same frozen image and backbone. Changes block-wise attention and global token pooling jointly.",
        "PRIMARY_C1_Fused_Pass2_minus_Pass1_SameGate":"Same global logits, local weights, origin-aligned pooling map and locked gate parameters. Changes only crop proposal; resulting gate value may change with local logits.",
        "C1_Fused_Pass2_minus_Rot90CropOnly_SameGate":"Same global logits and original map for local pooling. Rotation only changes proposed crop.",
        "C1_Fused_Pass2_minus_Rot90Both_SameGate":"Changes both crop and local pooling map.",
        "C2_Solo_L1_WithM1_minus_NoM1":"Different independently trained checkpoints. Not an inference-only local pooling switch.",
        "C2_Solo_L1_WithM1_minus_2chRot90":"Same local checkpoint and crop; changes only map alignment at pooling.",
        "C3_CertGate_minus_CalStatic_SameA":"Same logits, crops, temperatures and base coefficient; changes dynamic confidence gate.",
        "C3_CertGate_minus_CalStatic_BestA":"Compares locked strategies; also changes calibrated base mixing coefficient.",
        "ensemble_same_temperature_minus_seed_average":"Cached S5-L3 seed logits. Ensemble and individual models use the same fixed temperature and gate parameters.",
        "ensemble_published_temperature_minus_seed_average":"Both ensembling and local temperature change.",
        "Ens3_V1_Pass2_WithDebias":"System endpoint. V1 retraining, three-way ensembling, source-class debiasing and calibration differ from the core single model.",
        "fixed_weights_pool_zero_status":"Not available in target cache for the same WithM1 weight. L1_NoM1 and L1_WithM1 hash manifests identify different checkpoints.",
    }
    provenance={"report":str(report),"portable_config":str(frozen/"配置.json"),
                "labels":"Archived Windows label CSV sorted by Linux evaluator path order; complete relative paths checked against directory filenames and several archived arm accuracies matched in every scene.",
                "scope":"Existing target logits only; no target images loaded. Prior benchmark exposure and model history persist."}
    dump("experiment_4_stage7_audit.json",{"provenance":provenance,"accuracies":acc,
           "existing_paired_contrasts":d["contrasts"],"reconstructed_paired_contrasts":contrasts,
           "pre_target_protocol":r["meta"],"matching_notes":notes})
    csv_rows("experiment_4_top1.csv",[{"arm":k,**v} for k,v in acc.items()])
    rows=[]
    for key,s in d["contrasts"].items():
        vals={"equal_scene":(s["mean_3scene_diff"],s["mean_3scene_ci95_lo"],s["mean_3scene_ci95_hi"])}
        for scene,v in s["by_scene"].items():
            vals[scene]=(v["diff"],v["ci95_lo"],v["ci95_hi"])
        for scope,(m,lo,hi) in vals.items():
            rows.append({"contrast":key,"scope":scope,"mean":m,"lo":lo,"hi":hi,"source":"archived"})
    for key,s in contrasts.items():
        for scope,v in {**s["by_scene"],"equal_scene":s["scene_mean"],"overall":s["overall"]}.items():
            rows.append({"contrast":key,"scope":scope,"mean":v["mean"],"lo":v["ci95"][0],"hi":v["ci95"][1],"source":"reconstructed"})
    csv_rows("experiment_4_contrasts.csv",rows)


if __name__=="__main__":
    main()
