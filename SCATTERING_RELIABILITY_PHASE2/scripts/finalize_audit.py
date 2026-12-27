"""Verify finished outputs, audit lineage and render the independent-test panel."""
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CFG, PHASE1, RESULTS, ROOT, digest, write_json

def read(path):
    return json.loads(path.read_text())

def independent_figure(p2):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), layout="constrained")
    left = [p2["risk_vs_actual"]["within_image"], p2["risk_vs_actual"]["adjusted"],
            p2["attribution"]["cell_mean"]["actual_vs_contribution_adjusted"],
            p2["attribution"]["gaussian_2px"]["actual_vs_contribution_adjusted"]]
    contrasts = p2["aligned_contrasts"]
    right = [contrasts[key] for key in ("uniform_gap","source_template","rot90","shuffle")]
    labels = (("Ea / observed", "Ea / observed · adjusted", "Contribution / observed · mean mask",
               "Contribution / observed · lowpass"), ("Uniform GAP","Source template","Rot90","Shuffle"))
    for ax, rows, tags, factor in zip(axes,(left,right),labels,(1,100)):
        for i, row in enumerate(rows):
            x, lo, hi = (row[k]*factor for k in ("mean","lo","hi"))
            ax.errorbar(x, i, xerr=[[max(0,x-lo)], [max(0,hi-x)]], fmt="o", capsize=2.5,
                        color="#2d6861" if factor==1 else "#5b4c90")
        ax.set_yticks(range(len(tags)),tags,fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0,color=".5",lw=.7)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_xlabel("Mean rank correlation (95% group CI)")
    axes[1].set_xlabel("Aligned minus control Top-1 (pp)")
    fig.savefig(ROOT/"figures/p2_independent_replication.pdf",bbox_inches="tight")
    plt.close(fig)

def main():
    phase1 = read(PHASE1/"data_and_model_audit.json")
    for name, h in phase1["final_artifact_sha256"].items():
        assert digest(PHASE1/name)==h, name
    p0 = read(RESULTS/"p0_summary.json")
    p1 = read(RESULTS/"p1_summary.json")
    p2 = read(RESULTS/"p2/summary.json")
    freeze = read(RESULTS/"p2/freeze.json")
    assert set(p0)==set(CFG["panel_names"])
    assert all(data["images"]==384 and data["acquisition_groups"]==48 for data in p0.values())
    assert p1["global"]["arms"]["G0"]["top1"]["equal_scene"]["n"]==77791
    assert p2["test_images"]==3264 and p2["test_groups"]==32 and p2["attribution_images"]==256
    assert all(digest(RESULTS/"p2"/name)==h for name,h in freeze["model_sha256"].items())
    assert digest(RESULTS/"p2/split.json")==freeze["split_sha256"]
    independent_figure(p2)
    writes = [*ROOT.glob("configs/*"), *ROOT.glob("scripts/*.py"), *ROOT.glob("figures/*.pdf"),
              *(path for path in RESULTS.rglob("*") if path.is_file()), ROOT/"experiment_plan.md"]
    write_json(ROOT/"data_and_model_audit.json",dict(
        platform=platform.platform(),
        first_phase={"inputs_and_artifact_manifest":str(PHASE1/"data_and_model_audit.json"),
                     "archive_git_commit":"7a9fff9",
                     "verified_all_original_artifacts":len(phase1["final_artifact_sha256"]),
                     "verified_original_artifact_sha256":phase1["final_artifact_sha256"]},
        registration={"time_local":(ROOT/"configs/frozen_at.txt").read_text().strip(),
                      "p0":"configs/p0_pre_inference.sha256 and p0_retry.sha256",
                      "p1":"configs/p1_pre_inference.sha256",
                      "p2":"configs/p2_pre_training.sha256, results/p2/freeze.json"},
        p0={**read(RESULTS/"p0_input_audit.json"),"diagnostics":read(RESULTS/"p0_interpretation_diagnostics.json")},
        p1={**read(RESULTS/"p1_input_audit.json"),"target_pixels_in_mechanism_audit":77791,
            "target_label_use":"Out-of-model archive alignment and evaluation only.",
            "target_hyperparameter_selection":False, "model_weight_updates":False,
            "archive_comparison":p1["archive_checks"], "reader":"Archived sorted TIFF relative paths.",
            "local_interpretation":"Same trained S5-L3 checkpoint, input crop, global logits and gate parameters; neutralized risk is an inference intervention."
           },
        p2={"lineage":read(RESULTS/"p2/lineage_audit.json"),"test_seal":freeze,
            "test_images":p2["test_images"],"test_groups":p2["test_groups"],
            "attribution_images":p2["attribution_images"],"heldout_with_respect_to":"Both freshly initialized P2 models and their calibration."},
        technical_corrections=(ROOT/"logs/technical_corrections.txt").read_text().splitlines(),
        phase2_artifact_sha256={str(path.relative_to(ROOT)):digest(path) for path in sorted(writes)}
    ))
    print(f"Verified {len(writes)} Phase II artifacts and {len(phase1['final_artifact_sha256'])} unchanged Phase I artifacts",flush=True)

if __name__ == "__main__":
    main()
