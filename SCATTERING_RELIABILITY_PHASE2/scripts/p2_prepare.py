"""Build a new source-only split, retaining the old inventory solely as metadata."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from common import CFG, PHASE1, RESULTS, ROOT, SOURCE, digest, panel, read_images, write_json

P2 = json.loads((ROOT / "configs/p2_independent.json").read_text())
P2_OUT = RESULTS / "p2"


def read_inventory():
    with open(P2["metadata"], encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 19584
    paths = sorted(row["sample_id"] for row in rows)
    assert paths == [p.relative_to(SOURCE).as_posix() for p in sorted(SOURCE.glob("*/*.tif"))]
    return rows


def variant_inventory(source_paths):
    parent = SOURCE.parents[1]
    inherited = sorted(p.name for p in parent.iterdir() if p.is_dir())
    out = {}
    for name in inherited:
        if name == "EOC_scene":
            continue
        benchmark = parent / name
        for split in ("train", "val", "test"):
            folder = benchmark / split
            if not folder.is_dir():
                continue
            paths = {p.relative_to(folder).as_posix() for p in folder.glob("*/*.tif")}
            out[f"{name}/{split}"] = {
                "files": len(paths), "exact_class_and_basename_matches_to_scene_train": len(paths & source_paths),
                "lineage_verified_independent": False,
            }
    return out


def main():
    rows = read_inventory()
    rng = np.random.default_rng(P2["seed"])
    rotation = int(rng.integers(12))
    relative = {i:key for key, slots in P2["relative_slots"].items() for i in slots}
    assert set(relative) == set(range(12))
    phase1 = panel(CFG["panel_names"][0], fields=("ids", "acqs"))
    phase1_paths = {str(Path(p).with_suffix(".tif").relative_to(SOURCE)) for p in phase1["ids"]}
    training_inventory = {row["sample_id"] for row in rows}
    intersections = len(phase1_paths & training_inventory)
    assert intersections == len(phase1_paths) == 4896
    written, hashes, key_partitions = [], {}, {}
    for s in range(0, len(rows), 384):
        chunk = rows[s:s+384]
        paths = [SOURCE / row["sample_id"] for row in chunk]
        pixels = read_images(paths)
        for row, img in zip(chunk, pixels):
            part = relative[(int(row["az"])//P2["azimuth_slot_width"] - rotation)%12]
            h = hashlib.sha256(img).hexdigest()
            assert h[:16] == row["pixel_sha256_16"], row["sample_id"]
            assert hashes.setdefault(h, part) == part, ("duplicate across partitions", row["sample_id"])
            key = (row["pass_group"], row["class_name"])
            assert key_partitions.setdefault(key, part) == part
            written.append(dict(tif=row["sample_id"], part=part, acquisition=row["pass_group"],
                                label=int(row["sorted_class_idx"]), class_name=row["class_name"],
                                scene=row["scene"], band=row["band"], depression=int(row["dep"]),
                                azimuth=int(row["az"]), polarization=row["pol"],
                                box=[int(row[k]) for k in ("box_x0","box_y0","box_x1","box_y1")],
                                pixel_sha256=h))
    groups = {part:{row["acquisition"] for row in written if row["part"]==part} for part in P2["relative_slots"]}
    assert sum(len(values) for values in groups.values()) == len(set.union(*groups.values())) == 192
    k_count = Counter((row["acquisition"], row["label"]) for row in written)
    assert set(k_count.values()) == {4}
    pol_sets = {}
    for row in written:
        pol_sets.setdefault((row["acquisition"], row["label"]), set()).add(row["polarization"])
    assert all(v == {"HH","HV","VH","VV"} for v in pol_sets.values())
    split_sizes = {}
    for part, g in groups.items():
        sub = [row for row in written if row["part"] == part]
        labels = sorted({row["label"] for row in sub})
        assert labels == list(range(40))
        split_sizes[part] = dict(chips=len(sub), groups=len(g), classes=len(labels),
                                 azimuth_slots=sorted({row["azimuth"]//30 for row in sub}))
    write_json(P2_OUT / "split.json", written)
    archive = json.loads((PHASE1/"data_and_model_audit.json").read_text())
    hist = ROOT.parent / "CL-SIPC/代码/历史骨干"
    write_json(P2_OUT / "lineage_audit.json", {
        "source_inventory_metadata":P2["metadata"], "source_inventory_sha256":digest(P2["metadata"]),
        "historical_b2_training_all_source": True,
        "b2_historical_split_config":str(hist/"B2_split_config.json"),
        "phase1_clean_images_present_in_b2_training_inventory":intersections,
        "phase1_source_acquisitions":len(set(phase1["acqs"])),
        "historical_m1_split": {"master_train":112, "master_calibration":32, "master_test":48,
                                "fit": "master_train; scaler fits", "checkpoint_temperature": "master_val"},
        "historical_global_and_gate_calibration": "Stage 7 source pre-target freeze and amendment. Source-derived; old EOC benchmark repeatedly evaluated.",
        "pretraining": {"checkpoint":"186K_notest/checkpoint-600.pth", "sample_level_manifest_verified":False,
                        "evidence_limit":"The directory name cannot establish membership of particular source acquisitions."},
        "alternative_checkpoint_candidates": {
            "r4_decomp": {"protocol":str(Path(P2["metadata"]).parent/"protocol.yaml"),
                          "known_group_split":"160 train / 32 repeatedly used validation",
                          "pretraining":"same 186K_notest lineage; no verified third set"},
            "saratrx_decomp_16k": {"freeze":"/myfile/projects/saratrx_decomp_16k_20261225/results/pre_target_freeze_manifest.json",
                                   "known_group_split":"validation used for best-model selection",
                                   "used_EOC_benchmark":True}
        },
        "other_atrnet_variants":variant_inventory(training_inventory),
        "other_sar_datasets": {
            "paths": [str(p) for p in sorted(SOURCE.parents[5].iterdir()) if p.is_dir()]
                     if SOURCE.parents[5].is_dir() else [],
            "assessed":"Other ship/aircraft and MSTAR datasets have distinct class protocols; no matching independent 40-class paired set was established."
        },
        "archive_phase1_scope":archive["scope"],
        "independent_historical_checkpoint_found":False,
        "new_independent_split": {"slot_rotation":rotation, "parts":split_sizes,
                                  "full_decoded_pixel_digests":len(hashes),
                                  "cross_partition_duplicate_pixels":0,
                                  "group_intersections":0, "all_polarizations_grouped":True,
                                  "donors_in_new_pairs":False,
                                  "group_separation":"Three 30-degree embargo slots separate the used partitions"},
    })
    print(split_sizes, flush=True)


if __name__ == "__main__":
    main()
