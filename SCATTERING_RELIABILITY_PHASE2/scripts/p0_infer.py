"""Run equal-area signed occlusion and pixel restoration on frozen source pairs."""
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

from common import CFG, RESULTS, FrozenModels, panel, read_images, save_npz, source_paths, verify_inputs, write_json

P0 = CFG["p0"]
GRID = CFG["grid"]
KEYS = ("ids", "labels", "acqs", "pols", "boxes")
NCELLS = GRID["side"] ** 2


def cell_slice(cell):
    row, col = divmod(cell, GRID["side"])
    start, side = GRID["start"], GRID["cell"]
    y, x = start + row * side, start + col * side
    return slice(y, y + side), slice(x, x + side)


def select(info):
    labels, groups, ids, pols = (info[key] for key in ("labels", "acqs", "ids", "pols"))
    stride = P0["images_per_key"]
    starts = np.arange(0, len(groups), stride)
    for values in (labels, groups):
        assert np.all(values.reshape(-1, stride) == values[starts, None])
    assert len(set(ids)) == len(ids)
    assert np.all(pols.reshape(-1, stride) == pols[:stride])
    unique_groups, unique_labels = np.unique(groups), np.unique(labels)
    slots = np.repeat(unique_groups, P0["keys_per_acquisition"])
    rng = np.random.default_rng(CFG["seed"])
    costs = np.full((len(unique_labels), len(slots)), np.inf)
    for j, group in enumerate(slots):
        present = np.isin(unique_labels, labels[starts[groups[starts] == group]])
        costs[present, j] = rng.random(present.sum())
    assigned_classes, assigned_slots = linear_sum_assignment(costs)
    assert len(assigned_classes) == len(unique_labels)
    assignments = dict(zip(assigned_slots, unique_labels[assigned_classes]))
    class_counts = np.bincount(list(assignments.values()), minlength=len(unique_labels))
    used = set()
    chosen = []
    for slot in [*sorted(assignments), *(j for j in range(len(slots)) if j not in assignments)]:
        eligible = [i for i in starts[groups[starts] == slots[slot]] if i not in used]
        if slot in assignments:
            eligible = [i for i in eligible if labels[i] == assignments[slot]]
        else:
            min_count = class_counts[labels[eligible]].min()
            eligible = [i for i in eligible if class_counts[labels[i]] == min_count]
        index = int(rng.choice(eligible))
        used.add(index)
        chosen.append(index)
        if slot not in assignments:
            class_counts[labels[index]] += 1
    return (np.sort(chosen)[:, None] + np.arange(stride)).ravel()


def variants(images, replacement):
    count = len(images)
    saved = np.broadcast_to(images[:, None], (count, NCELLS, 128, 128)).copy()
    for cell in range(NCELLS):
        y, x = cell_slice(cell)
        if isinstance(replacement, str):
            patch = np.rint(images[:, y, x].mean(axis=(1, 2), keepdims=True)).astype(np.uint8)
        else:
            patch = replacement[:, y, x]
        saved[:, cell, y, x] = patch
    return saved.reshape(-1, 128, 128)


def main():
    checked = verify_inputs()
    panels = CFG["panel_names"]
    first = panel(panels[0], fields=KEYS)
    second = panel(panels[1], fields=KEYS)
    for key in KEYS:
        np.testing.assert_array_equal(first[key], second[key])
    chosen = select(first)
    data = {k: v[chosen] for k, v in first.items()}
    assert len(np.unique(data["acqs"])) == 48 and len(np.unique(data["labels"])) == 40
    write_json(RESULTS / "p0_samples.json", [
        {"phase1_index": int(i), "tif": str(tif), "label_id": int(y), "acq": str(a), "polarization": str(p)}
        for i, tif, y, a, p in zip(chosen, source_paths(data["ids"]), data["labels"], data["acqs"], data["pols"])
    ])

    clean = read_images(source_paths(data["ids"]))
    disturbed = [panel(name, chosen, fields=("images", "pred_rev", "counts")) for name in panels]
    model = FrozenModels()
    model.validate_source_manifest(data)
    torch = model.torch
    torch.set_num_threads(2)
    # Independently verify the canonical grid and cached pair counts on all selected samples and cells.
    offsets = ((0, 2), (2, 0), (2, 2))
    for cached in disturbed:
        for cell in range(NCELLS):
            y, x = cell_slice(cell)
            a = clean[:, y, x].astype(np.int16)
            b = cached["images"][:, y, x].astype(np.int16)
            def differences(t):
                return np.concatenate([
                    (t[:, :12-dy, :12-dx] - t[:, dy:, dx:]).reshape(len(t), -1)
                    for dy, dx in offsets
                ], axis=1)
            da, db = differences(a), differences(b)
            assert da.shape[1] == GRID["pairs"]
            labels = np.stack(((np.sign(da) * np.sign(db) < 0).sum(1),
                               ((da == 0) | (db == 0)).sum(1), (da == 0).sum(1),
                               ((da != 0) & (db == 0)).sum(1), ((da == 0) & (db == 0)).sum(1)), axis=1)
            np.testing.assert_array_equal(labels, cached["counts"][:, cell])
    write_json(RESULTS / "p0_input_audit.json", {
        "sha256": checked, "r4_checkpoint_sha256": model.backbone_hash,
        "class_names": model.classes, "logit_permutation": model.order.tolist(),
        "devices": [torch.cuda.get_device_name()], "torch": torch.__version__,
        "paired_grid_rows_recounted": len(clean) * NCELLS * len(panels),
        "amp": "bfloat16 reference; FP16 stem cache in matched SDPA conditions",
        "source_only_target_reads": model.stage.d.base.AUDIT.target_reads,
    })
    print(f"Starting {len(clean)} chips, {len(np.unique(data['acqs']))} groups, two masks, two restorations", flush=True)
    dps = [model.project(cached["pred_rev"]) for cached in disturbed]
    batch = P0["batch"]
    chunk = P0["chunk_images"]
    started = time.monotonic()
    for left in range(0, len(clean), chunk):
        sl = slice(left, left + chunk)
        path = RESULTS / "p0_batches" / f"{left:04d}.npz"
        if path.exists():
            with np.load(path) as old:
                np.testing.assert_array_equal(old["index"], chosen[sl])
            continue
        x = clean[sl]
        n = len(x)
        smooth = np.rint(gaussian_filter(x.astype(np.float32), sigma=(0, P0["gaussian_sigma"], P0["gaussian_sigma"]), mode="reflect")).astype(np.uint8)
        clean_logits = model.cells(x, batch)[:, 0]
        occluded = np.stack([model.cells(variants(x, replacement), batch)[:, 0].reshape(n, NCELLS, -1)
                             for replacement in ("cell_mean", smooth)])
        base, restored = [], []
        for cached, dp in zip(disturbed, dps):
            b = cached["images"][sl]
            risk = dp[sl]
            base.append(model.cells(b, batch, risk))
            restored.append(model.cells(variants(b, x), batch, np.repeat(risk, NCELLS, axis=0)).reshape(n, NCELLS, 3, -1))
        save_npz(path, index=chosen[sl], clean=clean_logits, occluded=occluded,
                 disturbed=np.stack(base), restored=np.stack(restored))
        print(f"P0 {min(left + chunk, len(clean))}/{len(clean)} images | {time.monotonic()-started:.1f}s", flush=True)
    assert model.stage.d.base.AUDIT.target_reads == 0


if __name__ == "__main__":
    main()
