"""Paired source-only EOC background intervention using frozen Stage 7 models."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_softmax, softmax
import torch


SEED = 20261227
CHUNK = 384
ARMS = ("Lean R4", "CL-SIPC", "Rot90 crop only")


class Evaluator:
    def __init__(self, frozen):
        sys.path.insert(0, str(frozen / "代码/stage2_atr/stage7_final_source_locked_20261128"))
        import stage7b_oneshot_frozen_target_eval as stage

        self.stage = stage
        parent, amendment, sha1, sha2 = stage.verify_pre_target_manifests()
        self.manifests = [sha1, sha2]
        self.ms = stage.d.base.build_master_split(np.random.default_rng(20261127))
        self.names = sorted({r["cls"] for r in self.ms["mat_records"]})
        self.class_to_idx = {name: i for i, name in enumerate(self.names)}
        self.sorted_to_tid = stage.s4a.build_sorted_to_tid(self.ms, self.names)
        self.device = torch.device("cuda")
        self.models = stage.load_all_verified_models(parent, self.device)
        self.locals = [self.models["s5_l3"][seed].to(self.device) for seed in stage.SEEDS]
        self.bp224 = stage.s2c.make_bp_mask_224(self.device, 0.02, 0.30)
        self.bp56 = stage.s5.make_bp_mask_56(self.device)
        self.bp84 = stage.s7a.make_bp_mask_sz(84, self.device)
        self.cal = amendment["locked_calibrations"]["S5_L3_56_NoDebias"]

    def load_test(self):
        stage = self.stage
        records = {
            (r["cls"], r["scene"], r["band"], r["dep"], r["az"], r["pol"]): r
            for r in self.ms["tif_records"]
        }
        keys = [key for key in self.ms["one_to_one_keys"] if key[1:] in self.ms["test_acqs"]]
        imgs, labels, acqs, pols, ids, annotations = [], [], [], [], [], []
        for key in keys:
            for pol in stage.d.POL:
                record = records[key + (pol,)]
                imgs.append(stage.d.base.load_tif_u8(record["xml_path"]))
                labels.append(self.class_to_idx[key[0]])
                acqs.append("|".join(map(str, key[1:])))
                pols.append(pol)
                ids.append(str(record["xml_path"]))
                annotations.append(record["box"])
        assert len(imgs) == 4896 and len(set(acqs)) == 48
        return tuple(np.asarray(v) for v in (imgs, labels, acqs, pols, ids, annotations))

    def clean_pass(self, imgs):
        return self.stage.s4a.run_lean_r4_pass1(
            self.models["r4_enc"], imgs, self.bp224, self.sorted_to_tid, self.device,
            batch_size=96,
        )

    def perturb(self, imgs, clean_attention, indices):
        s4a, s2e = self.stage.s4a, self.stage.s5.s2e
        px, py, _, _ = s4a.attn_to_peak_shift(clean_attention)
        cores = self.stage.s7a.peaks_to_boxes_sz(px, py, 68)
        walls = np.empty_like(imgs)
        for i, (x0, y0, x1, y1) in enumerate(cores):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, int(indices[i])]))
            wall = s2e.native_unseen_panel_c(imgs[i], None, None, rng, use_agc=False)
            wall[y0:y1, x0:x1] = imgs[i, y0:y1, x0:x1]
            assert (x1 - x0, y1 - y0) == (68, 68)
            assert np.array_equal(wall[y0:y1, x0:x1], imgs[i, y0:y1, x0:x1])
            assert np.any(wall != imgs[i])
            walls[i] = wall
        return walls, cores

    @torch.no_grad()
    def score(self, imgs, cached=None):
        stage = self.stage
        a0, raw_r4, cache = self.clean_pass(imgs) if cached is None else cached
        risk = stage.s5.compute_m1_fixed_maps_full(imgs, self.models["m1_bank"], self.device, SEED)
        raw_map = risk["m1_2ch"]
        # Rotate both grid channels together. The crop branch uses only the rotated reversal map.
        rotated = np.rot90(raw_map, k=1, axes=(-2, -1)).copy()
        assert np.array_equal(np.sort(raw_map.reshape(-1, 2, 64), -1),
                              np.sort(rotated.reshape(-1, 2, 64), -1))
        # Reverse risk is generated at float32 before the shared float16 local cache.
        rev = risk["Ea_rev"]
        rev_rot = np.rot90(rev.reshape(-1, 8, 8), k=1, axes=(-2, -1)).reshape(-1, 64)
        assert np.array_equal(np.sort(rev, -1), np.sort(rev_rot, -1))
        zeros = np.zeros(len(imgs), dtype=np.int64)
        global_logits, aligned_attn = self.modulate(cache, rev, zeros)
        _, rotated_attn = self.modulate(cache, rev_rot, zeros)
        aligned, a_boxes = self.local_scores(imgs, raw_map, global_logits, aligned_attn)
        rotated_scores, r_boxes = self.local_scores(imgs, raw_map, global_logits, rotated_attn)
        px, py, _, _ = stage.s4a.attn_to_peak_shift(a0)
        raw = np.stack((np.repeat(raw_r4[None], len(self.locals), axis=0), aligned, rotated_scores))
        features = {
            "peaks": np.column_stack((px, py)),
            "boxes": np.stack((a_boxes, r_boxes)),
            "risk": rev.reshape(-1, 8, 8),
            "risk_rotated": rev_rot.reshape(-1, 8, 8),
        }
        return raw, features

    def modulate(self, cache, rev, zeros):
        dp = self.stage.s4a.project_and_center_rev_maps(rev, zeros, zeros)
        return self.stage.s7a.forward_lean_r4_pass2_with_a24(
            self.models["r4_enc"], cache, dp, 3.0, 11.2, self.sorted_to_tid,
            self.device, batch_size=128,
        )

    def local_scores(self, imgs, risk, global_logits, attn):
        stage = self.stage
        px, py, _, _ = stage.s4a.attn_to_peak_shift(attn)
        boxes = stage.s7a.peaks_to_boxes_sz(px, py, 56)
        rloc, rext = stage.s7a.rloc_rext_half_open(risk, boxes)
        gate = self.cal["Locked_Gate"]
        scores = []
        for local in self.locals:
            logits = stage.s7a.eval_local_any(
                local, imgs, px, py, risk, self.bp56, self.bp84, self.device, bs=128,
            )
            scores.append(stage.s6.fuse_2branch_relgate(
                global_logits, logits, rext, rloc, self.cal["T_g"], self.cal["T_l"],
                gate["a0"], gate["br"], gate["bu"], True,
            ))
        return np.asarray(scores), boxes

    def comparably_scaled(self, scores):
        scores = scores.copy()
        # Lean R4 shares the global branch's frozen source temperature; fusion is already scaled.
        np.moveaxis(scores, -4, 0)[0] /= self.cal["T_g"]
        return scores


def margins(scores, labels):
    true = scores[..., np.arange(len(labels)), labels]
    wrong = scores.copy()
    wrong[..., np.arange(len(labels)), labels] = -np.inf
    return true - wrong.max(axis=-1)


def grouped_ci(values, groups):
    _, inv = np.unique(groups, return_inverse=True)
    assert len(inv) == len(values)
    counts = np.bincount(inv)
    totals = np.bincount(inv, weights=values)
    draws = np.random.default_rng(SEED + 1).integers(0, len(counts), size=(2000, len(counts)))
    estimates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"mean": float(values.mean()), "ci95": np.quantile(estimates, [.025, .975]).tolist()}


def summarize(scores, labels, groups, walls, clean, cores, boxes, annotations, evaluator):
    raw = margins(scores, labels)
    probability = margins(softmax(evaluator.comparably_scaled(scores), axis=-1), labels)
    top = scores.argmax(axis=-1) == labels
    result = {}
    for metric, values in (("logit_margin", raw), ("probability_margin", probability), ("top1", top)):
        values = values.astype(np.float64)
        delta = (values[1] - values[0]).mean(axis=1)
        result[metric] = {
            name: {"clean": float(values[0, i].mean()), "wall": float(values[1, i].mean()),
                   "wall_minus_clean": grouped_ci(delta[i], groups)}
            for i, name in enumerate(ARMS)
        }
        result[metric]["CL_minus_Rot90_delta"] = grouped_ci(delta[1] - delta[2], groups)
        result[metric]["CL_minus_R4_delta"] = grouped_ci(delta[1] - delta[0], groups)
        result[metric]["CL_minus_Rot90_wall"] = grouped_ci((values[1, 1] - values[1, 2]).mean(axis=0), groups)
    result["per_seed"] = {
        str(seed): {
            name: {"clean_top1": float(top[0, arm, i].mean()),
                   "wall_top1": float(top[1, arm, i].mean()),
                   "logit_margin_delta": float((raw[1, arm, i] - raw[0, arm, i]).mean())}
            for arm, name in enumerate(ARMS)
        }
        for i, seed in enumerate(evaluator.stage.SEEDS)
    }
    result["clean_correct_then_wall_wrong"] = {
        name: float((top[0, arm] & ~top[1, arm]).sum() / max(1, top[0, arm].sum()))
        for arm, name in enumerate(ARMS)
    }
    dx = np.linalg.norm(boxes[:, 0, :, :2] - boxes[:, 1, :, :2], axis=-1)
    result["rotation_crop_shift"] = {
        key: {"fraction_changed": float((d > 0).mean()), "mean_px": float(d.mean())}
        for key, d in zip(("clean", "wall"), dx)
    }
    contained = ((annotations[:, :2] >= cores[:, :2]) &
                 (annotations[:, 2:] < cores[:, 2:])).all(axis=1)
    result["controls"] = {
        "n_images": len(labels), "n_acquisitions": len(np.unique(groups)),
        "n_verified_pixel_identical_cores": len(walls),
        "n_annotation_boxes_fully_in_core": int(contained.sum()),
        "mean_fraction_pixels_changed": float((walls != clean).mean()),
        "target_pixels_read": evaluator.stage.d.base.AUDIT.target_reads,
        "perturbation": "native Stage 2E simulated oblique wall plus peripheral diffuse clutter, no donor or AGC; paste only outside 68x68 clean peak-centered window",
        "rotation": "same +90 degrees on every view; only affects crop proposal",
        "source_frozen_manifest_sha256": evaluator.manifests,
        "probability_score": "frozen CL-SIPC fusion scores softmax; Lean R4 logits use the shared global source temperature before softmax",
    }
    if contained.any() and not contained.all():
        for metric, metric_scores in (("logit_margin", raw), ("probability_margin", probability), ("top1", top)):
            delta = (metric_scores[1].astype(float) - metric_scores[0].astype(float)).mean(axis=1)
            result[metric]["CL_minus_Rot90_delta_box_inside_core"] = grouped_ci(
                (delta[1] - delta[2])[contained], groups[contained]
            )
            result[metric]["CL_minus_R4_delta_box_inside_core"] = grouped_ci(
                (delta[1] - delta[0])[contained], groups[contained]
            )
    return result


def occluded_views(img):
    """Use median of a neighboring ring as the local 16x16 replacement."""
    views = np.repeat(img[None], 64, axis=0)
    for i in range(64):
        y, x = 16 * (i // 8), 16 * (i % 8)
        ya, yb, xa, xb = max(0, y-4), min(128, y+20), max(0, x-4), min(128, x+20)
        ring = img[ya:yb, xa:xb]
        valid = np.ones(ring.shape, bool)
        valid[y-ya:y-ya+16, x-xa:x-xa+16] = False
        views[i, y:y+16, x:x+16] = np.median(ring[valid])
    return views


def attribution(evaluator, pairs, scores, labels, groups, cores, visuals, out, n_groups):
    if not n_groups:
        return {}
    rng = np.random.default_rng(SEED + 2)
    selected_groups = rng.permutation(np.unique(groups))[:n_groups]
    selected = np.asarray([rng.choice(np.flatnonzero(groups == group)) for group in selected_groups])
    maps = []
    for i in selected:
        views = np.concatenate([occluded_views(pair[i]) for pair in pairs])
        masked, _ = evaluator.score(views)
        masked = log_softmax(evaluator.comparably_scaled(masked), axis=-1)[..., labels[i]]
        masked = masked.reshape(3, len(evaluator.locals), 2, 8, 8).transpose(2, 0, 1, 3, 4)
        base = log_softmax(evaluator.comparably_scaled(scores[..., i:i+1, :]), axis=-1)[..., 0, labels[i]]
        maps.append((base[..., None, None] - masked).mean(axis=2))
        print(f"attribution {len(maps)}/{len(selected)} sample={i}", flush=True)
    maps = np.asarray(maps)
    np.savez_compressed(out / "attribution.npz", index=selected, maps=maps)
    fractions = []
    for i, (x0, y0, x1, y1) in enumerate(cores[selected]):
        coords = np.arange(0, 128, 16)
        area_x = np.maximum(0, np.minimum(coords + 16, x1) - np.maximum(coords, x0))
        area_y = np.maximum(0, np.minimum(coords + 16, y1) - np.maximum(coords, y0))
        outer = 1 - np.outer(area_y, area_x) / 256
        mass = np.abs(maps[i])
        fractions.append((mass * outer).sum(axis=(-2, -1)) / np.maximum(1e-9, mass.sum(axis=(-2, -1))))
    fractions = np.asarray(fractions)
    figures(evaluator, pairs, scores, labels, cores, visuals, out, selected, maps)
    return {
        "method": "signed change in true-class log probability after replacing each 16x16 patch with its surrounding median; rerun all model branches",
        "sample_selection": "one random chip per randomly selected acquisition, independent of predictions",
        "n": len(selected),
        "absolute_attribution_mass_outside_core": {
            name: {"clean": float(fractions[:, 0, i].mean()), "wall": float(fractions[:, 1, i].mean()),
                   "wall_minus_clean": grouped_ci(fractions[:, 1, i] - fractions[:, 0, i], selected_groups)}
            for i, name in enumerate(ARMS)
        },
    }


def figures(evaluator, pairs, scores, labels, cores, visuals, out, selected, maps, pair_ids=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    figure_dir = out / "figures"
    figure_dir.mkdir()
    scale = max(float(np.abs(maps).max()), 1e-4)
    for map_index, i in enumerate(selected[:6]):
        fig, axes = plt.subplots(2, 7, figsize=(16, 5.7), layout="constrained")
        target = labels[i]
        pair_id = i if pair_ids is None else pair_ids[i]
        for j, row in enumerate(axes):
            feats = visuals[j]
            img = pairs[j][i]
            x0, y0, x1, y1 = cores[i]
            row[0].imshow(img, cmap="gray", vmin=0, vmax=255)
            row[0].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ls="--", ec="cyan"))
            row[0].set_title(("Clean" if j == 0 else "Wall") + "\nFixed 68x68 core")
            for arm, name in enumerate(ARMS):
                view, explanation = row[arm * 2 + 1: arm * 2 + 3]
                view.imshow(img, cmap="gray", vmin=0, vmax=255)
                if arm == 0:
                    view.plot(*feats["peaks"][i], "+", color="orange", ms=10)
                else:
                    risk = feats["risk" if arm == 1 else "risk_rotated"][i]
                    overlay = view.imshow(risk, cmap="magma", vmin=0, vmax=1, alpha=.65,
                                          extent=(15.5, 111.5, 111.5, 15.5), interpolation="nearest")
                    xa, ya, xb, yb = feats["boxes"][arm-1, i]
                    view.add_patch(Rectangle((xa, ya), xb-xa, yb-ya, fill=False, ec="cyan", lw=1.6))
                view.set_xlim(-.5, 127.5)
                view.set_ylim(127.5, -.5)
                view.set_title(f"{name}\nmean margin {margins(scores[j, arm, :, i:i+1], labels[i:i+1]).mean():+.2f}")
                explanation.imshow(img, cmap="gray", vmin=0, vmax=255)
                attribution_map = explanation.imshow(
                    maps[map_index, j, arm], cmap="RdBu_r", alpha=.72, vmin=-scale, vmax=scale,
                    extent=(-.5, 127.5, 127.5, -.5), interpolation="nearest",
                )
                explanation.set_title("Occlusion attribution")
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"Vehicle: {evaluator.names[target]} | paired chip {pair_id}\n"
                     "Risk controls crop selection; attribution shows true-class log-probability change")
        fig.colorbar(overlay, ax=axes[:, [3, 5]].ravel().tolist(), shrink=.65, label="Reversal risk")
        fig.colorbar(attribution_map, ax=axes[:, [2, 4, 6]].ravel().tolist(), shrink=.65, label="Log P drop when occluded")
        fig.savefig(figure_dir / f"case_{map_index+1:02d}_{pair_id}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--attribution-groups", type=int, default=24)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    evaluator = Evaluator(args.frozen.resolve())
    clean, labels, groups, pols, ids, annotations = evaluator.load_test()
    indices = (np.sort(np.random.default_rng(SEED).choice(len(clean), args.limit, replace=False))
               if args.limit else np.arange(len(clean)))
    clean, labels, groups, pols, ids, annotations = (
        item[indices] for item in (clean, labels, groups, pols, ids, annotations)
    )
    score_parts = [[], []]
    visual_parts = [{}, {}]
    wall_parts, core_parts = [], []
    for start in range(0, len(clean), CHUNK):
        sl = slice(start, start + CHUNK)
        cached = evaluator.clean_pass(clean[sl])
        wall, core = evaluator.perturb(clean[sl], cached[0], indices[sl])
        wall_parts.append(wall)
        core_parts.append(core)
        for j, imgs in enumerate((clean[sl], wall)):
            scores, feats = evaluator.score(imgs, cached if j == 0 else None)
            assert np.isfinite(scores).all()
            score_parts[j].append(scores)
            for key, value in feats.items():
                visual_parts[j].setdefault(key, []).append(value)
        print(f"paired inference {min(start + CHUNK, len(clean))}/{len(clean)}", flush=True)
    scores = np.stack([np.concatenate(parts, axis=2) for parts in score_parts])
    walls, cores = np.concatenate(wall_parts), np.concatenate(core_parts)
    visuals = [
        {k: np.concatenate(v, axis=1 if k == "boxes" else 0) for k, v in parts.items()}
        for parts in visual_parts
    ]
    boxes = np.stack([item["boxes"] for item in visuals])
    assert evaluator.stage.d.base.AUDIT.target_reads == 0
    summary = summarize(scores, labels, groups, walls, clean, cores, boxes, annotations, evaluator)
    np.savez_compressed(
        out / "paired_predictions.npz", labels=labels, class_names=evaluator.names, logits=scores,
        groups=groups, pols=pols, ids=ids, indices=indices, cores=cores, annotation_boxes=annotations,
        boxes=boxes, seeds=evaluator.stage.SEEDS, risk=np.stack([item["risk"] for item in visuals]),
        lean_peaks=np.stack([item["peaks"] for item in visuals]),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"paired summary: {out / 'summary.json'}", flush=True)
    if args.attribution_groups:
        summary["attribution"] = attribution(
            evaluator, (clean, walls), scores, labels, groups, cores, visuals, out, args.attribution_groups,
        )
        assert evaluator.stage.d.base.AUDIT.target_reads == 0
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE {out}", flush=True)


if __name__ == "__main__":
    main()
