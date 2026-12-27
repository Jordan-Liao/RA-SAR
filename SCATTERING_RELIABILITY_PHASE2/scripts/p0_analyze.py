"""Summarize registered P0 endpoints and generate traceable figures."""
import csv
import gzip

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import rankdata

from common import CFG, RESULTS, ROOT, finite_scores, panel, read_images, source_paths, write_json
from p0_infer import cell_slice

P0 = CFG["p0"]
TYPE = ("I", "II", "III", "IV")
COLORS = ("#993b45", "#157a76", "#c88646", "#48638a")


def ci(values, groups):
    good = np.isfinite(values)
    if not good.any():
        return dict(mean=None, lo=None, hi=None, n=0, groups=0)
    v = values[good]
    _, idx = np.unique(groups[good], return_inverse=True)
    sums, ns = np.bincount(idx, weights=v), np.bincount(idx)
    draws = np.random.default_rng(CFG["seed"]).integers(len(ns), size=(CFG["bootstrap_draws"], len(ns)))
    boot = sums[draws].sum(1) / ns[draws].sum(1)
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), n=len(v), groups=len(ns))


def per_image(values, mask):
    mask = mask & np.isfinite(values)
    count = mask.sum(1)
    return np.divide(np.where(mask, values, 0).sum(1), count,
                     out=np.full(len(values), np.nan), where=count > 0)


def ranks(values):
    r = rankdata(values, axis=1)
    r -= r.mean(1, keepdims=True)
    sd = np.linalg.norm(r, axis=1, keepdims=True)
    return np.divide(r, sd, out=np.zeros_like(r), where=sd > 0)


def adjustment(x, design):
    dt = design.transpose(0, 2, 1)
    h = dt @ design + P0["partial_ridge"] * np.eye(design.shape[-1])
    coef = np.linalg.solve(h, dt @ x[:, :, None])
    return x - (design @ coef)[:, :, 0]


def corr(a, b):
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    return np.divide((a*b).sum(1), na*nb, out=np.full(len(a), np.nan), where=(na > 1e-6) & (nb > 1e-6))


def type_masks(d, reverse):
    q = rankdata(d, axis=1)
    high, low = q > P0["high_rank"], q <= P0["low_rank"]
    h, l = reverse >= P0["high_risk"], reverse <= P0["low_risk"]
    return dict(zip(TYPE, (high & h, high & l, low & h, low & l)))


def tracked_cv(fields, design, groups):
    response = ranks(fields["restoration_margin"])
    contribution = ranks(fields["contribution"])
    observed, predicted = [ranks(fields[k]) for k in ("actual_reversal", "predicted_reversal")]
    masks = dict(controls=[], actual=[observed], predicted=[predicted], contribution=[contribution],
                 actual_plus_contribution=[observed, contribution], predicted_plus_contribution=[predicted, contribution],
                 actual_joint_interaction=[observed, contribution, observed * contribution],
                 predicted_joint_interaction=[predicted, contribution, predicted * contribution])
    assigned = np.random.default_rng(CFG["seed"] + 3).permutation(np.unique(groups))
    folds = np.array_split(assigned, P0["group_cv_folds"])
    rows = {}
    for key, predictors in masks.items():
        extra = [x - x.mean(1, keepdims=True) for x in predictors]
        frame = np.concatenate([design, *(x[..., None] for x in extra)], axis=2)
        oof = np.zeros_like(response)
        for held_out in folds:
            test = np.isin(groups, held_out)
            X = frame[~test].reshape(-1, frame.shape[-1])
            y = response[~test].ravel()
            coef = np.linalg.lstsq(X, y, rcond=1e-10)[0]
            oof[test] = frame[test] @ coef
        rows[key] = ci(np.sqrt(np.mean((response - oof)**2, axis=1)), groups)
    return dict(group_folds=[fold.tolist() for fold in folds], within_image_rank_rmse=rows)


def load_logits():
    paths = sorted((RESULTS / "p0_batches").glob("[0-9][0-9][0-9][0-9].npz"))
    size = 48 * P0["keys_per_acquisition"] * P0["images_per_key"]
    assert len(paths) == int(np.ceil(size / P0["chunk_images"]))
    chunks = []
    for path in paths:
        with np.load(path) as z:
            chunks.append({k: z[k] for k in z.files})
    logits = {k: np.concatenate([chunk[k] for chunk in chunks], axis)
              for k, axis in (("index", 0), ("clean", 0), ("occluded", 1), ("disturbed", 1), ("restored", 1))}
    assert len(np.unique(logits["index"])) == size
    return logits


def interval_plot(ax, labels, stats, factor=1):
    for idx, (label, entry, color) in enumerate(zip(labels, stats, COLORS)):
        if entry["mean"] is None:
            continue
        center, low, high = [entry[key] * factor for key in ("mean", "lo", "hi")]
        ax.errorbar(idx, center, yerr=[[max(0, center-low)], [max(0, high-center)]],
                    fmt="o", color=color, capsize=3, markersize=5)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.axhline(0, color=".55", lw=.7)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.savefig(ROOT / "figures" / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def figures(name, data, fields, masks, summaries, correlations, selected):
    primary = fields["contribution"]
    reverse = fields["actual_reversal"]
    fig, ax = plt.subplots(figsize=(6.0, 4.4), layout="constrained")
    heat = ax.hexbin(primary.ravel(), reverse.ravel()*100, gridsize=55, bins="log", mincnt=1, cmap="viridis")
    for y in (10, 25):
        ax.axhline(y, lw=.75, ls="--", color="#8b414c")
    ax.axvline(0, color=".45", lw=.75)
    ax.set(xlabel="Signed true-class margin drop (cell mean)", ylabel="Observed reversal (%)")
    fig.colorbar(heat, ax=ax, label="Cell count")
    save(fig, f"p0_{name}_joint")

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.5), layout="constrained")
    interval_plot(axes[0], TYPE, [summaries[t]["fraction"] for t in TYPE], 100)
    interval_plot(axes[1], TYPE, [summaries[t]["restoration_margin"] for t in TYPE])
    axes[0].set(ylabel="Share of all cells (%)", xlabel="Cell type")
    axes[1].set(ylabel="Restoration margin gain", xlabel="Cell type")
    save(fig, f"p0_{name}_quadrants_restoration")

    names = list(correlations)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    for i, key in enumerate(("within_image", "adjusted")):
        rows = [correlations[x][key] for x in names]
        means = np.array([row["mean"] for row in rows], float)
        lows, highs = [np.array([row[k] for row in rows], float) for k in ("lo", "hi")]
        ax.errorbar(means, np.arange(len(rows)) + (i-.5)*.18,
                    xerr=np.maximum(0, [means-lows, highs-means]),
                    fmt="o", ms=4, capsize=2, label=("Within-image", "Adjusted")[i], color=COLORS[i])
    ax.set_yticks(np.arange(len(names)), [n.replace("_", " ").replace(" vs ", " / ") for n in names], fontsize=8)
    ax.set_xlabel("Mean within-image rank correlation (95% group CI)")
    ax.axvline(0, color=".5", lw=.7)
    ax.legend(loc="best")
    save(fig, f"p0_{name}_correlations")

    clean = read_images(source_paths(data["ids"]))
    rng = np.random.default_rng(CFG["seed"] + 4)
    candidates = {**masks,
                  "I_positive_both": masks["I"] & (primary > 0) & (selected["gaussian_contribution"] > 0)
                  & selected["gaussian_masks"]["I"],
                  "I_restored_no_improvement": masks["I"] & (primary > 0) & (fields["restoration_margin"] <= 0),
                  "negative_contribution_high_risk": (primary < 0) & (reverse >= P0["high_risk"])}
    examples = []
    tags = [n for n, m in candidates.items() if m.any()]
    fig, axes = plt.subplots(len(tags), 6, squeeze=False, figsize=(10.1, 1.65*len(tags)), layout="constrained")
    for j, tag in enumerate(tags):
        i, cell = divmod(int(rng.choice(np.flatnonzero(candidates[tag]))), 64)
        ys, xs = cell_slice(cell)
        example = dict(type=tag, original_tif=str(source_paths(data["ids"][i:i+1])[0]),
                       acquisition=str(data["acqs"][i]), polarization=str(data["pols"][i]),
                       phase1_index=int(selected["index"][i]), cell=cell,
                       xyxy_half_open=[xs.start, ys.start, xs.stop, ys.stop],
                       mean_margin_drop=float(primary[i, cell]), lowpass_margin_drop=float(selected["gaussian_contribution"][i, cell]),
                       recovery_margin_gain=float(fields["restoration_margin"][i, cell]),
                       actual_reversal=float(reverse[i, cell]), predicted_reversal=float(fields["predicted_reversal"][i, cell]))
        examples.append(example)
        vmax = max(1., np.abs(primary[i]).max())
        items = ((clean[i], "Clean", "gray", 0, 255), (data["images"][i], "Disturbed", "gray", 0, 255),
                 (primary[i].reshape(8, 8), "Margin drop", "RdBu_r", -vmax, vmax),
                 (reverse[i].reshape(8, 8), "Observed reversal", "magma", 0, 1),
                 (fields["predicted_reversal"][i].reshape(8, 8), "Predicted reversal", "magma", 0, 1),
                 (fields["modulated_attention"][i].reshape(8, 8), "Modulated attention", "viridis", 0,
                  max(fields["modulated_attention"][i])*1.001))
        for col, (image, title, cmap, lo, hi) in enumerate(items):
            ax = axes[j, col]
            extent = None if col < 2 else (15.5, 111.5, 111.5, 15.5)
            ax.imshow(image, cmap=cmap, vmin=lo, vmax=hi, extent=extent)
            ax.add_patch(Rectangle((xs.start-.5, ys.start-.5), 12, 12, fill=False,
                                   ec="#29eced" if col < 2 else "#3ee8f0", lw=1.2))
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_title(title, fontsize=8)
            if col == 0:
                ax.set_ylabel(tag.replace("_", " "), fontsize=7)
            if col >= 2:
                ax.set_xlabel(f"{lo:.3g} to {hi:.3g}", fontsize=6)
    save(fig, f"p0_{name}_examples")
    return examples


def main():
    logits = load_logits()
    index = logits["index"]
    summaries, table = {}, []
    for j, name in enumerate(CFG["panel_names"]):
        d = panel(name, index)
        y, groups = d["labels"], d["acqs"]
        margin, _, _ = finite_scores(logits["clean"], y)
        masked, _, _ = finite_scores(logits["occluded"], y[:, None])
        contribution = margin[None, :, None] - masked
        base_m, base_rank, base_pred = finite_scores(logits["disturbed"][j], y[:, None])
        restore_m, restore_rank, restore_pred = finite_scores(logits["restored"][j], y[:, None, None])
        raw_recovery, matched_recovery, mod_recovery = (restore_m - base_m[:, None, :]).transpose(2, 0, 1)
        reverse = d["counts"][:, :, 0] / CFG["grid"]["pairs"]
        reset = restore_pred[:, :, 0] == y[:, None]
        base_right = base_pred[:, 0] == y
        geometry = np.indices((8, 8))
        x = np.broadcast_to(geometry[1].ravel(), reverse.shape)
        y_coord = np.broadcast_to(geometry[0].ravel(), reverse.shape)
        dist = np.hypot(x-3.5, y_coord-3.5)*12
        design = np.stack([ranks(v) for v in (d["mean"], d["contrast"], x, y_coord, dist, d["overlap"])], 2)
        fixed = dict(actual_reversal=reverse, predicted_reversal=d["pred_rev"],
                     actual_tie=d["counts"][:, :, 1]/CFG["grid"]["pairs"], predicted_tie=d["pred_tie"],
                     clean_margin=np.broadcast_to(margin[:, None], reverse.shape),
                     disturbed_margin=np.broadcast_to(base_m[:, :1], reverse.shape),
                     box_overlap=d["overlap"], gray_mean=d["mean"], gray_sd=d["contrast"],
                     original_attention=d["attention"], modulated_attention=d["attention_mod"],
                     attention_change=d["attention_mod"]-d["attention"],
                     restoration_margin=raw_recovery,
                     restoration_rank_improvement=base_rank[:, :1]-restore_rank[:, :, 0],
                     prediction_changed=(restore_pred[:, :, 0] != base_pred[:, :1]).astype(float),
                     wrong_to_correct=(~base_right[:, None] & reset).astype(float),
                     wrong_to_correct_given_wrong=np.where(base_right[:, None], np.nan, reset),
                     correct_to_wrong=(base_right[:, None] & ~reset).astype(float),
                     restoration_margin_matched=matched_recovery, restoration_margin_modulated=mod_recovery,
                     modulated_minus_matched_restoration_margin=mod_recovery-matched_recovery)
        links = [("actual_reversal","contribution"), ("predicted_reversal","contribution"),
                 ("original_attention","contribution"), ("modulated_attention","contribution"),
                 ("actual_reversal","restoration_margin"), ("predicted_reversal","restoration_margin"),
                 ("contribution","restoration_margin"), ("actual_reversal","modulated_minus_matched_restoration_margin")]
        result = dict(images=len(y), acquisition_groups=len(np.unique(groups)),
                      clean_top1=float((logits["clean"].argmax(-1)==y).mean()),
                      disturbed_top1=float(base_right.mean()),
                      base_gzero_vs_raw_agreement=float((base_pred[:, 1]==base_pred[:, 0]).mean()))
        masks_ = [type_masks(value, reverse) for value in contribution]
        result["I_positive_and_high_under_both_masks"] = int((masks_[0]["I"] & masks_[1]["I"] &
                                                              (contribution[0]>0) & (contribution[1]>0)).sum())
        for k, replacement in enumerate(P0["replacements"]):
            fields = {**fixed, "contribution":contribution[k],
                      "positive_contribution":(contribution[k]>0).astype(float),
                      "negative_contribution":(contribution[k]<0).astype(float)}
            masks = masks_[k]
            quadrants = {}
            for tag, mask in masks.items():
                quadrants[tag] = {key: ci(per_image(metric, mask), groups) for key, metric in fields.items()}
                quadrants[tag]["fraction"] = ci(mask.mean(1), groups)
                quadrants[tag]["cells"] = int(mask.sum())
                quadrants[tag]["positive_cells"] = int((mask & (contribution[k]>0)).sum())
                for key, row in quadrants[tag].items():
                    if isinstance(row, dict):
                        table.append(dict(panel=name, replacement=replacement, type=tag,
                                          metric=key, cells=int(mask.sum()), **row))
            corrs = {}
            for a, b in links:
                ar, br = ranks(fields[a]), ranks(fields[b])
                corrs[f"{a}_vs_{b}"] = {
                    "within_image": ci(corr(ar, br), groups),
                    "adjusted": ci(corr(adjustment(ar, design), adjustment(br, design)), groups)}
            differences = {f"I_minus_{tag}": ci(per_image(raw_recovery, masks["I"]) -
                                                      per_image(raw_recovery, masks[tag]), groups) for tag in ("II", "III")}
            result[replacement] = dict(quadrants=quadrants, correlations=corrs,
                                       conditional_recovery_differences=differences,
                                       recovery_cv=tracked_cv(fields, design, groups))
            if k == 0:
                result["examples"] = figures(name, d, fields, masks, quadrants, corrs,
                                             dict(index=index, gaussian_contribution=contribution[1], gaussian_masks=masks_[1]))
        categories = [np.select(list(m.values()), list(m.keys()), default="in_between") for m in masks_]
        columns = ["phase1_index", "cell", "x0", "y0", "x1", "y1", "type_mean", "type_lowpass", "D_mean", "D_lowpass", *fixed]
        with gzip.open(RESULTS / f"p0_{name}_cells.csv.gz", "wt", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            for i, idx in enumerate(index):
                for c in range(64):
                    ys, xs = cell_slice(c)
                    writer.writerow([idx, c, xs.start, ys.start, xs.stop, ys.stop, categories[0][i, c],
                                     categories[1][i, c], *contribution[:, i, c], *(value[i, c] for value in fixed.values())])
        summaries[name] = result
    with (RESULTS / "p0_quadrants.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write_json(RESULTS / "p0_summary.json", summaries)
    print("P0 summaries and figures complete", flush=True)


if __name__ == "__main__":
    main()
