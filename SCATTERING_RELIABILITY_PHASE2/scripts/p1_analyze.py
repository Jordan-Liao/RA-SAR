"""Paired global/local comparisons, stratified by scene and acquisition."""
import csv
import gzip

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CFG, RESULTS, ROOT, finite_scores, write_json
from p1_infer import G_NAMES, L_NAMES

P1 = CFG["p1"]


def load_scenes():
    result = {}
    for scene, n in P1["scenes"].items():
        files = sorted((RESULTS/"p1_batches").glob(f"{scene}_*.npz"))
        expected = int(np.ceil(n/P1["chunk_images"]))
        assert len(files) == expected, (scene, len(files), expected)
        chunks = []
        for path in files:
            with np.load(path, allow_pickle=False) as archive:
                chunks.append({k: archive[k] for k in ("glob", "local", "fused", "labels", "groups",
                              "paths", "archive_agreement", "archive_abs_logit_diff_sum",
                              "archive_abs_logit_diff_max", "constant_center_max")})
        data = {k: np.concatenate([chunk[k] for chunk in chunks], axis)
                for k, axis in (("glob", 1), ("local", 1), ("fused", 1), ("labels", 0), ("groups", 0), ("paths", 0))}
        counts = np.asarray([chunk["archive_agreement"] for chunk in chunks])
        data["archive_prediction_agreement"] = (counts.sum(0)/n).tolist()
        data["archive_mean_absolute_logit_difference"] = (
            np.asarray([chunk["archive_abs_logit_diff_sum"] for chunk in chunks]).sum(0)/(n*40)).tolist()
        data["archive_max_absolute_logit_difference"] = np.max(
            [chunk["archive_abs_logit_diff_max"] for chunk in chunks], axis=0).tolist()
        data["constant_center_max"] = max(float(chunk["constant_center_max"]) for chunk in chunks)
        assert data["glob"].shape == (len(G_NAMES), n, 40)
        assert data["local"].shape == data["fused"].shape == (len(L_NAMES), n, 40)
        assert len(set(data["paths"])) == n
        assert len(np.unique(data["groups"])) == {"factory":192,"urban":288,"woodland":96}[scene]
        for left, right in ((2, 7), (3, 7)):
            np.testing.assert_array_equal(data["glob"][left], data["glob"][right])
        result[scene] = data
    return result


class Bootstrap:
    def __init__(self, data):
        self.groups = {}
        for i, (scene, values) in enumerate(data.items()):
            count, inv = np.unique(values["groups"], return_inverse=True)
            size = np.bincount(inv)
            rng = np.random.default_rng(np.random.SeedSequence([CFG["seed"], 7, i]))
            indices = rng.integers(len(count), size=(CFG["bootstrap_draws"], len(count)))
            self.groups[scene] = (inv, size, indices)

    def summary(self, by_scene):
        rows, norm, numer, means, sizes = {}, [], [], [], []
        for scene, values in by_scene.items():
            inv, size, idx = self.groups[scene]
            assert len(values) == len(inv)
            denom = size[idx].sum(1)
            total = np.bincount(inv, weights=values)[idx].sum(1)
            point = float(np.mean(values))
            rows[scene] = self.entry(point, total/denom, len(values), len(size))
            means.append(point)
            norm.append(denom)
            numer.append(total)
            sizes.append(len(values))
        n, groups_total = sum(sizes), sum(len(v[1]) for v in self.groups.values())
        rows["sample_weighted"] = self.entry(np.average(means, weights=sizes),
                                            np.sum(numer, axis=0)/np.sum(norm, axis=0), n, groups_total)
        rows["equal_scene"] = self.entry(np.mean(means), (np.asarray(numer)/np.asarray(norm)).mean(0), n, groups_total)
        return rows

    @staticmethod
    def entry(mean, boot, n, groups):
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return dict(mean=float(mean), lo=float(lo), hi=float(hi), n=n, groups=groups)


def summary_fig(summary):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.5), layout="constrained")
    color = ("#364e7a", "#b46d41", "#427772")
    for j, (branch, ax) in enumerate(zip(("global", "local", "fused"), axes)):
        contrasts = summary[branch]["contrasts"]
        keys = [key for key in contrasts if key.startswith(("G1-", "L1-"))]
        for i, key in enumerate(keys):
            row = contrasts[key]["top1_diff"]["equal_scene"]
            center, lo, hi = (100*row[k] for k in ("mean","lo","hi"))
            ax.errorbar(center, i, xerr=[[max(0,center-lo)],[max(0,hi-center)]],
                        fmt="o", ms=4.5, color=color[j], capsize=2.5)
        ax.set_yticks(np.arange(len(keys)), keys)
        ax.invert_yaxis()
        ax.axvline(0, color=".5", lw=.7)
        ax.set(title=branch.capitalize(), xlabel="Paired Top-1 difference (pp)")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(ROOT/"figures/p1_same_weight_contrasts.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    scenes = load_scenes()
    bootstrap = Bootstrap(scenes)
    expected_pairs = {
        "global": ([("G1", v) for v in ("G0","G2","G3","G4","G5","G6","Gzero","Gattn","Gpool")]
                   + [("Gattn","Gzero"), ("Gpool","Gzero"), ("Gzero","G0")]),
        "local": [("L1", v) for v in ("L0","L2","L3","L4")],
        "fused": [("L1", v) for v in ("L0","L2","L3","L4")],
    }
    out, rows, pred_fields = {}, [], {}
    for branch, key, names in (("global","glob",G_NAMES), ("local","local",L_NAMES), ("fused","fused",L_NAMES)):
        metrics = {}
        for scene, data in scenes.items():
            margin, rank, pred = finite_scores(data[key], data["labels"])
            metrics[scene] = dict(margin=margin, pred=pred, correct=(pred==data["labels"]).astype(float))
        pred_fields[branch] = metrics
        arms, contrasts = {}, {}
        reference = "G0" if branch == "global" else "L0"
        for i, name in enumerate(names):
            arms[name] = dict(top1=bootstrap.summary({s:a["correct"][i] for s,a in metrics.items()}),
                              margin=bootstrap.summary({s:a["margin"][i] for s,a in metrics.items()}),
                              prediction_changed_from_baseline=bootstrap.summary(
                                  {s:a["pred"][i]!=a["pred"][names.index(reference)] for s,a in metrics.items()}))
        for a, b in expected_pairs[branch]:
            i, j = names.index(a), names.index(b)
            contrasts[f"{a}-{b}"] = dict(
                top1_diff=bootstrap.summary({s:x["correct"][i]-x["correct"][j] for s,x in metrics.items()}),
                margin_diff=bootstrap.summary({s:x["margin"][i]-x["margin"][j] for s,x in metrics.items()}),
                prediction_changed=bootstrap.summary({s:x["pred"][i]!=x["pred"][j] for s,x in metrics.items()}),
                rescued=bootstrap.summary({s:(x["correct"][i]==1)&(x["correct"][j]==0) for s,x in metrics.items()}),
                harmed=bootstrap.summary({s:(x["correct"][i]==0)&(x["correct"][j]==1) for s,x in metrics.items()}))
        out[branch] = dict(arms=arms, contrasts=contrasts)
        for group, items in out[branch].items():
            for comparison, stat in items.items():
                for endpoint, scoped in stat.items():
                    for scope, row in scoped.items():
                        rows.append(dict(branch=branch, table=group, arm_or_contrast=comparison,
                                         metric=endpoint, scope=scope, **row))
    out["archive_checks"] = {s:{k:x[k] for k in ("archive_prediction_agreement","archive_mean_absolute_logit_difference",
                                                 "archive_max_absolute_logit_difference","constant_center_max")}
                             for s,x in scenes.items()}
    with (RESULTS/"p1_top1_margin_contrasts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with gzip.open(RESULTS/"p1_predictions.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        arm_names = [(b, a) for b, arm in (("global", G_NAMES), ("local", L_NAMES), ("fused", L_NAMES)) for a in arm]
        writer.writerow(["scene", "path", "acquisition", "label", *(f"{b}_{a}_{e}" for b,a in arm_names for e in ("pred","margin"))])
        for scene, data in scenes.items():
            block = np.concatenate([np.stack([pred_fields[b][scene]["pred"],pred_fields[b][scene]["margin"]], axis=2)
                                    for b in pred_fields], axis=0).transpose(1,0,2).reshape(len(data["paths"]), -1)
            for row, p, g, y in zip(block, data["paths"], data["groups"], data["labels"]):
                writer.writerow([scene,p,g,y,*row.tolist()])
    write_json(RESULTS/"p1_summary.json", out)
    summary_fig(out)
    print("P1 grouped summaries and figure complete", flush=True)


if __name__ == "__main__":
    main()
