#!/usr/bin/env python3
"""Paired six-view experiment utilities (NumPy only). No inference or training.

Import six_views(a, b, protected) on 2-D uint8 arrays after rendering B ONCE
with its protected pixels copied from A. Return float32, shape [6,H,W],
intensity range [0,255]. Scale all six identically after this step.

For each fixed model architecture, protocol and scale, save one .npz:
  logits  [n_train_seeds,n_draws,n_chips,6,n_classes], raw logits
  views   1-D Unicode array of ['A','B','C','D','E','F']
  ids     [n_chips], unique Unicode IDs
  groups  [n_chips], acquisition group OR source aircraft scene
  labels  [n_chips], integer class labels, zero based
  seeds   [n_train_seeds], draw_ids [n_draws], each unique
No array may be dtype object. All views must be in corresponding order.
Usage: python paired_factorial.py --self-test
       python paired_factorial.py scores.npz --out estimates.csv
The intervals condition on the trained models and generated views.
No designation of statistical independence follows from this script.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

ORDER = tuple("ABCDEF")
GAIN = 0.60
LUT = np.rint(GAIN * np.arange(256, dtype=np.float64)).astype(np.uint8)


def six_views(a, b, protected):
    """A and the already composited B. No auto-gain, no second disturbance."""
    a, b, m = map(np.asarray, (a, b, protected))
    if a.ndim != 2 or a.shape != b.shape or a.shape != m.shape:
        raise ValueError("Require aligned 2-D arrays of equal size")
    if m.dtype != np.bool_ or not m.any() or m.all():
        raise ValueError("Protected mask must be boolean, nonempty and partial")
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise TypeError("Pass actual uint8 chips before any model transform")
    np.testing.assert_array_equal(a[m], b[m], err_msg="B changed a protected pixel")
    e = (a.astype(np.float64) * GAIN).astype(np.float32)
    f = (b.astype(np.float64) * GAIN).astype(np.float32)
    v = np.stack([a, b, LUT[a], LUT[b], e, f]).astype(np.float32)
    np.testing.assert_array_equal(v[::2, m], v[1::2, m])
    np.testing.assert_array_equal(np.rint(v[4:]), v[2:4])
    return v


def contrasts(values):
    """Input shape (...,6). Output is paired at chip level."""
    if values.shape[-1] != 6:
        raise ValueError("Expected six views")
    a, b, c, d, e, f = np.moveaxis(values.astype(np.float64), -1, 0)
    ans = dict(zip(ORDER, (a, b, c, d, e, f)))
    ans.update({
        "B-A": b-a, "D-C": d-c, "C-A": c-a, "D-B": d-b,
        "clutter_mean": ((b-a)+(d-c))/2,
        "mapping_mean": ((c-a)+(d-b))/2,
        "I_total": (d-c)-(b-a),
        "F-E": f-e, "E-A": e-a, "F-B": f-b,
        "C-E": c-e, "D-F": d-f,
        "I_gain": (f-e)-(b-a),
        "I_round_given_gain": (d-c)-(f-e)
    })
    np.testing.assert_allclose(ans["I_total"], ans["I_gain"]+ans["I_round_given_gain"],
                               atol=1e-10, rtol=1e-10)
    return ans


def paired_stats(v, groups, draws, seed):
    """v [chip,metric]. Resample whole groups, retaining chip weights."""
    _, g = np.unique(groups, return_inverse=True)
    count = np.bincount(g)
    ng = len(count)
    if ng < 2 or len(g) != len(v) or draws < 1:
        raise ValueError("Need at least two groups and one bootstrap draw")
    sums = np.zeros((ng, v.shape[1]), dtype=np.float64)
    np.add.at(sums, g, v)
    rng = np.random.default_rng(seed)
    reps = np.empty((draws, v.shape[1]), dtype=np.float64)
    for lo in range(0, draws, 256):
        n = min(256, draws-lo)
        frequencies = rng.multinomial(ng, np.full(ng, 1.0/ng), size=n)
        reps[lo:lo+n] = (frequencies @ sums) / (frequencies @ count)[:, None]
    return np.stack([v.mean(axis=0), *np.quantile(reps, [0.025, 0.975], axis=0)]).T


def flatten_keys(a, name, n, unique=False):
    x = np.asarray(a)
    if x.shape != (n,) or x.dtype.kind not in "iUSu":
        raise ValueError("Invalid ID array " + name)
    if unique and len(np.unique(x)) != n:
        raise ValueError("Duplicate " + name)
    if any(str(k).strip().lower() in ("", "none", "nan") for k in x.astype(str)):
        raise ValueError("Missing " + name)
    return x.astype(str)


def analyze(pack, draws=10000, bootstrap_seed=20270111):
    raw = np.asarray(pack["logits"])
    if raw.ndim != 5 or raw.shape[3] != 6 or min(raw.shape) < 1 or raw.shape[4] < 2:
        raise ValueError("Expected logits [model seed,draw,chip,6,class]")
    if raw.dtype.kind != "f" or not np.isfinite(raw).all():
        raise ValueError("Require finite floating-point logits")
    s, r, n, _, k = raw.shape
    if tuple(flatten_keys(pack["views"], "views", 6, True)) != ORDER:
        raise ValueError("Use ABCDEF order")
    seeds = flatten_keys(pack["seeds"], "seeds", s, True)
    if "all" in seeds:
        raise ValueError("The seed name 'all' is reserved")
    flatten_keys(pack["draw_ids"], "draw_ids", r, True)
    flatten_keys(pack["ids"], "ids", n, True)
    groups = flatten_keys(pack["groups"], "groups", n)
    y = np.asarray(pack["labels"])
    if y.shape != (n,) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= k:
        raise ValueError("Expected integer class IDs in [0,K)")
    y = y.astype(np.int64)
    pred = raw.argmax(axis=-1)
    correct = pred == y[None, None, :, None]
    # Compute per-example margins before averaging seeds or perturbations.
    margin = np.empty_like(correct, dtype=np.float64)
    for j in range(s):
        for h in range(r):
            z = raw[j,h].astype(np.float64, copy=True)
            tt = z[np.arange(n), :, y].copy()
            z[np.arange(n), :, y] = -np.inf
            margin[j,h] = tt - z.max(axis=-1)
    metrics = {}
    for endpoint, x in (("top1", correct), ("margin", margin)):
        # Conditions have units %, contrasts pp. All margins are in logit units.
        scale = 100. if endpoint=="top1" else 1.
        for name, val in contrasts(x.mean(axis=1, dtype=np.float64)*scale).items():
            unit = ("percent" if name in ORDER else "pp") if endpoint=="top1" else "logits"
            metrics[(endpoint, name, unit)] = val
    for i, j in ((0,1),(0,2),(2,3),(1,3)):
        before, after = correct[...,i], correct[...,j]
        for name, mask in (("correct_to_wrong", before & ~after),
                           ("wrong_to_correct", ~before & after),
                           ("prediction_changed", pred[...,i]!=pred[...,j])):
            metrics[(name, ORDER[i]+"_to_"+ORDER[j], "percent_all")] = 100*mask.mean(axis=1)
    scores = np.stack(list(metrics.values()), axis=-1)
    rows = []
    for key, chip_scores in [("all", scores.mean(axis=0))] + list(zip(seeds, scores)):
        estimates = paired_stats(chip_scores, groups, draws, bootstrap_seed)
        for (endpoint, contrast, unit), (mean, low, high) in zip(metrics, estimates):
            rows.append(dict(seed=key, endpoint=endpoint, contrast=contrast, units=unit,
                             estimate=float(mean), ci025=float(low), ci975=float(high),
                             n_chips=n, n_groups=len(np.unique(groups)), n_draws=r,
                             n_models=s if key=="all" else 1, n_boot=draws, boot_seed=bootstrap_seed))
    return rows


def self_test():
    a = np.arange(256, dtype=np.uint8).reshape(16,16)
    m = np.zeros_like(a,dtype=bool)
    m[4:12,4:12] = True
    b = np.where(m, a, 255-a).astype(np.uint8)
    v = six_views(a,b,m)
    assert len(np.unique(LUT)) == 154 and v[4,0,1] != v[2,0,1]
    try:
        six_views(a, 255-a, m)
    except AssertionError:
        pass
    else:
        raise RuntimeError("Core mismatch was not detected")
    np.testing.assert_allclose(contrasts(np.array([4896,4522,4881,4567,12,12])/4896*100)
                               ["I_total"], 60/4896*100)
    # Unequal group sizes and no between-chip variation in the correct reference.
    y = np.array([0,1,0,1,1])
    scores = np.zeros((2,3,5,6,2), np.float32)
    for i, yi in enumerate(y):
        scores[:,:,i,:,yi] = 1
    scores[:,:,0,1,0] = -2
    scores[0,:,1,1,1] = -2
    scores[:,:,2,5,0] = -1
    d = dict(logits=scores, labels=y, views=np.array(list(ORDER)), ids=np.arange(5),
             groups=np.array([1,1,2,2,2]), seeds=np.array([97,98]), draw_ids=np.arange(3))
    rows = analyze(d, draws=1000)
    base = {(x["endpoint"],x["contrast"]):x for x in rows if x["seed"]=="all"}
    for key, expected in [(("top1","I_total"),30.),(("top1","I_gain"),10.),
                          (("margin","I_total"),.9),(("top1","I_round_given_gain"),20.),
                          (("correct_to_wrong","A_to_B"),30.)]:
        np.testing.assert_allclose(base[key]["estimate"],expected)
    ci = base["top1","I_total"]
    np.testing.assert_allclose([ci["ci025"],ci["ci975"]],[0.,75.])
    assert analyze(d,draws=1000)==rows
    print("Self-test passed: masks, LUT, pairing, unequal clusters, margins and contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=Path("estimates.csv"))
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20270111)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.input:
        with np.load(args.input, allow_pickle=False) as file:
            result = analyze(file,args.bootstrap,args.seed)
        with args.out.open("x", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(result[0].keys()))
            writer.writeheader()
            writer.writerows(result)
        print(args.out)
    else:
        parser.error("Supply an NPZ or use --self-test")

