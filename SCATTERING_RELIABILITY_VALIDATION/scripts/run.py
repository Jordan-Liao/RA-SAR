"""Frozen-model source panels and 2x2 intervention. Paths are recorded in configs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
CFG = json.loads((ROOT / "configs/frozen.json").read_text())
sys.path[:0] = [str(REPO / "CL-SIPC/代码"), str(REPO / "release_sample_last_asc/sar_last_stage1")]

from fixed_core_attribution import Evaluator
from sar_last_aggregation import stability_score


def counts(stage, a, b):
    ca, cb = [stage.d.cell_array(img).astype(np.int16) for img in (a, b)]
    d0, d1 = [c[:, stage.d.PAIR_I] - c[:, stage.d.PAIR_J] for c in (ca, cb)]
    rev = ((np.sign(d0) * np.sign(d1)) < 0).sum(axis=1)
    old_tie = (d0 == 0).sum(axis=1)
    new_tie = ((d0 != 0) & (d1 == 0)).sum(axis=1)
    persistent_tie = ((d0 == 0) & (d1 == 0)).sum(axis=1)
    return np.stack((rev, old_tie + new_tie, old_tie, new_tie, persistent_tie), axis=1)


def overlap(boxes):
    start = 16 + np.arange(8) * 12
    x0, y0, x1, y1 = np.asarray(boxes).T
    w = np.clip(np.minimum(x1[:, None] + 1, start + 12) - np.maximum(x0[:, None], start), 0, 12)
    h = np.clip(np.minimum(y1[:, None] + 1, start + 12) - np.maximum(y0[:, None], start), 0, 12)
    return (h[:, :, None] * w[:, None, :]).reshape(-1, 64) / 144


def make_pack(evaluator, clean, labels, boxes, pols, ids, acqs):
    keys = [k for k in evaluator.ms["one_to_one_keys"] if k[1:] in evaluator.ms["test_acqs"]]
    assert np.array_equal(pols.reshape(-1, 4), np.tile(evaluator.stage.d.POL, (len(keys), 1)))
    assert np.array_equal(acqs[::4], ["|".join(map(str, k[1:])) for k in keys])
    assert np.array_equal(labels[::4], [evaluator.class_to_idx[k[0]] for k in keys])
    centers = [tuple(b) for b in boxes[::4]]
    return {"keys": keys, "tifs": clean.reshape(-1, 4, 128, 128), "lbls": labels[::4],
            "boxes": centers, "usable_donor": [evaluator.stage.s2c.native_has_usable_donor_strip(b) for b in centers]}


def capture(evaluator, imgs):
    enc = evaluator.models["r4_enc"]
    captures = []
    handle = enc.blocks[CFG["feature_block"]].register_forward_hook(
        lambda _, inputs, output: captures.append(output.detach().cpu())
    )
    try:
        attn, _, cache = evaluator.clean_pass(imgs)
    finally:
        handle.remove()
    features = torch.cat(captures)
    assert features.shape == (len(imgs), 196, 512)
    return attn, cache, features


@torch.no_grad()
def compute(evaluator, clean, disturbed, matrix):
    chunk = CFG["batch_chunk"]
    s = evaluator.stage
    acc = {}
    for start in range(0, len(clean), chunk):
        a, b = clean[start:start+chunk], disturbed[start:start+chunk]
        _, _, fa = capture(evaluator, a)
        attention, cache, fb = capture(evaluator, b)
        cloud = s.s5.compute_m1_fixed_maps_full(b, evaluator.models["m1_bank"], evaluator.device, CFG["seed"])
        _, attn_mod = evaluator.modulate(cache, cloud["Ea_rev"], np.zeros(len(b), dtype=np.int64))
        fields = {
            "pred_rev": cloud["Ea_rev"],
            "pred_tie": cloud["Ea_tie"],
            "attention": attention.reshape(-1, 196) @ matrix,
            "attention_mod": attn_mod.reshape(-1, 196) @ matrix,
            "counts": np.stack([counts(s, x, y) for x, y in zip(a, b)]),
        }
        cells = np.stack([s.d.cell_array(img) for img in b]).astype(np.float32)
        fields.update(mean=cells.mean(-1), contrast=cells.std(-1))
        fa, fb = [f.to(evaluator.device, torch.float32) for f in (fa, fb)]
        votes = torch.zeros_like(fb[:, :, 0])
        selected = stability_score(fb).topk(CFG["last_k"], dim=1).indices.flatten(1)
        votes.scatter_add_(1, selected, torch.ones_like(selected, dtype=votes.dtype))
        def to_grid(values):
            return values.cpu().numpy() @ matrix
        fields.update(
            norm=to_grid(torch.linalg.vector_norm(fb, dim=-1)),
            last_votes=to_grid(votes / fb.size(-1)),
            cosine=to_grid(torch.nn.functional.cosine_similarity(fa, fb, dim=-1)),
            drift=to_grid(torch.linalg.vector_norm(fb-fa, dim=-1) /
                          torch.linalg.vector_norm(fa, dim=-1).clamp_min(1e-8)),
        )
        for key, value in fields.items():
            assert np.isfinite(value).all(), key
            acc.setdefault(key, []).append(value)
        print(f"panel {start+len(a)}/{len(clean)}", flush=True)
    return {k: np.concatenate(v) for k,v in acc.items()}


def panels(evaluator, clean, labels, acqs, pols, ids, boxes):
    s = evaluator.stage
    pack = make_pack(evaluator, clean, labels, boxes, pols, ids, acqs)
    w, mi = s.s4a.build_shifted_cell_to_token_projection(0, 0)
    np.testing.assert_allclose(w.sum(1), mi)
    np.testing.assert_allclose(w.sum(), 168**2/16**2, atol=0.01)
    matrix = w / w.sum(axis=0)
    np.testing.assert_allclose(matrix.sum(axis=0), np.ones(64), atol=1e-6)
    np.testing.assert_allclose(np.ones((1, 196),np.float32) @ matrix, np.ones((1,64)), atol=1e-6)
    assert w[:14].sum() == 0 and w[-14:].sum() == 0
    ov = overlap(boxes)
    np.testing.assert_allclose(overlap([[16, 16, 27, 27]])[0, :2], [1, 0])
    for name, (family, seed_offset) in CFG["panels"].items():
        panel = s.s4a.build_source_panel_with_shift(pack, family, 0, seed_offset)
        np.testing.assert_array_equal(panel["lbls"], labels)
        np.testing.assert_array_equal(panel["acqs"], acqs)
        fields = compute(evaluator, clean, panel["imgs"], matrix)
        np.savez_compressed(ROOT / f"results/{name}.npz", **fields, images=panel["imgs"],
                            labels=labels, acqs=acqs, pols=pols, ids=ids, boxes=boxes, overlap=ov)
        print(f"saved {name}", flush=True)


def factorial(evaluator, clean, labels, acqs, pols, ids, boxes):
    s = evaluator.stage
    chunks, centers, factors, inside_factors = [], [], [], []
    x = np.arange(256) / 255
    params = CFG["shared_lut"]
    lut = np.clip(np.rint(255 * (params["gain"] * x**params["exponent"] + params["offset"])), 0, 255).astype(np.uint8)
    assert np.all(lut[1:] >= lut[:-1])
    for start in range(0, len(clean), CFG["batch_chunk"]):
        a = clean[start:start+CFG["batch_chunk"]]
        ca = evaluator.clean_pass(a)
        b, core = evaluator.perturb(a, ca[0], np.arange(start, start+len(a)))
        c, d = lut[a], lut[b]
        ids4 = [a, b, c, d]
        logits = [evaluator.score(imgs, ca if k==0 else None)[0] for k,imgs in enumerate(ids4)]
        centers.append(core)
        chunks.append(np.stack(logits))
        stage_counts = []
        stage_inside = []
        r, col = np.indices((8, 8))
        x0 = 16+12*col.ravel()
        y0 = 16+12*r.ravel()
        for imgs in ids4:
            stage_counts.append(np.stack([counts(s, img_a, img_b) for img_a,img_b in zip(a,imgs)]))
            sub = []
            for i, (xl, yl, xr, yr) in enumerate(core):
                assert np.array_equal(c[i,yl:yr,xl:xr], d[i,yl:yr,xl:xr])
                good = (x0>=xl)&(x0+12<=xr)&(y0>=yl)&(y0+12<=yr)
                sub.append(stage_counts[-1][i,good].sum(0)/(340*good.sum()))
            stage_inside.append(sub)
        factors.append(np.asarray(stage_counts).mean(axis=2)/340)
        inside_factors.append(np.asarray(stage_inside))
        print(f"factorial {start+len(a)}/{len(clean)}", flush=True)
    np.savez_compressed(ROOT / "results/factorial.npz", logits=np.concatenate(chunks, axis=3),
                        labels=labels, acqs=acqs, ids=ids, pols=pols, boxes=boxes,
                        cores=np.concatenate(centers), rates=np.concatenate(factors, axis=1),
                        core_rates=np.concatenate(inside_factors, axis=1), lut=lut)
    with np.load(Path(CFG["historical_fixed_core"])/"paired_predictions.npz") as old:
        np.testing.assert_array_equal(old["ids"], ids)
    print("Factorial data saved", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("panels", "factorial"))
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    evaluator = Evaluator(Path(CFG["frozen_run"]))
    inputs = evaluator.load_test()
    if args.mode == "panels":
        panels(evaluator, *inputs)
    else:
        factorial(evaluator, *inputs)
    assert evaluator.stage.d.base.AUDIT.target_reads == 0
    print(f"DONE {args.mode} source-only", flush=True)


if __name__ == "__main__":
    main()
