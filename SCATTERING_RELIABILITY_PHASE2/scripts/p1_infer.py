"""Same-weight EOC benchmark controls with independent, resumable output batches."""
import csv
import time

import numpy as np

from common import (CFG, FROZEN, RESULTS, ROOT, STAGE7, FrozenModels, digest, panel, read_images,
                    save_npz, source_paths, write_json)

P1 = CFG["p1"]
TARGET = ROOT.parent / "分类整理/最新论文代码整合包/CL-SIPC_按论文顺序资料/04_实验/数据/车辆逐图预测"
G_NAMES = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "Gzero", "Gattn", "Gpool")
L_NAMES = ("L0", "L1", "L2", "L3", "L4")


def target_metadata(scene, root, classes):
    path = TARGET / f"{scene}.csv"
    with path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    n = P1["scenes"][scene]
    assert len(rows) == n and [int(row["index"]) for row in rows] == list(range(n))
    rows.sort(key=lambda row: row["chip_relpath"])
    paths = [root / row["chip_relpath"] for row in rows]
    assert paths == sorted((root / f"test_{scene}").glob("*/*.tif"))
    assert len(set(paths)) == n
    labels = np.asarray([int(row["label_id"]) for row in rows])
    assert all(classes[y] == row["label"] == p.parent.name for y, row, p in zip(labels, rows, paths))
    groups = np.asarray([row["acquisition"] for row in rows])
    return paths, labels, groups


def perturb_maps(maps, scene_i, start, salt):
    count, _, side, _ = maps.shape
    flat = maps.reshape(count, 2, side*side)
    permutations = np.vstack([
        np.random.default_rng(np.random.SeedSequence([CFG["seed"], salt, scene_i, i])).permutation(side*side)
        for i in range(start, start+count)
    ])
    rotate = np.rot90(maps, k=1, axes=(-2, -1)).copy()
    permute = np.take_along_axis(flat, permutations[:, None, :], axis=-1).reshape(maps.shape)
    sort = np.sort(flat, axis=-1)
    assert np.array_equal(np.sort(rotate.reshape(flat.shape), axis=-1), sort)
    assert np.array_equal(np.sort(permute.reshape(flat.shape), axis=-1), sort)
    return rotate, permute


def source_template(model, m1):
    path = RESULTS / "p1_source_templates.npz"
    if path.exists():
        with np.load(path) as archive:
            return archive["template"], float(archive["constant"])
    info = panel(CFG["panel_names"][0], fields=("ids", "labels"))
    model.validate_source_manifest(info)
    ids = source_paths(info["ids"])
    risk = []
    torch = model.torch
    with torch.inference_mode():
        for s in range(0, len(ids), 384):
            images = read_images(ids[s:s+384])
            risk.append(model.stage.s5.compute_m1_fixed_maps_full(images, m1, model.device, CFG["seed"] + s)["Ea_rev"])
    risk = np.concatenate(risk)
    template, constant = risk.mean(0, dtype=np.float64).astype(np.float32), float(risk.mean(dtype=np.float64))
    save_npz(path, template=template, constant=constant, paths=np.asarray([str(p) for p in ids]), risk=risk)
    print(f"Frozen source template computed from {len(ids)} images", flush=True)
    return template, constant


def global_arms(model, pixels, original, rotated, shuffled, template, constant):
    torch = model.torch
    n = len(pixels)
    image_mean = original.mean(axis=1, keepdims=True)
    fixed = np.full(original.shape, constant, dtype=np.float32)
    average = np.broadcast_to(image_mean, original.shape)
    dp_g2, dp_g3 = model.project(fixed), model.project(average)
    eps = max(np.abs(dp_g2).max(), np.abs(dp_g3).max())
    assert eps < 3e-7, eps
    maps = [model.project(r) for r in (original, np.broadcast_to(template, original.shape), rotated, shuffled)]
    group = []
    with torch.inference_mode():
        for s in range(0, n, P1["batch"]):
            sl = slice(s, s+P1["batch"])
            x = model.stage.s2c.prep_batch_x224(pixels[sl], model.device, model.bp224)
            orig, fixed_template, rot, shuf = [torch.from_numpy(v[sl]).to(model.device) for v in maps]
            z = torch.zeros_like(orig)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                stem = model.stem(x)
                raw = model.raw_tail(stem)
                cached = stem.half()
                neutral_tokens = model.sdpa_tail(cached, z)
                zero = model.pool(neutral_tokens, z)
                pool = model.pool(neutral_tokens, orig)
                aligned_tokens = model.sdpa_tail(cached, orig)
                aligned = model.pool(aligned_tokens, orig)
                attn = model.pool(aligned_tokens, z)
                spatial = [model.pool(model.sdpa_tail(cached, v), v) for v in (fixed_template, rot, shuf)]
                # A spatial constant is analytically canceled; use exact zero for G2/G3.
                out = torch.stack([raw, aligned, zero, zero, *spatial, zero, attn, pool])
            group.append(out.float().cpu().numpy()[:, :, model.order])
    return np.concatenate(group, axis=1), float(eps)


def local_arms(model, net, pixels, risk, boxes, scene_i, start):
    torch = model.torch
    stage = model.stage
    crops = stage.s7a.extract_crops_sz_u8(pixels, boxes, 56)
    bandpass = stage.s5.make_bp_mask_56(model.device)
    results = []
    with torch.inference_mode():
        for s in range(0, len(crops), P1["batch"]):
            sl = slice(s, s+P1["batch"])
            x = stage.s7a.build_anti_agc_4ch_sz(torch.from_numpy(crops[sl]).to(model.device), bandpass)
            r = stage.s5.sample_m1_to_crop_7x7(torch.from_numpy(risk[sl]).to(model.device),
                                               torch.from_numpy(boxes[sl]).to(model.device))
            rotated, shuffled = perturb_maps(r.cpu().numpy(), scene_i, start+s, 11)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                spatial = net.layer4(net.layer3(net.layer2(net.layer1(net.stem(x)))))
                vis = net.vis_attn(spatial).reshape(-1, 49)
                strengths = torch.nn.functional.softplus(torch.stack([net.u_rev, net.u_tie]))
                def pool(risk_cells):
                    rr = risk_cells.reshape(-1, 2, 49)
                    dp = rr - rr.mean(dim=-1, keepdim=True)
                    weight = (vis - strengths[0]*dp[:, 0] - strengths[1]*dp[:, 1]).softmax(1)
                    pooled = torch.bmm(spatial.flatten(2), weight.unsqueeze(-1)).squeeze(-1)
                    return net.classifier(net.head_drop(net.head_norm(pooled)))
                z = pool(torch.zeros_like(r))
                a = pool(r)
                r2 = r.mean(dim=(2, 3), keepdim=True).expand_as(r)
                c = pool(r2)
                # Explicit direct-contract checks. Obvious identity kernels still need numerical verification.
                if start == 0 and s == 0:
                    ref, *_ = net(x, r, grl_lambda=0)
                    torch.testing.assert_close(a, ref, rtol=0, atol=0)
                    torch.testing.assert_close(z, c, rtol=0, atol=0)
                    null, *_ = net(x, torch.zeros_like(r), grl_lambda=0)
                    torch.testing.assert_close(z, null, rtol=0, atol=0)
                o = pool(torch.from_numpy(rotated).to(model.device))
                p = pool(torch.from_numpy(shuffled).to(model.device))
            results.append(torch.stack([z, a, c, o, p]).float().cpu().numpy())
    return np.concatenate(results, axis=1)


def main():
    model = FrozenModels()
    torch = model.torch
    torch.set_num_threads(2)
    stage = model.stage
    source_audit = ROOT / "results/p0_input_audit.json"
    assert source_audit.is_file() and (RESULTS / "p0_summary.json").is_file(), "Run and summarize P0 first"
    assert stage.d.base.AUDIT.target_reads == 0
    m1_dir = stage.S2E_DIR / "M1_MLP_v2"
    m1 = stage.s2f.load_frozen_m1_bank(m1_dir, model.device)
    archive = __import__("json").loads((ROOT.parent / CFG["phase1"] / "data_and_model_audit.json").read_text())
    m1_hashes = {str(p): digest(p) for p in m1_dir.iterdir() if p.is_file()}
    assert all(archive["sha256"][p] == h for p, h in m1_hashes.items())
    template, constant = source_template(model, m1)

    seed = P1["local_seed"]
    path = stage.S5_DIR / f"seed{seed}_L3_PairInv_CDAN.pt"
    local_hash = digest(path)
    assert model.parent["checkpoint_hashes"][P1["local_checkpoint_group"]][str(seed)] == local_hash
    local = stage.s5.LocalSIPCNet(num_classes=40, n_domains=5)
    local.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    local.eval().to(model.device)
    cal = model.amendment["locked_calibrations"][P1["calibration_key"]]
    gate = cal["Locked_Gate"]
    data_root = __import__("pathlib").Path(__import__("json").loads((FROZEN / "配置.json").read_text())["amplitude"])
    write_json(RESULTS / "p1_input_audit.json", dict(
        scene_sizes=P1["scenes"], r4_checkpoint_sha256=model.backbone_hash,
        local_checkpoint=str(path), local_checkpoint_sha256=local_hash, m1_sha256=m1_hashes,
        manifest_sha256=model.manifests, calibration=cal, source_mean=constant,
        global_constant_identity="G2 and G3 have zero spatial effect after interior-weighted centering. Grouped logits use exact zero.",
        local_constant_identity="L2 is analytically and numerically equivalent to L0 after within-crop centering.",
        scope="Previously evaluated benchmark; target labels consumed only as archived evaluation metadata."
    ))
    t0 = time.monotonic()
    for scene_i, (scene, n) in enumerate(P1["scenes"].items()):
        paths, labels, groups = target_metadata(scene, data_root, model.classes)
        cache_path = STAGE7 / f"cache_stage7b_target_{scene}.npz"
        with np.load(cache_path, allow_pickle=False) as archive:
            cached = {key: archive[key].astype(np.float32) for key in
                      ("L_r4", "Lg_m1", "px_p2", "py_p2", "rl_p2", "re_p2", f"s{seed}_s5l3_p2")}
        archive_coverage = np.array_equal(cached["L_r4"].shape, (n, 40))
        assert archive_coverage
        boxes = stage.s7a.peaks_to_boxes_sz(cached["px_p2"], cached["py_p2"], 56)
        for start in range(0, n, P1["chunk_images"]):
            end = min(start+P1["chunk_images"], n)
            sl = slice(start, end)
            dest = RESULTS / "p1_batches" / f"{scene}_{start:05d}.npz"
            if dest.exists():
                with np.load(dest) as existing:
                    np.testing.assert_array_equal(existing["paths"], [p.relative_to(data_root).as_posix() for p in paths[sl]])
                continue
            images = read_images(paths[sl])
            with torch.inference_mode():
                cloud = stage.s5.compute_m1_fixed_maps_full(images, m1, model.device, CFG["seed"] + scene_i*100000 + start)
            maps = np.stack((cloud["Ea_rev"], cloud["Ea_tie"]), axis=1).reshape(-1, 2, 8, 8)
            rot, perm = perturb_maps(maps, scene_i, start, 5)
            g, constant_error = global_arms(model, images, cloud["Ea_rev"], rot[:, 0].reshape(-1,64),
                                          perm[:, 0].reshape(-1,64), template, constant)
            ll = local_arms(model, local, images, cloud["m1_2ch"], boxes[sl], scene_i, start)
            fused = np.stack([stage.s6.fuse_2branch_relgate(
                cached["Lg_m1"][sl], a, cached["re_p2"][sl], cached["rl_p2"][sl],
                cal["T_g"], cal["T_l"], gate["a0"], gate["br"], gate["bu"], True) for a in ll])
            assert np.isfinite(g).all() and np.isfinite(ll).all() and np.isfinite(fused).all()
            ref = np.stack([cached["L_r4"][sl], cached["Lg_m1"][sl], cached[f"s{seed}_s5l3_p2"][sl]])
            aligned = np.stack([g[0], g[1], ll[1]])
            save_npz(dest, glob=g, local=ll, fused=fused, labels=labels[sl], groups=groups[sl],
                     paths=np.asarray([p.relative_to(data_root).as_posix() for p in paths[sl]]),
                     boxes=boxes[sl], evaluated_risk=cloud["m1_2ch"],
                     constant_center_max=constant_error,
                     archive_agreement=(ref.argmax(-1)==aligned.argmax(-1)).sum(1),
                     archive_abs_logit_diff_sum=np.abs(ref-aligned).sum(axis=(1, 2)),
                     archive_abs_logit_diff_max=np.abs(ref-aligned).max(axis=(1, 2)))
            print(f"P1 {scene} {end}/{n} | {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
