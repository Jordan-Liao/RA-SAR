"""Read-only access to the frozen CL-SIPC models and Phase I inputs."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/frozen.json").read_text())
PHASE1 = ROOT.parent / CFG["phase1"]
FROZEN = Path(CFG["frozen_run"])
STAGE7 = FROZEN / "代码/stage2_atr/stage7_final_source_locked_20261128"
SOURCE = Path(json.loads((FROZEN / "配置.json").read_text())["amplitude"]) / "train"
RESULTS = ROOT / "results"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def save_npz(path, **fields):
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **fields)
    tmp.replace(path)


def read_images(paths):
    result = np.empty((len(paths), 128, 128), dtype=np.uint8)
    for i, value in enumerate(paths):
        with Image.open(value) as image:
            array = np.asarray(image)
            assert array.shape == (128, 128) and array.dtype == np.uint8, value
            result[i] = array
    return result


def source_paths(ids):
    paths = [Path(value).with_suffix(".tif") for value in ids]
    assert all(path.resolve().is_relative_to(SOURCE.resolve()) for path in paths)
    return paths


def panel(name, image_rows=None, fields=None):
    with np.load(PHASE1 / "results" / f"{name}.npz", allow_pickle=False) as src:
        keys = src.files if fields is None else fields
        return {key: (src[key] if image_rows is None else src[key][image_rows]) for key in keys}


def verify_inputs():
    archive = json.loads((PHASE1 / "data_and_model_audit.json").read_text())
    checked = {}
    for rel in (f"results/{name}.npz" for name in CFG["panel_names"]):
        path = PHASE1 / rel
        checked[str(path)] = digest(path)
        assert checked[str(path)] == archive["final_artifact_sha256"][rel], path
    for path in [Path(json.loads((FROZEN / "配置.json").read_text())["backbone"]),
                 *(STAGE7.glob("stage7_pre_target*.json"))]:
        checked[str(path)] = digest(path)
        assert checked[str(path)] == archive["sha256"][str(path)], path
    manifest = json.loads((FROZEN / "代码哈希.json").read_text())
    for rel, expected in manifest.items():
        path = FROZEN / "代码" / rel
        checked[str(path)] = digest(path)
        assert checked[str(path)] == expected, path
    return checked


def finite_scores(scores, labels):
    labels = np.broadcast_to(labels, scores.shape[:-1])
    true = np.take_along_axis(scores, labels[..., None], axis=-1)[..., 0]
    guess = scores.argmax(axis=-1)
    # The class index breaks exact ties consistently with argmax.
    ranks = 1 + (scores > true[..., None]).sum(-1)
    ranks += ((scores == true[..., None]) & (np.arange(scores.shape[-1]) < labels[..., None])).sum(-1)
    wrong = np.where(np.arange(scores.shape[-1]) == labels[..., None], -np.inf, scores).max(-1)
    return true - wrong, ranks, guess


class FrozenModels:
    def __init__(self):
        import torch

        sys.path.insert(0, str(STAGE7))
        import stage7b_oneshot_frozen_target_eval as stage

        self.torch = torch
        self.stage = stage
        self.device = torch.device("cuda")
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(CFG["seed"])
        self.parent, self.amendment, *self.manifests = stage.verify_pre_target_manifests()
        master = stage.d.base.build_master_split(np.random.default_rng(CFG["split_seed"]))
        self.classes = sorted({record["cls"] for record in master["mat_records"]})
        self.order = stage.s4a.build_sorted_to_tid(master, self.classes)
        self.model, self.backbone_hash = stage.s4a.load_frozen_lean_r4(self.device)
        assert self.backbone_hash == self.parent["r4_checkpoint_sha256"]
        self.bp224 = stage.s2c.make_bp_mask_224(self.device, 0.02, 0.30)
        self.attention_beta = CFG["p1"]["attention_beta"]
        self.pool_beta = CFG["p1"]["pool_beta"]

    def validate_source_manifest(self, info):
        assert self.stage.d.base.AUDIT.target_reads == 0
        for path, label in zip(source_paths(info["ids"]), info["labels"]):
            assert path.parent.name == self.classes[label], str(path)

    def project(self, risk):
        zeros = np.zeros(len(risk), dtype=np.int64)
        return self.stage.s4a.project_and_center_rev_maps(risk.reshape(-1, 64), zeros, zeros)

    def stem(self, pixels):
        model = self.model
        x = model.patch_embed(pixels)
        for layer in model.blocks[:-model.num_main_blocks]:
            x = layer(x)
        x = x[..., 0, 0, :]
        if model.ape:
            x = x + model.absolute_pos_embed
        return model.pos_drop(x)

    def raw_tail(self, stem):
        model = self.model
        x = stem
        for layer in model.blocks[10:]:
            x = layer(x, None, None)
        return model.head(model.fc_norm(x.mean(dim=1)))

    def sdpa_tail(self, cached_stem, attention_dp):
        torch = self.torch
        x = cached_stem
        key_bias = (-self.attention_beta * attention_dp)[:, None, None, :]
        forward = self.stage.s3a.SIPCHiViT_v3A._forward_block_sdpa
        for layer in self.model.blocks[10:]:
            x = forward(layer, x, key_bias)
        return x

    def pool(self, tokens, risk_dp):
        weight = (-self.pool_beta * risk_dp).softmax(dim=1).to(tokens.dtype)
        h = (tokens * weight.unsqueeze(-1)).sum(dim=1)
        return self.model.head(self.model.fc_norm(h))

    def cells(self, images, batch, risk_dp=None):
        """Inference consumes pixels and optional projected risk only."""
        torch = self.torch
        output = []
        with torch.inference_mode():
            for start in range(0, len(images), batch):
                stop = start + batch
                pixels = self.stage.s2c.prep_batch_x224(images[start:stop], self.device, self.bp224)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    stem = self.stem(pixels)
                    outcomes = [self.raw_tail(stem)]
                    if risk_dp is not None:
                        dp = torch.from_numpy(risk_dp[start:stop]).to(self.device)
                        zero = torch.zeros_like(dp)
                        cached = stem.half()
                        outcomes.append(self.pool(self.sdpa_tail(cached, zero), zero))
                        outcomes.append(self.pool(self.sdpa_tail(cached, dp), dp))
                scores = torch.stack(outcomes, dim=1).float().cpu().numpy()[:, :, self.order]
                assert np.isfinite(scores).all()
                output.append(scores)
        return np.concatenate(output, axis=0)
