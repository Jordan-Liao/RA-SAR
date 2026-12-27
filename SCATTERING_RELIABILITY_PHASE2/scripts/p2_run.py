"""Train fresh source-only models and evaluate the embargoed acquisitions."""
import argparse
import json
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import (CFG, ROOT, RESULTS, SOURCE, STAGE7, digest, finite_scores, read_images, save_npz, write_json)
from p0_analyze import adjustment, ci, corr, ranks, type_masks
from p0_infer import select, variants
from p1_infer import perturb_maps
from p2_prepare import P2, P2_OUT


class SmallGridCNN(nn.Module):
    """Retain an 8 × 8 window for an inference-only pooling comparison."""
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, channels, stride in ((1, 24, 2), (24, 48, 2), (48, 80, 1), (80, 96, 1)):
            layers += [nn.Conv2d(inputs, channels, 3, stride=stride, padding=1, bias=False),
                       nn.BatchNorm2d(channels), nn.SiLU()]
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(96, 40)

    def grid(self, x):
        window = x[:, None, 16:112, 16:112].float() / 255.0
        return F.avg_pool2d(self.features(window), 3).reshape(len(x), 96, 64)

    def forward(self, pixels):
        return self.head(self.grid(pixels).mean(dim=-1))


def from_numpy(x):
    return torch.from_numpy(x).to("cuda")


def records(part):
    inventory = json.loads((P2_OUT/"split.json").read_text())
    return sorted((r for r in inventory if r["part"]==part),
                  key=lambda r: (r["acquisition"],r["label"],r["polarization"]))


def inject_stage():
    sys.path.insert(0, str(STAGE7))
    import stage7b_oneshot_frozen_target_eval as stage
    return stage


def read_pairs(rows, stage, with_features=True):
    clean = read_images([SOURCE/r["tif"] for r in rows])
    disturbed = np.empty_like(clean)
    for i, (detail, image) in enumerate(zip(rows, clean)):
        key = int(detail["pixel_sha256"][:8], 16)
        rng = np.random.default_rng(np.random.SeedSequence([P2["seed"], key]))
        disturbed[i] = stage.s5.s2e.native_unseen_panel_c(image, None, None, rng, use_agc=False)
    cell = lambda x: x[:,16:112,16:112].reshape(-1,8,12,8,12).transpose(0,1,3,2,4).reshape(-1,64,144)
    a, b = cell(clean), cell(disturbed)
    means, contrast = b.mean(-1), b.std(-1)
    target = np.empty((len(a),64,3), np.float32)
    for start in range(0, len(a), 128):
        sl = slice(start,start+128)
        da = a[sl,:,stage.d.PAIR_I].astype(np.int16) - a[sl,:,stage.d.PAIR_J].astype(np.int16)
        db = b[sl,:,stage.d.PAIR_I].astype(np.int16) - b[sl,:,stage.d.PAIR_J].astype(np.int16)
        reverse = (np.sign(da)*np.sign(db)<0).mean(-1)
        ties = ((da==0)|(db==0)).mean(-1)
        target[sl] = np.stack((1-reverse-ties,reverse,ties),axis=-1)
    # Only the observed image enters Ea's descriptor calculation.
    features = []
    if with_features:
        for i, image in enumerate(disturbed):
            lg, ea, _, gate = stage.s3a.extract_m1_obs_fast(image, stage.s5.VALID_FULL, 0, 0)
            features.append((lg, ea, gate))
        feat = tuple(np.stack(component).astype(np.float32) for component in zip(*features))
    else:
        feat = ()
    assert np.isfinite(target).all() and target.min() >= -1e-7
    print(f"Materialized {len(clean)} independent-protocol source pairs", flush=True)
    return clean, disturbed, target, feat, means, contrast


def fit_backbone(train_a, train_b, y, calib_a, calib_b, yc):
    net = SmallGridCNN().cuda()
    rng = torch.Generator(device="cuda").manual_seed(P2["seed"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=P2["backbone_lr"], weight_decay=P2["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, P2["backbone_epochs"])
    images = from_numpy(np.concatenate([train_a,train_b]))
    labels = from_numpy(np.tile(y,2))
    for epoch in range(P2["backbone_epochs"]):
        net.train()
        order = torch.randperm(len(images),generator=rng,device="cuda")
        loss_total = torch.zeros((),device="cuda")
        for ids in order.split(P2["backbone_batch"]):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(images[ids]),labels[ids])
            loss.backward()
            optimizer.step()
            loss_total += loss.detach()*len(ids)
        scheduler.step()
        print(f"P2 backbone epoch {epoch+1}/{P2['backbone_epochs']} loss {float(loss_total)/len(images):.4f}",flush=True)
    net.eval()
    scores = lambda x: np.concatenate([infer(net, x[i:i+256]) for i in range(0,len(x),256)])
    top = {key:float((scores(x).argmax(-1)==yc).mean()) for key,x in (("clean",calib_a),("wall",calib_b))}
    return net, top


@torch.inference_mode()
def infer(net, inputs):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(from_numpy(inputs)).float().cpu().numpy()


def normalize(features, norm):
    return tuple(from_numpy((x.reshape(-1,x.shape[-1])-avg)/sd) for x,(avg,sd) in zip(features,norm))


def fit_risk(stage, features, target, vf, vt):
    flat = [x.reshape(-1,x.shape[-1]) for x in features]
    norm = tuple(stage.s5.s2e.r2a1.fit_norm(x) for x in flat)
    arrays = normalize(features, norm)
    y = from_numpy(target.reshape(-1,3))
    model = stage.s5.s2e.r2a1.CloudHead(*(x.shape[-1] for x in flat)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=P2["risk_lr"], weight_decay=P2["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, P2["risk_epochs"])
    rng = torch.Generator(device="cuda").manual_seed(P2["seed"]+1)
    for epoch in range(P2["risk_epochs"]):
        loss_total = torch.zeros((),device="cuda")
        for i in torch.randperm(len(y),device="cuda",generator=rng).split(P2["risk_batch"]):
            opt.zero_grad(set_to_none=True)
            pred = model(*(a[i] for a in arrays))
            loss = -(y[i] * pred.log_softmax(-1)).sum(-1).mean()
            loss.backward()
            opt.step()
            loss_total += loss.detach()*len(i)
        scheduler.step()
        print(f"P2 Ea epoch {epoch+1}/{P2['risk_epochs']} loss {float(loss_total)/len(y):.4f}",flush=True)
    model.eval()
    pred = score_risk(model, vf, norm)
    ce = float(-(vt*np.log(np.maximum(pred,1e-8))).sum(-1).mean())
    return model, norm, ce


@torch.inference_mode()
def score_risk(model, features, norm):
    prepared = normalize(features, norm)
    return np.concatenate([
        model(*(a[i:i+16384] for a in prepared)).softmax(-1).cpu().numpy()
        for i in range(0,len(prepared[0]),16384)
    ]).reshape(len(features[0]),64,3)


def train(stage):
    assert (RESULTS/"p1_summary.json").is_file(), "Complete P1 before training"
    assert not (P2_OUT/"freeze.json").exists()
    train_rows, validation = [records(part) for part in ("train","calibration")]
    ca, cb, targets, features, _, _ = read_pairs(train_rows, stage)
    va, vb, vt, vf, _, _ = read_pairs(validation, stage)
    y, vy = [np.array([r["label"] for r in sub]) for sub in (train_rows, validation)]
    net, calib_top = fit_backbone(ca, cb, y, va, vb, vy)
    risk, norm, val_ce = fit_risk(stage, features, targets, vf, vt)
    b, q, norm_path = [P2_OUT/p for p in ("backbone.pt","ea.pt","ea_normalization.npz")]
    torch.save(net.state_dict(),b)
    torch.save(risk.state_dict(),q)
    template = score_risk(risk,features,norm)[:,:,1].mean(0,dtype=np.float64).astype(np.float32)
    # Save the three heterogeneous input-normalization vectors as named arrays.
    save_npz(norm_path, template=template, **{f"{k}_{i}":v for i,(mu,sd) in enumerate(norm)
                                             for k,v in (("mean",mu),("sd",sd))})
    write_json(P2_OUT/"freeze.json", dict(
        model_sha256={p.name:digest(p) for p in (b,q,norm_path)},
        config_sha256=digest(ROOT/"configs/p2_independent.json"),
        split_sha256=digest(P2_OUT/"split.json"),
        code_sha256=digest(__file__), calibration_top1=calib_top, calibration_risk_cross_entropy=val_ce,
        train_chips=len(y), calibration_chips=len(vy), test_chips_used_in_training_or_calibration=0,
        pretraining="random initialization for both models",
        synthesis="No donor, no AGC and no shift; only source amplitude pixels.",
    ))


def load(stage):
    m = json.loads((P2_OUT/"freeze.json").read_text())
    assert m["test_chips_used_in_training_or_calibration"] == 0
    assert m["split_sha256"] == digest(P2_OUT/"split.json")
    assert m["config_sha256"] == digest(ROOT/"configs/p2_independent.json")
    assert m["code_sha256"] == digest(__file__)
    for name,h in m["model_sha256"].items():
        assert digest(P2_OUT/name)==h
    net = SmallGridCNN().cuda()
    net.load_state_dict(torch.load(P2_OUT/"backbone.pt",map_location="cuda",weights_only=True))
    with np.load(P2_OUT/"ea_normalization.npz") as z:
        norm = tuple((z[f"mean_{i}"],z[f"sd_{i}"]) for i in range(3))
        template = z["template"]
    risk = stage.s5.s2e.r2a1.CloudHead(*(len(m) for m,_ in norm)).cuda()
    risk.load_state_dict(torch.load(P2_OUT/"ea.pt",map_location="cuda",weights_only=True))
    return net.eval(),risk.eval(),norm,template


@torch.inference_mode()
def changed_pool(net, pixels, maps, ties, template):
    paired = np.stack((maps, ties), axis=1).reshape(-1, 2, 8, 8)
    rotated, shuffled = perturb_maps(paired, 0, 0, 29)
    arms = [np.zeros_like(maps), maps, np.broadcast_to(template, maps.shape),
            rotated[:, 0].reshape(maps.shape), shuffled[:, 0].reshape(maps.shape)]
    result=[]
    for i in range(0,len(pixels),256):
        sl=slice(i,i+256)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            f=net.grid(from_numpy(pixels[sl]))
            outputs=[net.head(f.mean(-1))]
            for m in arms:
                t=from_numpy(np.ascontiguousarray(m[sl]))
                d=t-t.mean(-1,keepdim=True)
                w=(-P2["risk_beta"]*d).softmax(-1).to(f.dtype)
                outputs.append(net.head((f*w[:,None]).sum(-1)))
            result.append(torch.stack(outputs).float().cpu().numpy())
    return np.concatenate(result,axis=1)


def evaluate(stage):
    net, model, norm, template = load(stage)
    rows=records("test")
    clean, wall, target, features, mean, contrast=read_pairs(rows,stage)
    paths=np.array([str(SOURCE/r["tif"]) for r in rows])
    labels=np.array([r["label"] for r in rows])
    groups=np.array([r["acquisition"] for r in rows])
    probabilities=score_risk(model,features,norm)
    predictions=probabilities[:,:,1]
    actual=target[:,:,1]
    switched=changed_pool(net,wall,predictions,probabilities[:,:,2],template)
    raw_clean=np.concatenate([infer(net,clean[i:i+256]) for i in range(0,len(clean),256)])
    correct=(switched.argmax(-1)==labels).astype(float)
    names=("uniform_gap","constant","aligned","source_template","rot90","shuffle")
    overlap = []
    xx, yy = np.meshgrid(16 + 12*np.arange(8), 16+12*np.arange(8))
    for row in rows:
        l,t,r,b=row["box"]
        ovx=np.maximum(0,np.minimum(r+1,xx.ravel()+12)-np.maximum(l,xx.ravel()))
        ovy=np.maximum(0,np.minimum(b+1,yy.ravel()+12)-np.maximum(t,yy.ravel()))
        overlap.append(ovx*ovy/144)
    xx=np.broadcast_to(xx.ravel(),actual.shape)
    yy=np.broadcast_to(yy.ravel(),actual.shape)
    design=np.stack([ranks(var) for var in (mean,contrast,xx,yy,np.hypot(xx-58,yy-58),np.asarray(overlap))],axis=2)
    ar,pr=ranks(actual),ranks(predictions)
    risk_statistics=dict(within_image=ci(corr(ar,pr),groups), adjusted=ci(corr(adjustment(ar,design),adjustment(pr,design)),groups))
    info=dict(labels=labels,acqs=groups,ids=paths,pols=np.array([r["polarization"] for r in rows]))
    assert P2["occlusion_groups_all"] and P2["occlusion_max_keys_per_group"] == CFG["p0"]["keys_per_acquisition"]
    assert P2["bootstrap_draws"] == CFG["bootstrap_draws"]
    picked=select(info)
    actual_p, predicted_p = actual[picked],predictions[picked]
    base,_,_=finite_scores(raw_clean[picked],labels[picked])
    masked = [[],[]]
    from scipy.ndimage import gaussian_filter
    for start in range(0,len(picked),8):
        ix=picked[start:start+8]
        a=clean[ix]
        smooth=np.rint(gaussian_filter(a.astype(np.float32),sigma=(0,2,2),mode="reflect")).astype(np.uint8)
        for j, replacement in enumerate(("cell_mean",smooth)):
            v=variants(a,replacement)
            score=np.concatenate([infer(net,v[i:i+128]) for i in range(0,len(v),128)]).reshape(len(a),64,40)
            masked[j].append(finite_scores(score,labels[ix,None])[0])
    d=base[None,:,None]-np.array([np.concatenate(arm) for arm in masked])
    p_groups=groups[picked]
    attribution={}
    for k,key in enumerate(("cell_mean","gaussian_2px")):
        c=ranks(d[k])
        actual_rank,pred_rank=ranks(actual_p),ranks(predicted_p)
        cov=design[picked]
        masks=type_masks(d[k],actual_p)
        attribution[key]=dict(
            actual_vs_contribution=ci(corr(c,actual_rank),p_groups),
            actual_vs_contribution_adjusted=ci(corr(adjustment(c,cov),adjustment(actual_rank,cov)),p_groups),
            predicted_vs_contribution=ci(corr(c,pred_rank),p_groups),
            predicted_vs_contribution_adjusted=ci(corr(adjustment(c,cov),adjustment(pred_rank,cov)),p_groups),
            cell_fractions={t:ci(mask.mean(-1),p_groups) for t,mask in masks.items()},
            type_I_positive=int((masks["I"]&(d[k]>0)).sum()))
    save_npz(P2_OUT/"test_outputs.npz", ids=paths, groups=groups, labels=labels, clean_logits=raw_clean,
             disturbed_logits=switched, prediction=predictions, predicted_tie=probabilities[:,:,2],
             actual=actual, actual_tie=target[:,:,2], indices=picked, contribution=d)
    write_json(P2_OUT/"summary.json", dict(
        test_images=len(rows), test_groups=len(set(groups)), attribution_images=len(picked),
        attribution_groups=len(set(p_groups)), clean_top1=float((raw_clean.argmax(-1)==labels).mean()),
        risk_vs_actual=risk_statistics, attribution=attribution,
        top1={key:ci(x,groups) for key,x in zip(names,correct)},
        aligned_contrasts={key:ci(correct[2]-x,groups) for key,x in zip(names,correct) if key!="aligned"},
        interpretation="Fresh compact backbone with Ea descriptors, donor-free oblique wall only; pool-only same-weight controls."
    ))
    print("P2 independent test complete",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("train","test"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(P2["seed"])
    torch.backends.cudnn.benchmark=False
    stage=inject_stage()
    (train if args.mode=="train" else evaluate)(stage)


if __name__=="__main__":
    main()
