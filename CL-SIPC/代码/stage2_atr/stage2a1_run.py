"""Run the frozen CPU measurement gate; never loads the recognition backbone."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from torch import nn

import stage2a1_data as d


class CloudHead(nn.Module):
    def __init__(self, n_local, n_ext, n_gate):
        super().__init__()
        self.base = nn.Sequential(nn.Linear(n_local,64),nn.SiLU(),nn.Linear(64,3))
        self.ext = nn.Sequential(nn.Linear(n_local+n_ext,64),nn.SiLU(),nn.Linear(64,3))
        nn.init.zeros_(self.ext[-1].weight)
        nn.init.zeros_(self.ext[-1].bias)
        self.gate = nn.Sequential(nn.Linear(n_gate,16),nn.SiLU(),nn.Linear(16,1),nn.Sigmoid())

    def forward(self, x, e, a):
        return self.base(x) + self.gate(a)*self.ext(torch.cat((x,e),dim=1))


def fit_norm(a):
    return a.mean(0).astype("f"),np.maximum(a.std(0),1e-5).astype("f")


def inputs(data, norm, arm):
    def scaled(name, key):
        mu,sd=norm[key]
        return torch.from_numpy(((data[name]-mu)/sd).astype("f"))
    x=scaled("lg","lg")
    e=scaled("ed" if arm=="Ed" else "ea","ext")
    a=scaled("gate","gate")
    if arm=="LG":
        e.zero_()
        a.zero_()
    return x,e,a


def grouped_ll(z,y,w):
    return float(np.average(logsumexp(z,axis=1)-np.sum(y*z,axis=1),weights=w))


@torch.no_grad()
def logits(model, feat):
    model.eval()
    return torch.cat([model(*(col[i:i+4096] for col in feat))
                      for i in range(0,len(feat[0]),4096)]).numpy().astype(float)


def train(arm, tr, va, norm, out):
    torch.manual_seed(d.SEED)
    x=inputs(tr,norm,arm)
    v=inputs(va,norm,arm)
    model=CloudHead(*(col.shape[1] for col in x))
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    y=torch.tensor(tr["y"],dtype=torch.float32)
    w=torch.tensor(tr["w"],dtype=torch.float32)
    gen=torch.Generator().manual_seed(d.SEED)
    history=[]
    best=float("inf")
    path=out/(arm+".pt")
    best_epoch=0
    for ep in range(1,36):
        model.train()
        order=torch.randperm(len(y),generator=gen)
        for ix in order.split(512):
            pred=model(*(col[ix] for col in x))
            loss=(-(y[ix]*pred.log_softmax(1)).sum(1)*w[ix]).sum()/w[ix].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val_ll=grouped_ll(logits(model,v),va["y"],va["w"])
        history.append(val_ll)
        if val_ll<best:
            best,best_epoch=val_ll,ep
            torch.save(model.state_dict(),path)
        if ep%10==0:print("head",arm,"epoch",ep,"validation CE",round(val_ll,6),flush=True)
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    z=logits(model,v)
    fit=minimize_scalar(lambda t:grouped_ll(z/t,va["y"],va["w"]),bounds=(.4,3.),method="bounded")
    temp=float(fit.x)
    return model,dict(temperature=temp,epoch=best_epoch,validation_ce_before=best,
                      validation_ce_after=float(fit.fun),history=history,checkpoint_sha256=d.sha(path))


def bins(y,p,w):
    edges=np.linspace(0.,1.,11)
    ind=np.searchsorted(edges[1:-1],p,side="right")
    b=[]
    for j in range(10):
        m=ind==j
        if not np.any(m): continue
        b.append(dict(lo=float(edges[j]),hi=float(edges[j+1]),pairs=int(w[m].sum()),
                      pred=float(np.average(p[m],weights=w[m])),obs=float(np.average(y[m],weights=w[m]))))
    return dict(ece=sum(z["pairs"]*abs(z["pred"]-z["obs"]) for z in b)/w.sum(),bins=b)


def scores(y,pr,w):
    p=np.clip(pr[:,1],1e-12,1-1e-12); f=y[:,1]
    ll=-f*np.log2(p)-(1-f)*np.log2(1-p)
    bs=f*(1-p)**2+(1-f)*p**2
    cal={}
    for j,name in [(1,"rev"),(2,"tie")]:
        cal[name]=dict(mean_pred=float(np.average(pr[:,j],weights=w)),
                       mean_obs=float(np.average(y[:,j],weights=w)),**bins(y[:,j],pr[:,j],w))
    return ll,bs,dict(bits_per_pair=float(np.average(ll,weights=w)),brier=float(np.average(bs,weights=w)),
                      three_state_bits=float(np.average(-(y*np.log2(np.clip(pr,1e-12,1))).sum(1),weights=w)),
                      calibration=cal,stage0r_adaptive_rev_ece=d.base.reliability_curve(f,p)["ece"])


def evaluate(test, models, training, norm, out):
    proba={k:softmax(logits(m,inputs(test,norm,k))/training[k]["temperature"],axis=1)
           for k,m in models.items()}
    np.savez_compressed(out/"master_test_predictions.npz",**proba,
                        **{k:test[k] for k in ["y","w","family","pol","group"]})
    reports={}
    for f,fam in enumerate(d.FAMILIES):
        def panel(mask):
            w=test["w"][mask]
            ids=test["group"][mask]
            data={k:scores(test["y"][mask],v[mask],w) for k,v in proba.items()}
            def gain(left,right,metric):
                return d.base.acq_bootstrap_diff(data[left][metric],data[right][metric],
                                                 ids,weights=w,n_boot=2000,seed=d.SEED)
            return dict(cells=int(mask.sum()),valid_pairs=int(w.sum()),groups=len(set(ids)),
                        heads={k:v[2] for k,v in data.items()},ea_vs_ed=gain("Ed","Ea",0),
                        ea_vs_lg=gain("LG","Ea",0),ed_vs_lg=gain("LG","Ed",0),
                        brier_ea_vs_ed=gain("Ed","Ea",1))
        m=test["family"]==f
        reports[fam]={"all":panel(m),"by_pol":{p:panel(m&(test["pol"]==i)) for i,p in enumerate(d.POL)}}
    directional=reports["directional"]["all"]["ea_vs_ed"]
    diffuse=reports["diffuse"]["all"]["ea_vs_ed"]
    return dict(families=reports,directional_pass=directional["ci95_lo"]>0,
                diffuse_equivalent=(diffuse["ci95_lo"]>=-.005 and diffuse["ci95_hi"]<=.005))


def main():
    if len(sys.argv)!=2:raise SystemExit("usage: stage2a1_run.py <new output directory>")
    out=Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=False,parents=True)
    start=time.monotonic()
    proto=d.HERE/"STAGE_2_PROTOCOL.md"
    old_report=d.OLD/"stage0r_replication_report.json"
    files=[Path(__file__),d.HERE/"stage2a1_data.py",proto,d.REF,old_report]
    freeze={p.name:d.sha(p) for p in files}
    d.save_json(out/"pre_run_hashes.json",freeze)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    old=json.loads(old_report.read_text(encoding="utf-8"))
    assert old["meta"]["script_sha256"]==d.sha(d.REF)
    ms=d.base.build_master_split(np.random.default_rng(d.SEED))
    splits={k:sorted(ms[k+"_acqs"]) for k in ("train","val","test")}
    assert list(map(len,splits.values()))==[112,32,48]
    d.save_json(out/"master_acquisitions.json",splits)
    try:
        fits=d.radiometry(ms,out)
        m8=old["part_0a_radiometry_and_geometry"]["encoding_models_heldout"]["M8_perchip_pq_power"]["params"]
        tr=d.make_dataset(ms,fits,"train",out,m8)
        va=d.make_dataset(ms,fits,"val",out,m8)
        assert not set(tr["group"]) & set(va["group"])
        norm={"lg":fit_norm(tr["lg"]),"ext":fit_norm(np.vstack([tr["ea"],tr["ed"]])),
              "gate":fit_norm(tr["gate"])}
        np.savez(out/"feature_scalers.npz",**{k+"_mean":v[0] for k,v in norm.items()},
                 **{k+"_scale":v[1] for k,v in norm.items()})
        models,summary={},{}
        for arm in ("LG","Ed","Ea"):
            models[arm],summary[arm]=train(arm,tr,va,norm,out)
        d.save_json(out/"frozen_heads.json",summary)
        head_hashes={p.name:d.sha(p) for p in [out/"frozen_heads.json",out/"feature_scalers.npz",
                        *(out/(k+".pt") for k in models)]}
        d.save_json(out/"pre_cloud_test_hashes.json",head_hashes)
        tr_groups,va_groups=set(tr["group"]),set(va["group"])
        del tr,va
        te=d.make_dataset(ms,fits,"test",out,m8)
        assert not (tr_groups|va_groups) & set(te["group"])
        res=evaluate(te,models,summary,norm,out)
        assert all(d.sha(p)==freeze[p.name] for p in files)
        assert all(d.sha(out/k)==v for k,v in head_hashes.items())
        assert d.base.AUDIT.target_reads==0
        res.update(source_access=d.base.AUDIT.summary(),elapsed_seconds=time.monotonic()-start,
                   stage="Stage 2A-1",backbones_trained=0,source_holdout_previously_exposed=True,
                   registered_hashes=freeze,head_hashes=head_hashes,seed=d.SEED)
        d.save_json(out/"stage2a1_report.json",res)
        print("RESULT",res["directional_pass"],res["diffuse_equivalent"],
              res["families"]["directional"]["all"]["ea_vs_ed"],
              res["families"]["diffuse"]["all"]["ea_vs_ed"],flush=True)
    finally:
        (out/"source_read_paths.txt").write_text("\n".join(sorted(d.base.AUDIT.unique_paths)),encoding="utf-8")
        d.save_json(out/"access_summary.json",d.base.AUDIT.summary())


if __name__=="__main__":
    main()

