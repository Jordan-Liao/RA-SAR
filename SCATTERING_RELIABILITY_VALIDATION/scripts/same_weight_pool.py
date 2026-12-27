"""Source-only exact on/off local-risk intervention with fixed weights and crops."""
import json
import numpy as np
from pathlib import Path
import torch

from analyze import CFG, RES, ci, dump
from run import Evaluator

def main():
    ev = Evaluator(Path(CFG["frozen_run"]))
    stage = ev.stage
    clean, labels, acqs, _, ids, _ = ev.load_test()
    with np.load(Path(CFG["historical_fixed_core"])/"paired_predictions.npz") as f:
        np.testing.assert_array_equal(f["ids"], ids)
        boxes, cores = f["boxes"][:,0],f["cores"]
        previous_scores = f["logits"][:,1]
    scores = []
    for start in range(0,len(clean),CFG["batch_chunk"]):
        a = clean[start:start+CFG["batch_chunk"]]
        b = np.empty_like(a)
        for i,(x0,y0,x1,y1) in enumerate(cores[start:start+len(a)]):
            rng = np.random.default_rng(np.random.SeedSequence([CFG["seed"],start+i]))
            b[i] = stage.s5.s2e.native_unseen_panel_c(a[i],None,None,rng,False)
            b[i,y0:y1,x0:x1] = a[i,y0:y1,x0:x1]
        sub=[]
        for condition,images in enumerate((a,b)):
            _, _, cache = ev.clean_pass(images)
            cloud = stage.s5.compute_m1_fixed_maps_full(images,ev.models["m1_bank"],ev.device,CFG["seed"])
            maps=cloud["m1_2ch"]
            lg,_=ev.modulate(cache,cloud["Ea_rev"],np.zeros(len(images),dtype=np.int64))
            bb=boxes[condition,start:start+len(a)]
            px,py=bb[:,0]+28,bb[:,1]+28
            np.testing.assert_array_equal(stage.s7a.peaks_to_boxes_sz(px,py,56),bb)
            rl,re=stage.s7a.rloc_rext_half_open(maps,bb)
            byswitch=[]
            for zero in (False,True):
                loc=np.stack([stage.s7a.eval_local_any(
                    m,images,px,py,maps,ev.bp56,ev.bp84,ev.device,zero_risk=zero,bs=128) for m in ev.locals])
                c=ev.cal
                gate=c["Locked_Gate"]
                fused=np.stack([stage.s6.fuse_2branch_relgate(
                    lg,l,re,rl,c["T_g"],c["T_l"],gate["a0"],gate["br"],gate["bu"],True) for l in loc])
                byswitch.append(np.stack([loc,fused]))
            sub.append(np.stack(byswitch))
        scores.append(np.stack(sub))
        print(f"local pooling {start+len(a)}/{len(clean)}",flush=True)
    z=np.concatenate(scores,axis=-2)
    assert stage.d.base.AUDIT.target_reads == 0
    pred=z.argmax(-1)
    actual=z[...,np.arange(len(labels)),labels]
    negatives=z.copy()
    negatives[...,np.arange(len(labels)),labels]=-np.inf
    correct=pred==labels
    summary={}
    for name,v in (("top1",correct.astype(float)),("margin",actual-negatives.max(-1))):
        byview={}
        effect=(v[:,0]-v[:,1]).mean(2)
        for j,branch in enumerate(("local","fused")):
            byview[branch]={"clean_risk_on_minus_off":ci(effect[0,j],acqs),
                            "wall_risk_on_minus_off":ci(effect[1,j],acqs),
                            "interaction":ci(effect[1,j]-effect[0,j],acqs)}
        summary[name]=byview
    summary["cached_fused_on_argmax_agreement"]=float((pred[:,0,1]==previous_scores.argmax(-1)).mean())
    summary["n"]=len(labels)
    summary["design"]="same source images, crop windows, checkpoint, global logits, fixed temperatures and CertGate; zero both centered local risk channels only"
    np.savez_compressed(RES/"experiment_4_source_same_weight_pool.npz",logits=z,labels=labels,acqs=acqs,ids=ids)
    dump("experiment_4_source_same_weight_pool.json",summary)


if __name__=="__main__":
    main()
