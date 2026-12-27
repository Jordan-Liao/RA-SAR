"""Group-aware summaries and publication figures for source-only panels and 2x2."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/"configs/frozen.json").read_text())
RES = ROOT/"results"
FIG = ROOT/"figures"


def ci(values, groups):
    ok = np.isfinite(values)
    if not ok.any():
        return {"mean":None, "ci95":[None, None], "n":0, "n_acqs":0}
    v = values[ok]
    _, inv = np.unique(groups[ok], return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=v)
    idx = np.random.default_rng(CFG["seed"]).integers(0,len(counts),(CFG["bootstrap_draws"],len(counts)))
    stats = sums[idx].sum(1)/counts[idx].sum(1)
    return {"mean": float(v.mean()), "ci95":np.quantile(stats,[.025,.975]).tolist(),
            "n":int(ok.sum()), "n_acqs":len(counts)}


def mean_mask(x, mask):
    count = mask.sum(-1)
    return np.divide(np.where(mask,x,0).sum(-1), count, out=np.full(len(x),np.nan), where=count>0)


def rank(x):
    r = rankdata(x,axis=1)
    r = r - r.mean(1,keepdims=True)
    s = np.sqrt((r*r).sum(1,keepdims=True))
    return np.divide(r,s,out=np.zeros_like(r),where=s>0)


def residual(rank_values, design):
    gram = design.transpose(0,2,1) @ design
    gram += CFG["partial_ridge"] * np.eye(design.shape[-1])
    coeff = np.linalg.solve(gram, design.transpose(0,2,1) @ rank_values[:,:,None])
    return rank_values - (design @ coeff)[:,:,0]


def row_corr(a, b):
    na, nb = np.linalg.norm(a,axis=1), np.linalg.norm(b,axis=1)
    # Ranks have unit norm before regression. Design columns have zero substantive residual.
    return np.divide((a*b).sum(1),na*nb,out=np.full(len(a),np.nan),where=(na>1e-6)&(nb>1e-6))


def stats_link(x,y,g,design,design_box):
    xr,yr = rank(x),rank(y)
    raw = row_corr(xr,yr)
    adjusted = row_corr(residual(xr,design),residual(yr,design))
    z = {
        "pooled_spearman_descriptive":float(spearmanr(x.ravel(),y.ravel()).statistic),
        "within_image":ci(raw,g),"control_radiometry_position":ci(adjusted,g),
        "undefined_within_image":int((~np.isfinite(raw)).sum()),
        "undefined_adjusted":int((~np.isfinite(adjusted)).sum())
    }
    if design_box is not None:
        z["control_plus_box_overlap"] = ci(row_corr(residual(xr,design_box),residual(yr,design_box)),g)
    return z


def dump(name,data):
    (RES/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def csv_rows(name,rows):
    with (RES/name).open("w",newline="") as h:
        writer = csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bins(x,p,y,g):
    rows=[]
    edges = CFG["bins"]
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(x>=lo)&((x<hi) if hi<1 else (x<=1))
        if not mask.any():
            continue
        rows.append({"lower":lo,"upper":hi,"cells":int(mask.sum()),
                     "pred":ci(mean_mask(p,mask),g),"actual":ci(mean_mask(y,mask),g),
                     "bias":ci(mean_mask(p-y,mask),g)})
    return rows


def analyze_panel(name, correlations, region_rows, bins_rows):
    with np.load(RES/f"{name}.npz") as source:
        data = {k:source[k] for k in source.files if k!="images"}
    g, ov = data["acqs"],data["overlap"]
    rev,tie,old,new,persist = data["counts"].transpose(2,0,1)/340
    conditional = np.divide(new,1-old,out=np.full_like(new,np.nan),where=old<1)
    p,t = data["pred_rev"],data["pred_tie"]
    yy,xx = np.indices((8,8))
    dist = np.broadcast_to(np.hypot(xx.ravel()-3.5,yy.ravel()-3.5)*12,rev.shape)
    coords=[np.broadcast_to(grid.ravel(),rev.shape) for grid in (xx,yy)]
    design=np.stack([rank(x) for x in (data["mean"],data["contrast"],*coords,dist)],axis=2)
    design_box=np.concatenate([design,rank(ov)[:,:,None]],axis=2)
    regions={
        "inside":ov>=CFG["bbox_high_overlap"],"outside":ov<=CFG["bbox_low_overlap"],
        "mixed":(ov>CFG["bbox_low_overlap"])&(ov<CFG["bbox_high_overlap"]),
        "pure_inside":ov==1,"pure_outside":ov==0,
    }
    fields = {
        "reversal":rev,"tie_either":tie,"old_tie":old,"new_tie_all_pairs":new,
        "persistent_tie":persist,"new_tie_given_distinct":conditional,
        "pred_rev":p,"pred_tie":t,"gray_mean":data["mean"],"gray_sd":data["contrast"],
        "attention":data["attention"],"attention_mod":data["attention_mod"],"distance_px":dist,
        "high_reversal":(rev>=CFG["high_reversal"]).astype(float),
        "low_reversal":(rev<=CFG["low_reversal"]).astype(float),
    }
    region = {}
    for region_name,m in regions.items():
        region[region_name]={"cells":int(m.sum()),"stats":{}}
        for key,val in fields.items():
            row=ci(mean_mask(val,m & np.isfinite(val)),g)
            included = m & np.isfinite(val)
            row["pooled_cell_mean_descriptive"] = float(val[included].mean()) if included.any() else None
            region[region_name]["stats"][key]=row
            region_rows.append({"panel":name,"region":region_name,"quantity":key,"cells":int(m.sum()),
                                                                "mean":row["mean"],"pooled_cell_mean_descriptive":row["pooled_cell_mean_descriptive"],
                                "lo":row["ci95"][0],"hi":row["ci95"][1],"images":row["n"],"acqs":row["n_acqs"]})
    links={}
    response={"reversal":rev,"tie_either":tie,"new_tie":new,"cosine":data["cosine"],"relative_l2_drift":data["drift"]}
    scores={k:data[k] for k in ("mean","contrast","norm","attention","attention_mod","last_votes","pred_rev","pred_tie")}
    for k,v in scores.items():
        links[k]={}
        for target,y in {**response,"bbox_overlap":ov}.items():
            stats=stats_link(v,y,g,design,None if target=="bbox_overlap" else design_box)
            links[k][target]=stats
            for analysis,row in stats.items():
                if isinstance(row,dict):
                    correlations.append({"panel":name,"score":k,"target":target,"analysis":analysis,
                                         "mean":row["mean"],"lo":row["ci95"][0],"hi":row["ci95"][1],"images":row["n"],"acqs":row["n_acqs"]})
    relationships={}
    for k,value in (("reversal",rev),("tie_either",tie)):
        relationships[k]=stats_link(value,ov,g,design,None)
    paired_rank_differences={}
    for tag,left,right,y,control in (
        ("modulated_minus_original_attention_vs_observed_reversal",data["attention_mod"],data["attention"],rev,design),
        ("predicted_reversal_minus_negative_last_votes_vs_observed_reversal",p,-data["last_votes"],rev,design),
        ("negative_predicted_reversal_minus_feature_norm_vs_cosine",-p,data["norm"],data["cosine"],design),
        ("predicted_reversal_minus_negative_feature_norm_vs_relative_drift",p,-data["norm"],data["drift"],design),
    ):
        lr, rr, yr = rank(left),rank(right),rank(y)
        cy=residual(yr,control)
        paired_rank_differences[tag]={
            "within_image":ci(row_corr(lr,yr)-row_corr(rr,yr),g),
            "control_radiometry_position":ci(row_corr(residual(lr,control),cy)-row_corr(residual(rr,control),cy),g),
        }
    calibration={}
    for k,pred,y in (("reversal",p,rev),("tie_either",t,tie)):
        calibration[k]={"mae":ci(np.abs(pred-y).mean(1),g),"bias":ci((pred-y).mean(1),g)}
        for key,values in (("true_risk_bins",y),("pred_risk_bins",pred)):
            rows=bins(values,pred,y,g)
            calibration[k][key]=rows
            for row in rows:
                bins_rows.append({"panel":name,"risk":k,"grouped_on":key,"lower":row["lower"],
                                  "upper":row["upper"],"n_cells":row["cells"],
                                  "pred_mean":row["pred"]["mean"],"actual_mean":row["actual"]["mean"],
                                  "bias_mean":row["bias"]["mean"],"bias_lo":row["bias"]["ci95"][0],
                                  "bias_hi":row["bias"]["ci95"][1]})
    selections=plots(name,data,rev,tie,regions,calibration)
    return {"n_chips":len(g),"n_acqs":len(np.unique(g)),"regions":region,
            "calibration":calibration,"links":links,"actual_risk_vs_box":relationships,"paired_rank_differences":paired_rank_differences,"examples":selections}


def save_figure(fig,name):
    fig.savefig(FIG/(name+".pdf"))
    plt.close(fig)


def plots(name,data,rev,tie,regions,calibration):
    p,t=data["pred_rev"],data["pred_tie"]
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for ax,val,title in zip(axes.ravel(),(rev,tie,p,t),("Observed reversal","Observed tie in either view","Predicted reversal","Predicted tie in either view")):
        for group in ("inside","outside","mixed"):
            ax.hist(val[regions[group]],bins=np.linspace(0,1,41),density=True,histtype="step",label=group)
        ax.set(xlabel="Cell fraction or predicted probability",ylabel="Density",title=title)
        ax.legend()
    save_figure(fig,f"{name}_risk_distributions")
    fig,axes=plt.subplots(2,2,figsize=(9,7),layout="constrained")
    for j,(field,title) in enumerate((("reversal","Reversal"),("tie_either","Tie in either view"))):
        for k,(key, subtitle) in enumerate((("true_risk_bins","Binned on observed"),("pred_risk_bins","Binned on predicted"))):
            ax=axes[j,k]
            rows=calibration[field][key]
            x=[row["actual"]["mean"] for row in rows]
            y=[row["pred"]["mean"] for row in rows]
            ax.plot([0,1],[0,1],ls="--",c="0.6")
            ax.plot(x,y,"o-")
            for a,b,row in zip(x,y,rows):
                if row["cells"]>=1000:
                    ax.annotate(f'{row["cells"]//1000}k',(a,b),xytext=(5,-8),textcoords="offset points",fontsize=7)
            ax.set(xlim=(0,1),ylim=(0,1),xlabel="Observed fraction",ylabel="Predicted probability",title=f"{title} · {subtitle}")
    save_figure(fig,f"{name}_risk_reliability")
    fig,axes=plt.subplots(2,2,figsize=(9,6.5),layout="constrained")
    for ax,val,title,att in zip(axes.ravel(),(rev,rev,p,p),
                               ("Observed / original","Observed / modulated","Predicted / original","Predicted / modulated"),
                               ("attention","attention_mod","attention","attention_mod")):
        z=ax.hexbin(val.ravel(),data[att].ravel(),gridsize=47,bins="log",mincnt=1)
        ax.set(xlabel="Reversal risk",ylabel="Projected attention",title=title)
        fig.colorbar(z,ax=ax,label="Cell count")
    save_figure(fig,f"{name}_attention_joint")

    rng=np.random.default_rng(CFG["seed"])
    fig,axes=plt.subplots(4,3,figsize=(8,10),layout="constrained")
    selections=[]
    with np.load(RES/f"{name}.npz") as source:
        images=source["images"]
    from PIL import Image
    for j,(region,risk,mask) in enumerate(( (region,risk,regions[region]&criterion)
                   for region in ("inside","outside") for risk,criterion in
                   (("high",rev>=CFG["high_reversal"]),("low",rev<=CFG["low_reversal"])) )):
        flat=np.flatnonzero(mask)
        if not len(flat):
            continue
        i,c=divmod(int(rng.choice(flat)),64)
        x,y=16+12*(c%8),16+12*(c//8)
        tif=Path(data["ids"][i]).with_suffix(".tif")
        clean=np.asarray(Image.open(tif))
        x0,y0,x1,y1=data["boxes"][i]
        for ax,img,title in zip(axes[j],(clean,images[i],images[i]),
                                (f"{region} · {risk} observed","Perturbed","Predicted reversal overlay")):
            ax.imshow(img,cmap="gray",vmin=0,vmax=255)
            ax.add_patch(Rectangle((x0,y0),x1-x0+1,y1-y0+1,fill=False,ec="cyan",lw=1))
            ax.add_patch(Rectangle((x,y),12,12,fill=False,ec="yellow",lw=1.4))
            ax.set(title=title,xticks=[],yticks=[],xlim=(-.5,127.5),ylim=(127.5,-.5))
        heat=axes[j,2].imshow(p[i].reshape(8,8),extent=(15.5,111.5,111.5,15.5),cmap="magma",alpha=.58,vmin=0,vmax=1)
        axes[j,2].set_xlabel(f"Observed {rev[i,c]:.2f} / predicted {p[i,c]:.2f}")
        selections.append({"category":f"{region}_{risk}","image_index":i,"cell_index":c,"original_tif":str(tif),
                           "acq":str(data["acqs"][i]),"box":data["boxes"][i].tolist(),"overlap":float(data["overlap"][i,c]),
                           "observed":float(rev[i,c]),"predicted":float(p[i,c])})
    if selections:
        fig.colorbar(heat,ax=axes[:,2].tolist(),label="Predicted reversal")
    save_figure(fig,f"{name}_traceable_examples")
    return selections


def analyze_factorial():
    with np.load(RES/"factorial.npz") as f:
        scores,y,g = f["logits"],f["labels"],f["acqs"]
        shape=scores.shape
        assert shape == (4,3,3,len(y),40)
        source=f["rates"]
        core=f["core_rates"]
        hist=np.load(Path(CFG["historical_fixed_core"])/"paired_predictions.npz")
        assert np.array_equal(f["ids"],hist["ids"])
        assert np.array_equal(f["cores"],hist["cores"])
        history_check={"argmax_agreement":float((scores[:2].argmax(-1)==hist["logits"].argmax(-1)).mean()),
                       "max_logit_abs_diff":float(np.max(abs(scores[:2]-hist["logits"])))}
        hist.close()
    assert np.all(source[2,:,0]==0) and np.all(core[2,:,0]==0)
    assert np.all(core[1,:,0]==0) and np.all(core[1,:,3]==0)
    pred=scores.argmax(-1)
    correct=pred==y
    actual=scores[...,np.arange(len(y)),y]
    competing=scores.copy()
    competing[...,np.arange(len(y)),y]=-np.inf
    margin=actual-competing.max(-1)
    metrics={"top1":correct.astype(float),"logit_margin":margin,
             "changed_from_A":(pred!=pred[:1]).astype(float),
             "A_right_then_wrong":(correct[:1]&~correct).astype(float)}
    result={}
    rows=[]
    contrasts={"B-A":( -1,1,0,0),"C-A":(-1,0,1,0),"D-C":(0,0,-1,1),
               "D-B":(0,-1,0,1),"interaction":(1,-1,-1,1)}
    def analyze(k,v):
        d={c:ci(values,g) for c,values in zip("ABCD",v)}
        for c,w in contrasts.items():
            d[c]=ci(np.asarray(w)@v,g)
        for c,s in d.items():
            rows.append({"metric":k,"condition_or_contrast":c,"mean":s["mean"],"lo":s["ci95"][0],"hi":s["ci95"][1]})
        return d
    for arm,name in enumerate(("Lean_R4","CL_SIPC","Rot90_CropOnly")):
        result[name]={k:analyze(f"{name}:{k}",v[:,arm].mean(1)) for k,v in metrics.items()}
        result[name]["A_right_then_wrong_conditional"]={
            c:float((correct[0,arm]&~correct[i,arm]).sum()/correct[0,arm].sum()) for i,c in enumerate("ABCD")}
    result["pixel_order"]={}
    for region,values in (("risk_grid",source),("fixed_core_cells",core)):
        result["pixel_order"][region]={key:analyze(f"{region}:{key}",values[:,:,i])
                                        for i,key in enumerate(("reverse","tie","old_tie","new_tie","persistent_tie"))}
    result["AB_historical"] = history_check
    dump("experiment_2_factorial.json",result)
    csv_rows("experiment_2_factorial.csv",rows)
    fig,ax=plt.subplots(figsize=(6.5,4),layout="constrained")
    for name in ("Lean_R4","CL_SIPC","Rot90_CropOnly"):
        vals=[result[name]["top1"][c]["mean"]*100 for c in "ABCD"]
        ax.plot([0,1],[vals[0],vals[2]],"o-",label=f"{name}, clean background")
        ax.plot([0,1],[vals[1],vals[3]],"s--",label=f"{name}, wall")
    ax.set(xticks=[0,1],xticklabels=["Native","Fixed 0.60× mapping"],ylabel="Top-1 (%)")
    ax.legend(fontsize=7)
    save_figure(fig,"factorial_top1")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("panels","factorial"))
    a=ap.parse_args()
    if a.mode=="factorial":
        analyze_factorial()
        return
    cor,rr,br=[],[],[]
    data={name:analyze_panel(name,cor,rr,br) for name in CFG["panels"]}
    dump("experiments_1_3.json",data)
    csv_rows("experiment_1_regions.csv",rr)
    csv_rows("experiment_1_risk_bins.csv",br)
    csv_rows("experiments_1_3_correlations.csv",cor)


if __name__=="__main__":
    main()
