"""Audit P0 patch locality and describe protection/suppression cases."""
import numpy as np

from common import CFG, PHASE1, RESULTS, panel, read_images, source_paths, write_json
from p0_analyze import ci, load_logits, per_image, type_masks
from p0_infer import cell_slice, variants
from common import finite_scores

def main():
    raw = load_logits()
    index = raw["index"]
    out = {}
    with np.load(PHASE1/"results/factorial.npz") as archive:
        cached = archive["logits"][0,0,0,index]
    out["clean_comparison_to_phase1"] = {
        "argmax_agreement":float((cached.argmax(1)==raw["clean"].argmax(1)).mean()),
        "mean_abs_logit_diff":float(np.abs(cached-raw["clean"]).mean()),
        "max_abs_logit_diff":float(np.abs(cached-raw["clean"]).max()),
    }
    for j,name in enumerate(CFG["panel_names"]):
        p=panel(name,index,fields=("ids","labels","acqs","images","counts","attention","attention_mod"))
        y,groups=p["labels"],p["acqs"]
        base=finite_scores(raw["clean"],y)[0]
        d=base[None,:,None]-finite_scores(raw["occluded"],y[:,None])[0]
        before=finite_scores(raw["disturbed"][j],y[:,None])[0]
        after=finite_scores(raw["restored"][j],y[:,None,None])[0]
        recovery=after-before[:,None]
        a,b=read_images(source_paths(p["ids"][:4])),p["images"][:4]
        generated=variants(b,a).reshape(4,64,128,128)
        for c in range(64):
            sl=cell_slice(c)
            mask=np.ones((128,128),dtype=bool)
            mask[sl]=False
            np.testing.assert_array_equal(generated[:,c,mask],b[:,mask])
            np.testing.assert_array_equal(generated[:,c][:,sl[0],sl[1]],a[:,sl[0],sl[1]])
        tagged=type_masks(d[0],p["counts"][:,:,0]/340)["I"] & (d[0]>0)
        down=p["attention_mod"] < p["attention"]
        benefits=recovery[:,:,1] > 0
        reduced=recovery[:,:,2] < recovery[:,:,1]
        def row(event, condition):
            return ci(per_image(event.astype(float),condition),groups)
        out[name] = {
            "spatial_validation_view_count":len(a)*64,
            "type_I_positive_with_attention_reduced":row(down,tagged),
            "positive_matched_backend_restoration":row(benefits,tagged),
            "attention_and_gain_reduced_given_positive_matched_gain":row(down&reduced,tagged&benefits),
            "note":"Conditional descriptive overlap. Lower relative attention or restoration gain does not establish loss of correct classification."
        }
    write_json(RESULTS/"p0_interpretation_diagnostics.json",out)

if __name__ == "__main__":
    main()
