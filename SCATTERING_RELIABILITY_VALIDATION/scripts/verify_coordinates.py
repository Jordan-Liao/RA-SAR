"""Independent coordinate and order-event spot checks against saved results."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
cfg = json.loads((ROOT / "configs/frozen.json").read_text())
rng = np.random.default_rng(cfg["seed"] + 20)
offsets = ((0, 2), (2, 0), (2, 2))
checks = {}
for name in cfg["panels"]:
    with np.load(OUT/f"{name}.npz") as z:
        n = len(z["ids"])
        images, counts, overlap, ids, boxes = [z[k] for k in ("images", "counts", "overlap", "ids", "boxes")]
        assert n == 4896 and counts.shape == (n,64,5)
        assert np.all((counts >= 0) & (counts <= 340))
        assert np.array_equal(counts[:,:,1],counts[:,:,2]+counts[:,:,3])
        assert np.all(counts[:,:,0]+counts[:,:,1]<=340)
        picks = rng.choice(n,24,replace=False)
        for i in picks:
            a=np.asarray(Image.open(Path(ids[i]).with_suffix(".tif")),dtype=int)
            b=images[i].astype(int)
            l,t,r,d=boxes[i]
            mask=np.zeros((128,128),bool)
            if r>=l and d>=t:
                mask[max(0,t):min(d+1,128),max(0,l):min(128,r+1)]=True
            for cell in rng.choice(64,8,replace=False):
                y,x=16+12*(cell//8),16+12*(cell%8)
                pair_states=[]
                for dy,dx in offsets:
                    for q in range(y,y+12-dy):
                        for p in range(x,x+12-dx):
                            pair_states.append((a[q,p]-a[q+dy,p+dx],b[q,p]-b[q+dy,p+dx]))
                aa,bb=np.asarray(pair_states).T
                assert len(aa)==340
                expected=[(aa*bb<0).sum(),((aa==0)|(bb==0)).sum(),(aa==0).sum(),
                          ((aa!=0)&(bb==0)).sum(),((aa==0)&(bb==0)).sum()]
                np.testing.assert_array_equal(counts[i,cell],expected)
                assert overlap[i,cell] == mask[y:y+12,x:x+12].mean()
        assert len(np.unique(z["acqs"]))==48
        assert all("/train/" in id_ for id_ in ids)
        checks[name]={"source_only_ids":n,"groups":48,"independently_recounted_cells":len(picks)*8,"status":"PASS"}
(OUT/"coordinate_and_count_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
print(checks)
