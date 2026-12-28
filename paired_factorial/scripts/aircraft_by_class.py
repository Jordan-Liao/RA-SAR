"""Keep class-conditional aircraft estimates separate within each core size."""
import csv
from pathlib import Path
import numpy as np

from paired_factorial import contrasts

RUN=Path(__file__).resolve().parents[1]

def rows(scale):
    with np.load(RUN/'aircraft_test_index.npz',allow_pickle=False) as index:
        classes=index['classes']
    with np.load(RUN/f'aircraft_scores_{scale}.npz',allow_pickle=False) as scores:
        logits=scores['logits']
        y=scores['labels']
        _,group=np.unique(scores['groups'],return_inverse=True)
    groups=len(np.unique(group))
    hits=logits.argmax(-1)==y[None,None,:,None]
    idx=np.broadcast_to(y[None,None,:,None,None],(*logits.shape[:-1],1))
    true=np.take_along_axis(logits,idx,axis=-1)[...,0].astype(np.float64)
    np.put_along_axis(logits,idx,-np.inf,axis=-1)
    margins=true-logits.max(-1)
    rng=np.random.default_rng(20270111)
    reps=rng.multinomial(groups,np.full(groups,1./groups),size=10000)
    for k,name in enumerate(classes):
        incl=y==k
        counts=np.bincount(group[incl],minlength=groups)
        denom=reps@counts
        valid=denom>0
        assert valid.sum()>=9500
        for endpoint,data in [('top1',100*hits),('margin',margins)]:
            per_image=contrasts(data[:,:,incl].mean(axis=(0,1)))
            terms=list(per_image)
            values=np.stack(list(per_image.values()),axis=-1)
            sums=np.zeros((groups,len(terms)),dtype=np.float64)
            np.add.at(sums,group[incl],values)
            simulations=(reps[valid]@sums)/denom[valid,None]
            interval=np.quantile(simulations,[.025,.975],axis=0)
            for term,point,(lo,hi) in zip(terms,values.mean(0),interval.T):
                yield dict(scale=scale,class_id=k,class_name=name,endpoint=endpoint,contrast=term,
                           estimate=point,ci025=lo,ci975=hi,n_chips=int(incl.sum()),
                           n_groups_with_class=int(np.count_nonzero(counts)),n_groups_resampled=groups,
                           n_boot=10000,n_boot_with_class=int(valid.sum()),boot_seed=20270111)

def main():
    for scale in (150,188):
        data=list(rows(scale))
        with (RUN/f'aircraft_by_class_{scale}.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

if __name__=='__main__':
    main()
