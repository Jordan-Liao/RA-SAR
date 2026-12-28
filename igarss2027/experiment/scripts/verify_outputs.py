"""Check stored results independently of the shared factorial helper."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
TERMS = {
    'A':[1,0,0,0,0,0], 'B':[0,1,0,0,0,0], 'C':[0,0,1,0,0,0],
    'D':[0,0,0,1,0,0], 'E':[0,0,0,0,1,0], 'F':[0,0,0,0,0,1],
    'B-A':[-1,1,0,0,0,0], 'D-C':[0,0,-1,1,0,0], 'C-A':[-1,0,1,0,0,0],
    'D-B':[0,-1,0,1,0,0], 'F-E':[0,0,0,0,-1,1],
    'I_total':[1,-1,-1,1,0,0], 'I_gain':[1,-1,0,0,-1,1],
    'I_round_given_gain':[0,0,-1,1,1,-1],
}


def check_freeze(fn, key):
    freeze=json.loads((RUN/fn).read_text())
    for name,expected in freeze[key].items():
        with (RUN/name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==expected, name
    return len(freeze[key])


def check_effects(p, estim, n, g, k):
    with np.load(RUN/p,allow_pickle=False) as source:
        d={key:source[key] for key in source.files}
    logits=d['logits']
    assert logits.shape==(3,3,n,6,k) and logits.dtype==np.float32 and np.isfinite(logits).all()
    assert list(d['views'])==list('ABCDEF')
    assert d['seeds'].tolist()==[1701,1702,1703] and d['draw_ids'].tolist()==[0,1,2]
    assert len(np.unique(d['ids']))==n and len(np.unique(d['groups']))==g
    assert len(np.unique(d['labels']))==k
    with (RUN/estim).open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==208 and all(
        tuple(int(r[i]) for i in ('n_chips','n_groups','n_draws','n_boot','boot_seed'))==(n,g,3,10000,20270111) for r in rows)
    lookup={(r['seed'],r['endpoint'],r['contrast']): np.array([float(r[c]) for c in ('estimate','ci025','ci975')]) for r in rows}
    assert len(lookup)==len(rows)
    label=np.broadcast_to(d['labels'][None,None,:,None,None],(*logits.shape[:-1],1))
    top1=100*(logits.argmax(-1)==label[...,0])
    truth=np.take_along_axis(logits,label,axis=-1)[...,0].astype(np.float64)
    np.put_along_axis(logits,label,-np.inf,axis=-1)
    margin=truth-logits.max(-1)
    _,inv=np.unique(d['groups'],return_inverse=True)
    rng=np.random.default_rng(20270111)
    frequencies=rng.multinomial(g,np.full(g,1/g),size=10000)
    weights=np.bincount(inv)
    for name,h in [('top1',top1),('margin',margin)]:
        sub=h.mean(1)
        coef=np.array(list(TERMS.values())).T
        for seed,samples in zip(('all','1701','1702','1703'),(sub.mean(0),*sub)):
            val=samples@coef
            sums=np.stack([val[inv==a].sum(0) for a in range(g)])
            replicate=(frequencies@sums)/(frequencies@weights)[:,None]
            quant=np.percentile(replicate,[2.5,97.5],axis=0)
            for i,t in enumerate(TERMS):
                np.testing.assert_allclose(lookup[seed,name,t],
                                           [val[:,i].mean(),*quant[:,i]],rtol=1e-10,atol=1e-10,
                                           err_msg=f'{p}: {seed} {name} {t}')
    return d['ids'].tolist(),d['groups'].tolist(),d['labels'].tolist()


def main(mode):
    if mode=='vehicles':
        count=check_freeze('freeze.json','sha256')
        with (RUN/'split.csv').open() as f:
            idx=[r for r in csv.DictReader(f) if r['part']=='test']
        ids=[r['tif'] for r in idx]
        groups=[r['acquisition'] for r in idx]
        labels=[int(r['label']) for r in idx]
        with np.load(RUN/'scores_main.npz') as a:
            clean=a['logits'][:,:,:,::2,:].copy()
        for name in ('main','box_union','smooth'):
            keys=check_effects(f'scores_{name}.npz',f'estimates_{name}.csv',3264,32,40)
            assert keys==(ids,groups,labels)
            with np.load(RUN/f'scores_{name}.npz') as a:
                np.testing.assert_array_equal(a['logits'][:,:,:,::2,:],clean)
            np.testing.assert_array_equal(clean,np.broadcast_to(clean[:,0:1],clean.shape))
            with np.load(RUN/f'view_diagnostics_{name}.npz',allow_pickle=False) as z:
                assert z['ids'].tolist()==ids and z['groups'].tolist()==groups
                assert (z['events'][:,:,[1,2,3,4,5],0,1]==0).all()
                assert (z['events'][:,:,[0,1,4,5],1,1]==0).all()
                assert (z['input_diagnostics'][:,:,[4,5],6]>0).any(axis=(0,1)).all()
                protected=z['input_diagnostics'][0,:,0,7]
                if name=='box_union':
                    cov=json.loads((RUN/'box_coverage.json').read_text())
                    assert int((protected==128*128).sum())==cov['union_full_frame_chips']
                else:
                    assert (protected==68*68).all()
        with np.load(RUN/'preselected_examples.npz') as a:
            chosen=sorted(ids,key=lambda s:hashlib.sha256(f'IG27-example|{s}'.encode()).digest())[:12]
            assert a['ids'].tolist()==chosen
    else:
        with np.load(RUN/'aircraft_test_index.npz') as z:
            ids,groups,labels=(z[k].tolist() for k in ('ids','groups','labels'))
        count=0
        for s in (150,188):
            count+=check_freeze(f'air_freeze_{s}.json','files')
            keys=check_effects(f'aircraft_scores_{s}.npz',f'aircraft_estimates_{s}.csv',1300,385,7)
            assert keys==(ids,groups,labels)
            with np.load(RUN/f'aircraft_extra_{s}.npz') as z:
                assert z['ids'].tolist()==ids and z['groups'].tolist()==groups and z['labels'].tolist()==labels
                assert z['logits'].shape==(3,1300,2,7) and np.isfinite(z['logits']).all()
    print(json.dumps({'mode':mode,'result':'pass','frozen_file_records_verified':count,
                      'independent_recomputation':'13 paired terms, both endpoints, pooled and each of 3 seeds, all 95% CIs'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('vehicles','aircraft'))
    main(parser.parse_args().mode)
