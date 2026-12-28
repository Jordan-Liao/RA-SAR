"""Six paired views under three predeclared protection policies."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from audit import sha, write
from paired_factorial import LUT, six_views
from train import RUN, SEEDS, ids, model, normalize
from wall import native_unseen_panel_c

MASKS=('main','box_union','smooth')
CORE=np.zeros((128,128),bool)
CORE[30:98,30:98]=True
DIST=distance_transform_edt(~CORE)
ALPHA=(1-np.cos(np.pi*np.minimum(DIST/6,1)))/2
NORM=json.loads((RUN/'normalization.json').read_text())

def image_seed(rel,draw):
    return int.from_bytes(hashlib.sha256(f'IG27|{rel}|{draw}'.encode()).digest()[:8],'big')

def mask_and_compose(a,w,box,policy):
    m=CORE.copy()
    if policy=='box_union':
        x0,y0,x1,y1=box
        m[max(0,y0-4):min(128,y1+5),max(0,x0-4):min(128,x1+5)]=True
    b=(np.rint(a*(1-ALPHA)+w*ALPHA).astype(np.uint8) if policy=='smooth' else w.copy())
    b[m]=a[m]
    return b,m

def coverage(row,inclusive):
    x0,y0,x1,y1=json.loads(row['box'])
    assert 0<=x0<x1<=128 and 0<=y0<y1<=128
    x1=min(128,x1+inclusive)
    y1=min(128,y1+inclusive)
    return max(0,min(98,x1)-max(30,x0))*max(0,min(98,y1)-max(30,y0))/((x1-x0)*(y1-y0))

def pair_coordinates():
    return [(slice(0,128-dy),slice(0,128-dx),slice(dy,None),slice(dx,None))
            for dy,dx in ((0,2),(2,0),(2,2))]
PAIRS=pair_coordinates()

def orders(views,m):
    totals=np.zeros((6,2,2))
    ns=np.zeros(2)
    for ya,xa,yb,xb in PAIRS:
        a=views[:,ya,xa]
        b=views[:,yb,xb]
        sign=np.sign(a-b)
        first=sign[0:1]
        valid_core=m[ya,xa]&m[yb,xb]
        events=np.stack(((sign*first)<0,(first!=0)&(sign==0)))
        totals[:,:,0]+=events.sum((-1,-2)).T
        totals[:,:,1]+=(events*valid_core).sum((-1,-2)).T
        ns+=np.array([a.shape[-2]*a.shape[-1],valid_core.sum()])
    return totals/ns

@torch.inference_mode()
def forward(net,batch):
    batch=torch.from_numpy(np.asarray(batch,dtype=np.float32)).cuda()
    return np.concatenate([net(normalize(x,NORM)).cpu().numpy() for x in batch.split(128)])

def self_check():
    raw=np.load(RUN/'calibration_pixels.npy',mmap_mode='r')
    rows=ids('calibration')
    net=model().eval()
    seen_fraction=False
    for i in range(8):
        a=raw[i]
        w=native_unseen_panel_c(a,None,None,np.random.default_rng(image_seed(rows[i]['tif'],0)),False)
        for policy in MASKS:
            b,m=mask_and_compose(a,w,json.loads(rows[i]['box']),policy)
            assert np.any(a!=b) or m.all()
            views=make_views(a,b,m)
            seen_fraction|=bool(np.any(views[4:]!=np.rint(views[4:])))
            tensor=torch.from_numpy(views).cuda()
            z=normalize(tensor,NORM)
            assert z.shape==(6,1,128,128) and (m.all() or not torch.equal(z[0],z[1]))
            assert np.array_equal(views[2:4], LUTCHECK(views[:2]))
            assert forward(net,views).shape==(6,40)
    assert seen_fraction
    write('calibration_self_check.json',{'id_count':8,'masks':list(MASKS),'non_integer_preserved':True,
          'all_full_frame':True,'first_layer_inputs_differ_A_B':True,'protected_preserved':True})

def make_views(a,b,m):
    if m.all():
        # A box may protect the full frame. Keep the chip as a zero-exposure pair.
        np.testing.assert_array_equal(a,b)
        validation_mask=m.copy()
        validation_mask[0,0]=False
        v=six_views(a,b,validation_mask)
        np.testing.assert_array_equal(v[::2],v[1::2])
        return v
    return six_views(a,b,m)


def LUTCHECK(a):
    return LUT[a.astype(np.uint8)]

def freeze():
    files=list((RUN/'scripts').glob('*.py'))+list((RUN/'scripts').glob('*.md'))
    files += [RUN/i for i in ('split.csv','normalization.json','protocol_locked.json','calibration_self_check.json',
              'wall_source.json','test_rows.npy','test_pixels.npy','audit.json','independent_xml_audit.json',
              'environment.json','reproduce.sh')]
    files += [RUN/f'model_{s}.pt' for s in SEEDS]
    details={'sha256':{str(p.relative_to(RUN)):sha(p) for p in sorted(files)},'training_seeds':SEEDS,
             'protocol':json.loads((RUN/'protocol_locked.json').read_text())}
    write('freeze.json',details)

@torch.inference_mode()
def evaluate():
    locked=json.loads((RUN/'freeze.json').read_text())
    for k,h in locked['sha256'].items():
        assert sha(RUN/k)==h,k
    rows=ids('test')
    raw=np.load(RUN/'test_pixels.npy',mmap_mode='r')
    rels=np.array([r['tif'] for r in rows])
    labels=np.array([int(r['label']) for r in rows])
    groups=np.array([r['acquisition'] for r in rows])
    boxes=[json.loads(r['box']) for r in rows]
    n=len(raw)
    assert n==3264 and len(np.unique(groups))==32
    cov={}
    for inclusive in (0,1):
        v=np.array([coverage(r,inclusive) for r in rows])
        cov['inclusive' if inclusive else 'half_open']={'quantiles':np.quantile(v,[0,.05,.25,.5,.75,.95,1]).tolist(),
                'fully_protected':int((v==1).sum()),'at_least_95pct':int((v>=.95).sum()),
                'mean':float(v.mean()),'n':len(v)}
    cov['union_full_frame_chips']=sum(bool(mask_and_compose(a,a,box,'box_union')[1].all())
                                     for a,box in zip(raw,boxes))
    write('box_coverage.json',cov)
    nets=[]
    for s in SEEDS:
        net=model()
        pack=torch.load(RUN/f'model_{s}.pt',map_location='cpu',weights_only=True)
        assert pack['epoch']==60 and pack['seed']==s
        net.load_state_dict(pack['state_dict'])
        nets.append(net.eval())
    chosen=np.asarray(sorted(range(n),key=lambda i: hashlib.sha256(f'IG27-example|{rels[i]}'.encode()).digest())[:12])
    samples=np.empty((3,12,6,128,128),dtype=np.float32)
    scores=np.empty((3,3,3,n,6,40),dtype=np.float32)
    events=np.empty((3,3,n,6,2,2),dtype=np.float32)
    diagnostics=np.empty((3,3,n,6,8),dtype=np.float32)
    for h in range(3):
        for lo in range(0,n,32):
            hi=min(n,lo+32)
            walls=[native_unseen_panel_c(raw[i],None,None,np.random.default_rng(image_seed(rels[i],h)),False)
                   for i in range(lo,hi)]
            for q,policy in enumerate(MASKS):
                stack=[]
                for i,w in zip(range(lo,hi),walls):
                    a=raw[i]
                    b,m=mask_and_compose(a,w,boxes[i],policy)
                    views=make_views(a,b,m)
                    if not h and i in chosen:
                        samples[q,np.flatnonzero(chosen==i)[0]]=views
                    events[q,h,i]=orders(views,m)
                    for t,v in enumerate(views):
                        d=diagnostics[q,h,i,t]
                        d[:]=[v.min(),v.max(),(v==0).mean(),(v==255).mean(),
                              np.unique(v[m]).size,(v[~m]!=views[t//2*2,~m]).mean() if (~m).any() else 0.,
                              (v!=np.rint(v)).mean(),m.sum()]
                    stack.append(views)
                v=np.asarray(stack)
                if q:
                    np.testing.assert_array_equal(v[:,::2],first_clean)
                else:
                    first_clean=v[:,::2].copy()
                for k,net in enumerate(nets):
                    if h==0 and q==0:
                        pred=forward(net,v.reshape(-1,128,128)).reshape(-1,6,40)
                        scores[q,k,h,lo:hi]=pred
                    else:
                        intervention=forward(net,v[:,1::2].reshape(-1,128,128)).reshape(-1,3,40)
                        scores[q,k,h,lo:hi,1::2]=intervention
                        scores[q,k,h,lo:hi,::2]=scores[0,k,0,lo:hi,::2]
            if hi==n or hi%512==0:
                print(f'draw {h} chips {hi}/{n}',flush=True)
    assert np.isfinite(scores).all()
    for q,policy in enumerate(MASKS):
        assert (events[q,:,:,2,0]==0).all()
        assert (events[q,:,:,1,:,1]==0).all()
        np.savez_compressed(RUN/f'scores_{policy}.npz',logits=scores[q],labels=labels,groups=groups,ids=rels,
                            views=np.array(list('ABCDEF')),seeds=SEEDS,draw_ids=np.arange(3))
        np.savez_compressed(RUN/f'view_diagnostics_{policy}.npz',ids=rels,groups=groups,events=events[q],
                           event_names=['reversal','added_tie'],regions=['full_image','protected_pairs'],
                           input_diagnostics=diagnostics[q], input_field_names=['minimum','maximum','zero_rate',
                           'saturation_255_rate','protected_unique_values','background_change_from_same_gain_clean',
                           'fractional_value_rate','protection_area'])
    np.savez_compressed(RUN/'preselected_examples.npz',ids=rels[chosen],images=samples,masks=MASKS,draw=0)
    print('DONE evaluation',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('calibration','freeze','test'))
    args=parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    {'calibration':self_check,'freeze':freeze,'test':evaluate}[args.mode]()
