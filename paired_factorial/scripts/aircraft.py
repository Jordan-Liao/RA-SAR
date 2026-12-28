"""Train new Protocol-B four-channel RN18 and evaluate fixed-canvas aircraft pairs."""
import argparse
import csv
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from air_frontend import build_anti_agc_4ch_sz, make_bp_mask_sz
from air_geometry import compose_canvas_suite_224
from aircraft_prepare import MAN, RUN, SCALES, scene, pixel_sha
from audit import sha, write
from paired_factorial import analyze, six_views
from train import SEEDS

def model():
    net=resnet18(weights=None,num_classes=7)
    net.conv1=nn.Conv2d(4,64,3,stride=2,padding=1,bias=False)
    nn.init.kaiming_normal_(net.conv1.weight,mode='fan_out',nonlinearity='relu')
    net.maxpool=nn.Identity()
    return net.cuda().to(memory_format=torch.channels_last)

def load(part,scale):
    with np.load(RUN/f'aircraft_{part}_index.npz') as d:
        names={k:d[k] for k in d.files}
    return np.load(RUN/f'aircraft_{part}_{scale}.npy'), names

def frontend(imgs,bp):
    assert imgs.ndim==3 and imgs.shape[1:]==(224,224)
    return build_anti_agc_4ch_sz(imgs,bp).contiguous(memory_format=torch.channels_last)

@torch.no_grad()
def make_cache(part,scale):
    imgs,d=load(part,scale)
    bp=make_bp_mask_sz(224,torch.device('cuda'),0.02,0.30)
    x=torch.empty((len(imgs),4,112,112),device='cuda',memory_format=torch.channels_last)
    for s in range(0,len(imgs),128):
        x[s:s+128]=frontend(torch.from_numpy(imgs[s:s+128]).cuda(),bp)
    return x,torch.from_numpy(d['labels']).cuda()

@torch.inference_mode()
def acc(m,x,y):
    m.eval()
    return sum(int((m(a).argmax(1)==b).sum()) for a,b in zip(x.split(128),y.split(128)))/len(y)

def train(scale):
    a,y=make_cache('train',scale)
    b,vy=make_cache('val',scale)
    for seed in SEEDS:
        dest=RUN/f'air_model_{scale}_{seed}.pt'
        if dest.exists():
            raise FileExistsError(dest)
        torch.manual_seed(seed)
        random.seed(seed)
        net=model()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=20,eta_min=1e-6)
        g=torch.Generator().manual_seed(seed)
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cuda.matmul.allow_tf32=True
        with (RUN/f'air_curve_{scale}_{seed}.csv').open('x',newline='',buffering=1) as f:
            w=csv.writer(f); w.writerow(['epoch','online_top1','loss','sec'])
            for epoch in range(1,21):
                start=time.monotonic()
                net.train()
                order=torch.randperm(len(a),generator=g).cuda()
                loss_sum=torch.zeros((),device='cuda')
                correct=torch.zeros_like(loss_sum)
                for idx in order.split(128):
                    z=net(a[idx])
                    loss=nn.functional.cross_entropy(z,y[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    loss_sum+=loss.detach()*len(idx)
                    correct+=(z.detach().argmax(1)==y[idx]).sum()
                sched.step()
                row=[epoch,float(correct/len(a)),float(loss_sum/len(a)),time.monotonic()-start]
                assert np.isfinite(row).all()
                w.writerow(row)
                print(scale,seed,row,flush=True)
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        metrics={'train_top1':acc(net,a,y),'validation_top1':acc(net,b,vy)}
        torch.save({'state_dict':net.state_dict(),'metrics':metrics,'scale':scale,'seed':seed,'epoch':20},dest)
        write(f'air_train_{scale}_{seed}_metrics.json',metrics)
        print('DONE air train',scale,seed,metrics,flush=True)

def freeze(scale):
    paths=[RUN/f'air_model_{scale}_{s}.pt' for s in SEEDS]
    paths += [RUN/f'aircraft_{part}_{scale}.npy' for part in ('train','val','test')]
    paths += [RUN/f'aircraft_{part}_index.npz' for part in ('train','val','test')]
    paths += [RUN/f for f in ('aircraft_protocol_locked.json','aircraft_donors.json','aircraft_split_audit.json',
                             'aircraft_reused_functions.json','environment.json','reproduce.sh')]
    paths += [RUN/'scripts'/f for f in ('aircraft.py','aircraft_prepare.py','air_frontend.py','air_geometry.py','paired_factorial.py')]
    write(f'air_freeze_{scale}.json',{'files':{str(p.relative_to(RUN)):sha(p) for p in paths},
          'seed':SEEDS,'draws':[0,1,2],'protocol_b_sha':sha(MAN)})

@torch.inference_mode()
def evaluate(scale):
    locked=json.loads((RUN/f'air_freeze_{scale}.json').read_text())
    for rel,h in locked['files'].items():
        assert sha(RUN/rel)==h
    assert sha(MAN)==locked['protocol_b_sha']
    native,idx=load('test',scale)
    y,groups=idx['labels'],idx['groups']
    assert len(y)==1300 and len(np.unique(groups))==385
    proto=json.loads(MAN.read_text())
    by_id={row['id']:row for row in proto['splits']['test']}
    donors=json.loads((RUN/'aircraft_donors.json').read_text())
    assert len({v[role]['stem'] for v in donors.values() for role in ('low','high')})==770
    bp=make_bp_mask_sz(224,torch.device('cuda'),0.02,0.30)
    nets=[]
    for seed in SEEDS:
        obj=torch.load(RUN/f'air_model_{scale}_{seed}.pt',map_location='cpu',weights_only=True)
        assert obj['scale']==scale and obj['seed']==seed and obj['epoch']==20
        m=model()
        m.load_state_dict(obj['state_dict'])
        nets.append(m.eval())
    protected=np.zeros((224,224),bool)
    k=(224-scale)//2
    protected[k:k+scale,k:k+scale]=True
    scores=np.zeros((3,3,len(y),6,7),np.float32)
    extra=np.zeros((3,len(y),2,7),np.float32)
    verified_donors=set()
    input_diagnostics={'fractional_pixels':0,'gain_float_pixels':0,'fractional_reaches_network':0}
    for h in range(3):
        for lo in range(0,len(y),32):
            hi=min(lo+32,len(y))
            views=[]
            diagnostic=[]
            for i in range(lo,hi):
                row=by_id[idx['ids'][i]]
                st=row['stem']
                assert st==groups[i]
                background=[]
                for role in ('low','high'):
                    d=donors[st][role]
                    x,yy,_=d['patches'][h]
                    img=scene(d['stem'])
                    if d['stem'] not in verified_donors:
                        assert pixel_sha(img)==d['image_sha']
                        verified_donors.add(d['stem'])
                    background.append(img[yy:yy+224,x:x+224])
                pack=compose_canvas_suite_224(scene(st),row['box'],scale,*background)
                view=six_views(pack['clean_donor'],pack['clut_donor'],protected)
                input_diagnostics['fractional_pixels']+=int(np.count_nonzero(view[4:]!=np.rint(view[4:])))
                input_diagnostics['gain_float_pixels']+=int(view[4:].size)
                views.append(view)
                if h==0:
                    np.testing.assert_array_equal(pack['native'],native[i])
                    diagnostic.append([pack['native'],pack['reasm_cos2']])
            stacked=np.asarray(views)
            inp=torch.from_numpy(stacked.reshape(-1,224,224)).cuda()
            x=torch.cat([frontend(a,bp) for a in inp.split(96)])
            paired=x.reshape(-1,6,*x.shape[1:])
            diff=(paired[:,2:4,0]!=paired[:,4:6,0]).flatten(2).any(-1)
            input_diagnostics['fractional_reaches_network']+=int(diff.sum())
            for j,m in enumerate(nets):
                scores[j,h,lo:hi]=torch.cat([m(a) for a in x.split(96)]).cpu().numpy().reshape(-1,6,7)
            if diagnostic:
                bx=frontend(torch.from_numpy(np.asarray(diagnostic).reshape(-1,224,224)).cuda(),bp)
                for j,m in enumerate(nets):
                    extra[j,lo:hi]=m(bx).cpu().numpy().reshape(-1,2,7)
        print(f'air eval {scale} draw {h} done',flush=True)
    assert input_diagnostics['fractional_pixels']>0 and np.isfinite(scores).all()
    input_diagnostics['gain_round_pair_count']=3*len(y)*2
    assert input_diagnostics['fractional_reaches_network']>0
    assert len(verified_donors)==770
    write(f'aircraft_input_diagnostics_{scale}.json',input_diagnostics)
    pack=dict(logits=scores,labels=y,groups=groups,ids=idx['ids'],views=np.array(list('ABCDEF')),seeds=np.array(SEEDS),draw_ids=np.arange(3))
    np.savez_compressed(RUN/f'aircraft_scores_{scale}.npz',**pack)
    np.savez_compressed(RUN/f'aircraft_extra_{scale}.npz',logits=extra,labels=y,groups=groups,ids=idx['ids'],views=['native','reassembled'],seeds=SEEDS)
    rows=analyze(pack,10000,20270111)
    with (RUN/f'aircraft_estimates_{scale}.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'DONE air eval {scale}',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('train','freeze','test'))
    parser.add_argument('scale',type=int,choices=SCALES)
    arg=parser.parse_args()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    {'train':train,'freeze':freeze,'test':evaluate}[arg.mode](arg.scale)
