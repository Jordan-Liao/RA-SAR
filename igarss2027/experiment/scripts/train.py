import argparse
import csv
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

RUN=Path(__file__).resolve().parents[1]
SEEDS=(1701,1702,1703)

def model():
    net=resnet18(weights=None,num_classes=40)
    net.conv1=nn.Conv2d(1,64,3,stride=1,padding=1,bias=False)
    nn.init.kaiming_normal_(net.conv1.weight,mode='fan_out',nonlinearity='relu')
    net.maxpool=nn.Identity()
    return net.cuda().to(memory_format=torch.channels_last)

def ids(part):
    ix=np.load(RUN/f'{part}_rows.npy')
    with (RUN/'split.csv').open() as f:
        rows=list(csv.DictReader(f))
    return [rows[i] for i in ix]

def data(part):
    raw=np.load(RUN/f'{part}_pixels.npy')
    labels=np.asarray([int(row['label']) for row in ids(part)])
    return torch.from_numpy(raw).cuda(),torch.tensor(labels,device='cuda')

def normalize(raw,norm):
    return ((raw[:,None].float()/255-norm['mean'])/norm['std']).contiguous(memory_format=torch.channels_last)

@torch.no_grad()
def accuracy(m,x,y,norm):
    m.eval()
    correct=0
    for a,b in zip(x.split(128),y.split(128)):
        correct+=int((m(normalize(a,norm)).argmax(1)==b).sum())
    return correct/len(y)

def main(seed):
    assert seed in SEEDS
    assert (RUN/'protocol_locked.json').is_file()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    train,y=data('train')
    val,vy=data('calibration')
    norm=json.loads((RUN/'normalization.json').read_text())
    net=model()
    optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=60,eta_min=1e-6)
    g=torch.Generator().manual_seed(seed)
    out=RUN/f'model_{seed}.pt'
    if out.exists():
        raise FileExistsError(out)
    with (RUN/f'curve_{seed}.csv').open('x',newline='',buffering=1) as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','train_online_top1','train_loss','lr','sec'])
        for epoch in range(1,61):
            start=time.monotonic()
            net.train()
            order=torch.randperm(len(train),generator=g).cuda()
            loss_sum=torch.zeros((),device='cuda')
            correct=torch.zeros_like(loss_sum)
            for idx in order.split(128):
                z=net(normalize(train[idx],norm))
                loss=nn.functional.cross_entropy(z,y[idx])
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
                loss_sum+=loss.detach()*len(idx)
                correct+=(z.detach().argmax(1)==y[idx]).sum()
            lr=optim.param_groups[0]['lr']
            sched.step()
            row=[epoch,float(correct/len(train)),float(loss_sum/len(train)),lr,time.monotonic()-start]
            assert np.isfinite(row).all()
            writer.writerow(row)
            print(seed,row,flush=True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    metrics={'train_top1':accuracy(net,train,y,norm),'calibration_top1':accuracy(net,val,vy,norm)}
    with out.open('xb') as f:
        torch.save({'seed':seed,'state_dict':net.state_dict(),'epoch':60,'metrics':metrics},f)
    (RUN/f'train_{seed}_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print('DONE',seed,metrics,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    main(parser.parse_args().seed)
