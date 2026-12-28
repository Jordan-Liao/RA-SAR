import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from PIL import Image

RUN = Path(__file__).resolve().parents[1]
REPO = Path('/myfile/projects/RA-SAR-CL-SIPC')
P2 = REPO/'SCATTERING_RELIABILITY_PHASE2'
SOURCE = Path('/myfile/dataset/ATRNet-STAR/Ground_Range/Amplitude_8bit/amplitude/EOC_scene/train')
OLD = Path('/myfile/projects/clsipc_fixedcore_41J943/full/paired_predictions.npz')
SLOTS = {'train':[5,6,7,8,9], 'calibration':[2,3], 'test':[0,11], 'embargo':[1,4,10]}
EXPECTED = {'train':(8160,80), 'calibration':(3264,32), 'test':(3264,32), 'embargo':(4896,48)}

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(path, value):
    with (RUN/path).open('x') as out:
        json.dump(value,out,ensure_ascii=False,indent=2)

def main():
    rows=json.loads((P2/'results/p2/split.json').read_text())
    p0=Path(json.loads((P2/'configs/p2_independent.json').read_text())['metadata'])
    with p0.open() as f:
        meta={r['sample_id']:r for r in csv.DictReader(f)}
    assert len(rows)==len(meta)==19584
    assert sorted(r['tif'] for r in rows)==[p.relative_to(SOURCE).as_posix() for p in sorted(SOURCE.glob('*/*.tif'))]
    groups, hashes, pols = defaultdict(set),defaultdict(set),defaultdict(list)
    cache = {k:[] for k in ('train','calibration','test')}
    train_sum=train_sq=0
    for i,r in enumerate(rows):
        m=meta[r['tif']]
        assert (r['scene'],r['band'],r['depression'],r['azimuth'],r['acquisition'],r['label'],r['polarization']) == (m['scene'],m['band'],int(m['dep']),int(m['az']),m['pass_group'],int(m['sorted_class_idx']),m['pol'])
        assert r['box']==[int(m['box_'+k]) for k in ('x0','y0','x1','y1')] and m['box_valid']=='1'
        assert r['class_name']==Path(r['tif']).parts[0]==m['class_name']
        slot=(r['azimuth']%360)//30
        part=r['part']
        assert slot in SLOTS[part]
        with Image.open(SOURCE/r['tif']) as im:
            a=np.asarray(im)
        assert a.shape==(128,128) and a.dtype==np.uint8
        h=hashlib.sha256(a.tobytes(order='C')).hexdigest()
        assert r['pixel_sha256']==h and h.startswith(m['pixel_sha256_16'])
        hashes[h].add(part)
        groups[part].add(r['acquisition'])
        pols[(r['acquisition'],r['label'])].append(r['polarization'])
        if part in cache:
            cache[part].append((i,a))
        if part=='train':
            train_sum+=a.sum(dtype=np.int64)
            train_sq+=np.square(a.astype(np.int64)).sum()
        if (i+1)%4096==0:
            print(f'Decoded {i+1}/19584',flush=True)
    assert all(len(v)==1 for v in hashes.values()) and len(hashes)==len(rows)
    assert len(set.union(*groups.values()))==sum(map(len,groups.values()))==192
    assert all(sorted(p)==['HH','HV','VH','VV'] for p in pols.values())
    assert {r['label']:r['class_name'] for r in rows}==dict(enumerate(sorted({r['class_name'] for r in rows})))
    stats={}
    for k,(n,ng) in EXPECTED.items():
        sub=[r for r in rows if r['part']==k]
        assert len(sub)==n and len(groups[k])==ng and len({r['label'] for r in sub})==40
        stats[k]={'chips':n,'groups':ng,'classes':40,'absolute_slots':SLOTS[k]}
    with np.load(OLD,allow_pickle=False) as d:
        old_ids={Path(x).with_suffix('.tif').relative_to(SOURCE).as_posix() for x in d['ids']}
    old_groups={r['acquisition'] for r in rows if r['tif'] in old_ids}
    test_ids={r['tif'] for r in rows if r['part']=='test'}
    denom=8160*128*128
    mean=float(train_sum/denom/255)
    std=float(np.sqrt(train_sq/denom-(train_sum/denom)**2)/255)
    write('audit.json',{'parts':stats,'row_count':len(rows),'unique_decoded_digests':len(hashes),'cross_partition_pixel_duplicates':0,'group_overlap':0,'four_polarizations_verified':True,'pilot_overlap':{'test_chips':len(test_ids&old_ids),'test_groups':len(groups['test']&old_groups),'pilot_chips':len(old_ids)},'historical_exposure':{'Lean R4 test chips historically fitted':3264,'P2 SmallGridCNN': 'prior P2 test evaluated; model crops to [16,112) and has perturbation lineage; excluded','186K_notest':'sample-level membership unverified; excluded','new_models':'random initialization; P2 train only in training, BN and normalization'},'historical_lineage':json.loads((P2/'results/p2/lineage_audit.json').read_text()),'input':str(SOURCE),'git_commit':subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),'git_status':subprocess.check_output(['git','-C',str(REPO),'status','--short'],text=True).strip(),'p2_split_sha':sha(P2/'results/p2/split.json'),'p0_sha':sha(p0)})
    with (RUN/'split.csv').open('x',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    for part,data in cache.items():
        indices,imgs=zip(*data)
        np.save(RUN/f'{part}_pixels.npy',np.stack(imgs))
        np.save(RUN/f'{part}_rows.npy',np.asarray(indices))
    write('normalization.json',{'mean':mean,'std':std,'n_train_pixels':denom,'source':'P2 train A only'})
    print(stats,flush=True)

if __name__=='__main__':
    main()
