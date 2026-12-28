import ast
import csv
import functools
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from audit import RUN, REPO, sha, write

BASE=Path('/myfile/dataset/aircraft1point0/data')
AR=Path('/myfile/experiment/CL_SIPC_AIRSHIP_20261129')
MAN=AR/'manifests/protocol_aircraft.json'
BUNDLE=Path('/myfile/mycode/eoc_saratrx/分类整理/最新论文代码整合包/CL-SIPC_按论文顺序资料/04_实验')
EXCERPT=BUNDLE/'代码/飞机背景置换和配对统计_原代码摘录.py'
SCALES=(150,188)
SEED=20270111

def isolate():
    text=EXCERPT.read_text()
    functions={n.name:ast.get_source_segment(text,n) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    code='import cv2\nimport numpy as np\n\n'+'\n\n'.join(functions[n] for n in ('crop_scene_window_u8','make_cos2px_inner_mask','compose_canvas_suite_224'))+'\n'
    source=Path('/myfile/projects/clsipc_frozen_20261226_123351/代码/stage2_atr/stage7_final_source_locked_20261128/stage7a_source_attribution_and_freeze.py')
    src=source.read_text()
    names={'make_bp_mask_sz','build_anti_agc_4ch_sz'}
    code2='import torch\nimport torch.nn.functional as F\n\nLOCAL_IMG_SIZE = 112\n\n'
    code2+='\n\n'.join(ast.get_source_segment(src,n) for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name in names)+'\n'
    for name, expected in [('air_geometry.py', code), ('air_frontend.py', code2)]:
        path=RUN/'scripts'/name
        if path.exists():
            if path.read_text()!=expected:
                raise ValueError(f'Existing source copy differs from original: {path}')
        else:
            with path.open('x') as f:
                f.write(expected)
    write('aircraft_reused_functions.json',{'geometry':str(EXCERPT),'geometry_sha':sha(EXCERPT),'frontend':str(source),'frontend_sha':sha(source)})

@functools.lru_cache(maxsize=12)
def scene(st):
    with Image.open(BASE/'JPEGImages'/f'{st}.jpg') as im:
        return np.asarray(im.convert('L'))

def annotations(st):
    root=ET.parse(BASE/'Annotations'/f'{st}.xml')
    return [(obj.findtext('name'), tuple(int(obj.findtext(f'bndbox/{c}')) for c in ('xmin','ymin','xmax','ymax')))
            for obj in root.findall('object')]

def pixel_sha(img):
    return hashlib.sha256(np.asarray(img.shape,dtype=np.int64).tobytes()+img.tobytes()).hexdigest()

def donor(st):
    xml=BASE/'Annotations'/f'{st}.xml'
    if not xml.is_file():
        return None
    img=scene(st)
    h,w=img.shape
    if min(h,w)<240:
        return None
    occ=np.zeros_like(img,dtype=bool)
    for _,(x0,y0,x1,y1) in annotations(st):
        occ[max(0,y0-20):min(h,y1+21),max(0,x0-20):min(w,x1+21)]=True
    g=np.random.default_rng(int.from_bytes(hashlib.sha256(f'IG27-air-donor|{st}'.encode()).digest()[:8],'big'))
    choices={}
    for _ in range(10):
        y,x=int(g.integers(h-223)),int(g.integers(w-223))
        p=img[y:y+224,x:x+224]
        if occ[y:y+224,x:x+224].any() or (p==0).mean()>.15:
            continue
        choices[(x,y)]=float((p.mean()+np.percentile(p,92))/2)
    if len(choices)<3:
        return None
    return float(np.median(list(choices.values()))),st,pixel_sha(img),[(x,y,s) for (x,y),s in list(choices.items())[:3]]

def hist_audit():
    obj=json.loads((BUNDLE/'数据/飞机_封存报告对应条目.json').read_text())['data']
    with (BUNDLE/'数据/表III_飞机结果.csv').open(encoding='utf-8-sig') as fh:
        tab=list(csv.DictReader(fh))
    rows=[]
    for r in tab:
        model=obj['models'][r['model']]
        c=next(v for k,v in model['conditions'].items() if 'Terminal' in k)
        p=next(iter(model['paired'].values()))
        assert c['oa_mean']==float(r['terminal_pct']) and p['n_groups']==385 and p['n_samples']==1300
        pct=c['oa_mean']
        candidates={str(r):[k for k in range(1300*r+1) if round(100*k/(1300*r),2)==pct] for r in (1,3)}
        rows.append({'model':r['model'],'core_px':int(r['core_px']),'oa_terminal':pct,'single_or_three_run_feasible_counts':candidates,
                     'archived_condition_stats':model['conditions'],'archived_paired_stats':p})
    write('aircraft_table_iii_audit.json',{'rows':rows,
          'verified':'archived OA mean/SD and receiver-scene grouped paired bootstrap function; sample count 1300, groups 385',
          'missing':'Original predictions, model checkpoints, exact input/seed reduction and donor assignment not recovered. Three-seed averaging numerically possible for 29.49 but is not proven from the available records.'})

def main():
    isolate()
    from air_geometry import crop_scene_window_u8
    hist_audit()
    proto=json.loads(MAN.read_text())
    sets={k:{r['stem'] for r in v} for k,v in proto['splits'].items()}
    all_stems=set.union(*sets.values())
    assert len(all_stems)==sum(map(len,sets.values()))==1922
    with ThreadPoolExecutor(max_workers=8) as pool:
        valid_digests=dict(zip(sorted(all_stems),pool.map(lambda st:pixel_sha(scene(st)), sorted(all_stems))))
    assert len(set(valid_digests.values()))==len(valid_digests)
    outside=sorted({p.stem for p in (BASE/'JPEGImages').glob('*.jpg')}-all_stems)
    with ThreadPoolExecutor(max_workers=8) as pool:
        proposed=[p for p in pool.map(donor,outside) if p is not None]
    used=set(valid_digests.values())
    candidates=[]
    for r in sorted(proposed):
        if r[2] not in used:
            candidates.append(r); used.add(r[2])
    receivers=sorted(sets['test'])
    n=len(receivers)
    if len(candidates)<2*n:
        raise RuntimeError(f'Insufficient independent donor scenes: {len(candidates)} need {2*n}')
    g=np.random.default_rng(SEED)
    low=g.permutation(n); high=g.permutation(n)
    donors={receiver:{label:{'stem':r[1],'image_sha':r[2],'patches':r[3],'score':r[0]}
        for label,r in [('low',candidates[low[i]]),('high',candidates[-n+high[i]])]} for i,receiver in enumerate(receivers)}
    write('aircraft_split_audit.json',{'counts':{s:[len(proto['splits'][s]),len(v)] for s,v in sets.items()},
          'full_scene_unique_decoded':len(valid_digests),'donor_candidates_unique_decoded':len(candidates),
          'donor_scenes_assigned':2*n,'protocol_b_sha':sha(MAN),'scene_sha256':valid_digests,
          'note':'Dedup at scene ID and exact decoded pixels. Same aircraft in distinct original scenes cannot be ruled out.'})
    write('aircraft_donors.json',donors)
    crop_order={}
    for split,rows in proto['splits'].items():
        assert len(set(r['id'] for r in rows))==len(rows)
        ids,labels,groups=[],[],[]
        ims={c:[] for c in SCALES}
        for r in sorted(rows,key=lambda x:(x['stem'],x['id'])):
            box=tuple(r['box'])
            x0,y0,x1,y1=box
            symbol=(r['class'],tuple(map(int,box)))
            assert symbol in annotations(r['stem'])
            cx,cy=(x0+x1)/2,(y0+y1)/2
            w,h=max(x1-x0,4),max(y1-y0,4)
            for c in SCALES:
                m=112/c
                window=(cx-m*w,cy-m*h,cx+m*w,cy+m*h)
                ims[c].append(crop_scene_window_u8(scene(r['stem']),window,224))
            ids.append(r['id']); labels.append(proto['classes'].index(r['class']));groups.append(r['stem'])
        for c,images in ims.items():
            np.save(RUN/f'aircraft_{split}_{c}.npy',np.asarray(images))
        np.savez(RUN/f'aircraft_{split}_index.npz',ids=ids,labels=labels,groups=groups,classes=proto['classes'])
        print(split,len(rows),flush=True)

if __name__=='__main__':
    main()
