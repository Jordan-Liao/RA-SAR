import ast
import json
from pathlib import Path
import sys

import numpy as np

RUN=Path(__file__).resolve().parents[1]
REPO=Path('/myfile/projects/RA-SAR-CL-SIPC')
name='stage2e_cloudhead_v2_20261127'
src=REPO/f'CL-SIPC/代码/stage2_atr/{name}/stage2e_cloudhead_v2.py'
prepared=Path(f'/myfile/projects/clsipc_frozen_20261226_123351/代码/stage2_atr/{name}')
sys.path.insert(0,str(prepared))
import stage2e_cloudhead_v2 as original
text=src.read_text()
tree=ast.parse(text)
fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='native_unseen_panel_c')
mesh=next(node for node in tree.body if isinstance(node,ast.Assign) and 'YY, XX = np.mgrid' in (ast.get_source_segment(text,node) or ''))
isolated='import math\n\nimport numpy as np\n\n'+ast.get_source_segment(text,mesh)+'\n\n'+ast.get_source_segment(text,fn)+'\n'
assert ast.get_source_segment(text,fn)==ast.get_source_segment(Path(original.__file__).read_text(),next(node for node in ast.parse(Path(original.__file__).read_text()).body if isinstance(node,ast.FunctionDef) and node.name==fn.name))
ns={}
exec(compile(isolated,str(src),'exec'),ns)
for seed in range(10):
    a=np.random.default_rng(seed+100).integers(0,256,(128,128),dtype=np.uint8)
    args=(a,None,None)
    np.testing.assert_array_equal(ns[fn.name](*args,np.random.default_rng(seed),False),
                                  original.native_unseen_panel_c(*args,np.random.default_rng(seed),False))
(RUN/'scripts/wall.py').open('x').write(isolated)
(RUN/'wall_source.json').open('x').write(json.dumps({'source':str(src),'prepared_original':original.__file__,'line':fn.lineno,'pixel_equal_seeds':list(range(10))},indent=2))
