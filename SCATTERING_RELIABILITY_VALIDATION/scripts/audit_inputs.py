import hashlib
import json
from pathlib import Path
import platform

p = Path(__file__).resolve().parents[1]
cfg = json.loads((p/'configs/frozen.json').read_text())
f = Path(cfg['frozen_run'])
stage = f/'代码/stage2_atr'
cfg0 = json.loads((f/'配置.json').read_text())
files = [Path(cfg0['backbone']), p.parent/'CL-SIPC/代码/fixed_core_attribution.py',
         p.parent/'release_sample_last_asc/sar_last_stage1/sar_last_aggregation.py',
         p/'configs/frozen.json', p/'experiment_plan.md', p/'scripts/run.py', f/'代码哈希.json']
files += sorted(stage.glob('stage7_final*/stage7*.json'))
files += sorted(stage.glob('stage7_final*/seed*.pt'))
files += sorted(stage.glob('stage5_full*/seed*.pt'))
files += sorted(stage.glob('stage2e_cloud*/M1_MLP_v2/**/*'))
files += [Path(cfg['historical_fixed_core'])/'paired_predictions.npz',
          Path(cfg['historical_fixed_core'])/'summary.json']
def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**22), b''):
            sha.update(chunk)
    return sha.hexdigest()

for k,v in cfg0.items():
    if isinstance(v,str):
        assert Path(v).exists(), k
manifest = json.loads((f/'代码哈希.json').read_text())
for rel, sha in manifest.items():
    assert digest(f/'代码'/rel) == sha, rel
a = {'data_paths':cfg0, 'design':cfg, 'platform':platform.platform(),
     'sha256':{str(x.resolve()):digest(x) for x in files if x.is_file()},
     'verified_prepared_code_files':len(manifest),
     'scope':'source-only new inference; real-target archived audit',
     'expected_chip_counts':{'source_train':19584,'master_test':4896,'target_factory':31843,'target_urban':41901,'target_woodland':4047}}
(p/'data_and_model_audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n')
