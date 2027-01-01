"""Secondary pre-held ablation over same locked calibration data; no held fit."""
import json,sys
from pathlib import Path
from run import METHODS,fit,arrays,metrics,sha,canonical,selection
AB={'context_only':('ctx_gap',),'absolute_context':('abs','ctx_gap'),'relative_context':('rel','ctx_gap'),'joint_only_context':('joint','ctx_gap')}
METHODS.update(AB)
if sys.argv[1]=='lock':
 assert not Path('held.json').exists()
 train=Path('train.json').read_bytes();cal=Path('cal.json').read_bytes()
 pp={m:fit(json.loads(train)['rows'],json.loads(cal)['rows'],m) for m in AB}
 lock={'train_sha':sha(train),'cal_sha':sha(cal),'primary_lock_sha':sha(Path('policy.json').read_bytes()),'code_sha':sha(Path('ablate.py').read_bytes()),'policies':pp}
 Path('ablation_policy.json').write_bytes(canonical(dict(locked=lock,sha256=sha(canonical(lock)))));print(json.dumps(lock,indent=2),flush=True)
elif sys.argv[1]=='evaluate':
 wrapper=json.loads(Path('ablation_policy.json').read_bytes());l=wrapper['locked'];assert sha(canonical(l))==wrapper['sha256']
 for p,k in [('train.json','train_sha'),('cal.json','cal_sha'),('policy.json','primary_lock_sha'),('ablate.py','code_sha')]:assert sha(Path(p).read_bytes())==l[k]
 rows=json.loads(Path('held.json').read_bytes())['rows'];summ={m:metrics(arrays(rows,m),x['policy']) for m,x in l['policies'].items()};Path('ablation_summary.json').write_bytes(canonical(summ));print(json.dumps(summ,indent=2),flush=True)
