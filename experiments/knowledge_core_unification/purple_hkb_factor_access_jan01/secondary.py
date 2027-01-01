"""Pre-held secondary empirical risk alternatives for equal-input fixed metric."""
from pathlib import Path
from dataclasses import asdict
import json,itertools
from factor import *
from factor import _prepared,_metrics
from world import Field

def restore(raw):
 return [( [dict(r)|{'field':Field(tuple((i,l,tuple(w)) for i,l,w in r['field']))} for r in x['rows']], {f:{k:(Field(tuple((i,l,tuple(w)) for i,l,w in d['field'])),tuple(tuple(p) for p in d['pins'])) for k,d in bank.items()} for f,bank in x['banks'].items()} ) for x in raw]
def fit_risk(train,cal,factor,weights,target):
 ready={c:(_prepared(train,factor,weights,c),_prepared(cal,factor,weights,c)) for c in GRID[2]};best=None;n=0
 for args in itertools.product(*GRID):
  p=Policy(*args);tr,cv=ready[p.min_coverage];a,b=_metrics(tr,p),_metrics(cv,p)
  if min(a['accepted'],b['accepted'])<12 or a['wrong']/a['accepted']>target or b['wrong']/b['accepted']>target or any(x['correct']==0 for x in (*a['worlds'].values(),*b['worlds'].values())):continue
  n+=1;rank=(b['correct'],-b['wrong'],a['correct'],-a['wrong'],-p.max_distance,p.min_margin,p.min_coverage)
  if best is None or rank>best[0]:best=(rank,p,a,b)
 if best is None:p=Policy(0.,1.,1.,False);a,b=eval_policy(train,factor,weights,p),eval_policy(cal,factor,weights,p)
 else:_,p,a,b=best
 assert a==eval_policy(train,factor,weights,p) and b==eval_policy(cal,factor,weights,p)
 return dict(policy=asdict(p),train=a,cal=b,feasible=n)
if __name__=='__main__':
 assert not any(Path('.').glob('held-*.json'));primary=json.loads(Path('policy.json').read_bytes());l=primary['locked'];assert sha(l)==primary['sha256'];tr=json.loads(Path('train.json').read_bytes());cv=json.loads(Path('cal.json').read_bytes());assert sha(tr)==l['train_sha'] and sha(cv)==l['cal_sha'];train=restore(tr);cal=restore(cv)
 policies={f'uniform_risk{int(r*100)}':{f:fit_risk(train,cal,f,(1/8,)*8,r) for f in FACTORS} for r in (.05,.10,.20)}
 lock=dict(primary_sha=primary['sha256'],train_sha=l['train_sha'],cal_sha=l['cal_sha'],secondary_code_sha=sha256(Path('secondary.py').read_bytes()).hexdigest(),policies=policies);Path('secondary_policy.json').write_bytes(encode(dict(locked=lock,sha256=sha(lock))));print(json.dumps(lock,indent=2))
