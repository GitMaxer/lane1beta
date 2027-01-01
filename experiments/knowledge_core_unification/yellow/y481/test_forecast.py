import numpy as np,pytest
from .forecast import path_prob,best_slots,fit,actions,choose,success,NEXT0,NEXT1

def test_path_dynamic_exact_vs_independent_bruteforce():
 rng=np.random.default_rng(42);p=rng.uniform(.1,.9,(5,16));s=3;from itertools import product,combinations
 for indices in combinations(range(5),2):
  brute=0.
  for sequence in product((0,1),repeat=5):
   if not all(sequence[t] for t in indices):continue
   prob=1.;state=s
   for t,y in enumerate(sequence):prob*=p[t,state] if y else 1-p[t,state];state=NEXT1[state] if y else NEXT0[state]
   brute+=prob
  assert abs(path_prob(p,s,indices)-brute)<1e-14
 slots,value=best_slots(p,s,2);assert abs(value-max(path_prob(p,s,a) for a in combinations(range(5),2)))<1e-14;assert abs(value-path_prob(p,s,slots))<1e-14

def panel(seed,cohort):
 rows=[]
 for i in range(3):
  t=np.arange(32);v=np.stack(((t+i)%3==0,(t+i+1)%4==0),axis=1);rows.append(dict(pre=dict(atp=[.9,.8],ado=[.1,.2],load=[.2,.3],global_ado=.1,phase='awake'),history=v[:8].tolist(),events=v[8:].tolist(),context=i%4,h_sha='immutable'))
 return dict(seed=seed,cohort=cohort,rows=rows)

def test_frozen_model_does_not_read_future_and_unknown_dependence():
 m=fit([panel(1,'fit'),panel(2,'fit')],[panel(3,'cal')],'recurrent');r=panel(4,'held')['rows'][0];a=actions(m,r,(2,2));assert a==actions(m,dict(r,events=np.zeros((24,2),bool).tolist(),h_sha='changed'),(2,2));assert all(v['lower_joint']==max(0,sum(v['model_prob'])-1) for v in a)
 c=choose(a,.1);assert c is None or c in a
 assert actions(m,dict(r,pre=dict(r['pre'],phase='sleep')),(2,2))==()
 with pytest.raises(ValueError):fit([panel(1,'fit')],[panel(1,'cal')],'recurrent')

def test_actual_cold_forecast_failure_not_hidden():
 import json
 from pathlib import Path
 d=json.loads(Path(__file__).with_name('actual.json').read_text())['result']
 for scope in ('full','support'):
  for mode in ('recurrent','chem_phase'):assert d[scope][mode]['CAL_threshold'] is None and d[scope][mode]['summary']['accepted']==0
 assert d['full']['oracle_future_upper_bound']['summary']['success']==31 and d['support']['oracle_future_upper_bound']['summary']['success']==34
