import copy,numpy as np,pytest
from .policy import fit,feature,target,fixed,persistence

def panel(seed,cohort):
 rows=[]
 for i in range(6):
  k=i%4;h=np.zeros((8,2),dtype=bool);h[:k,:]=True;counts=[[k,k],[2*k,2*k],[3*k,3*k]];rows.append(dict(pre=dict(atp=[.9,.8],ado=[.1,.2],load=[.2,.3],global_ado=.1,phase='awake'),history=h.tolist(),context=i%4,counts=counts,h='immutable'))
 return dict(seed=seed,cohort=cohort,rows=rows)

def test_frozen_policy_no_factual_input():
 p=fit([panel(1,'fit'),panel(2,'fit')],[panel(3,'cal')],'full');q=panel(4,'held')['rows'][3];before=copy.deepcopy(q);a=p.predict(q);assert q==before;other=dict(q,h='different',counts=[[0,0]]*3);assert p.predict(other)==a;assert p.guard>=0
 assert p.predict(dict(q,pre=dict(q['pre'],phase='sleep')))['horizon'] is None

def test_owner_disjoint_and_chemistry_control():
 with pytest.raises(ValueError):fit([panel(1,'fit')],[panel(1,'cal')],'chem')
 p=fit([panel(1,'fit')],[panel(3,'cal')],'chem');assert p.mode=='chem';assert fixed(panel(4,'held')['rows'][0],24)['horizon']==24
 assert persistence(panel(4,'held')['rows'][0])['horizon'] is None

def test_verified_native_window_summary():
 import json
 from pathlib import Path
 a=json.loads(Path(__file__).with_name('actual.json').read_text());assert a['physical_ticks']==2420 and len(a['raw_manifest'])==15 and len(a['held'])==36
 for m in ('full','chem'):assert a['summary'][m]['forecast']==0
 assert [a['summary'][f'fixed{h}']['available'] for h in (8,16,24)]==[10,28,31]
 assert a['summary']['persistence']['false_forecast']==17
