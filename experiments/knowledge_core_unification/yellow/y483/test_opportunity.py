import dataclasses,copy
import pytest,numpy as np
from experiments.knowledge_core_unification.yellow.y483.opportunity import fit,evaluate,feature,_cal_threshold

def panel(owner,cohort):
 rng=np.random.default_rng(owner);rows=[]
 for i in range(100):
  event=i%3==0;z=1. if event else -1.;rows.append(dict(tick=i+1,pre_tick=i,history_end=i,column=0,event=event,pre=dict(chem=rng.normal(size=2).tolist(),phys=[z],q=[0.],history=[float((i-1)%3==0)],threshold=z,safe=True)))
 return dict(owner=owner,cohort=cohort,rows=rows)

def test_predictive_physiology_and_frozen_owner_split():
 f=[panel(1,'fit'),panel(2,'fit')];c=[panel(3,'cal'),panel(4,'cal')];h=[panel(5,'held'),panel(6,'held')];m=fit(f,c,'phys');assert m.threshold is not None;ev=evaluate(m,h);assert all(r['fp']==0 and r['tp']>=30 for r in ev)
 with pytest.raises(ValueError):evaluate(m,[panel(1,'held')])
 # Current outcome and arbitrary frame never used as features.
 a=h[0]['rows'][0];b=copy.deepcopy(a);b['event']=not a['event'];b['frame']={'future_label':True};assert m.predict(a)==m.predict(b)

def test_calibration_refuses_false_or_empty_evidence():
 assert _cal_threshold([[(.5,True,True),(.6,True,False)]])==(None,[])
 assert _cal_threshold([[(.9,True,True)]])==(None,[])
 t,n=_cal_threshold([[(.8,True,True),(.2,True,False)],[(.7,True,True),(.4,True,False)]]);assert t==.7 and n==[(1,0),(1,0)]

def test_chemical_and_ood_gate():
 m=fit([panel(1,'fit')],[panel(3,'cal')],'phys');r=panel(5,'held')['rows'][0];r['pre']['safe']=False;assert m.predict(r)['status']=='chemical_refusal';r['pre']['safe']=True;r['pre']['phys']=[1e6];assert m.predict(r)['status']=='out_of_fit_domain'

def test_noncausal_and_overlap():
 f=[panel(1,'fit')];c=[panel(1,'cal')]
 with pytest.raises(ValueError):fit(f,c,'phys')
 c=[panel(2,'cal')];c[0]['rows'][0]['history_end']=c[0]['rows'][0]['tick']
 with pytest.raises(ValueError):fit(f,c,'phys')

def test_bad_pre_values():
 r=panel(1,'fit')['rows'][0];r['pre']['phys']=[float('nan')]
 with pytest.raises(ValueError):feature(r,'phys')

def test_frozen_held_and_capture_receipts():
 import json
 from pathlib import Path
 p=Path(__file__).parent;a=json.loads((p/'actual.json').read_text());m=a['held'];assert len(json.loads((p/'raw_manifest.json').read_text()))==15
 for mode,n in [('chem',0),('phys',34),('phys_q',31),('recurrent',27),('history',0),('threshold',38),('persistence',0)]:assert len(m[mode])==6 and sum(r['tp'] for r in m[mode])==n and sum(r['fp'] for r in m[mode])==0
 assert sum(r['positives'] for r in m['threshold'])==494 and sum(r['n'] for r in m['threshold'])==1440
