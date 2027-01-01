import copy
from hashlib import sha256
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y489.adaptive import config,begin,predict,observe,replay,precompute,fast_counts

def panel():
 rows=[]
 for t in range(1,121):
  for z in range(2):
   ev=t%3==0;rows.append(dict(tick=t,column=z,event=ev,pre=dict(threshold=1. if ev else -.5+((t%7)*.01),safe=True)))
 return dict(owner=123,rows=rows)

def test_predict_then_update_and_external_h_immutable():
 c=config(2,.1,-1,2,bootstrap=.8);s=begin(c,1,0,1);h=np.array([.1,.2],dtype='f8');pin=sha256(h.tobytes()).hexdigest();d=predict(c,s,tick=1,voltage=.4,safe=True)
 a,r=observe(c,s,d,False,owner=1,zone=0);b,q=observe(c,s,d,True,owner=1,zone=0);assert a.negative_max==.4 and b.negative_max is None and d['threshold']==.8;assert a.learned_changes==1 and b.learned_changes==0;assert sha256(h.tobytes()).hexdigest()==pin
 with pytest.raises(ValueError):observe(c,a,d,True,owner=1,zone=0)

def test_warmup_and_bounds():
 c=config(2,.1,-1,1,bootstrap=.8);s=begin(c,1,0,1)
 for t,v,y in [(1,.9,True),(2,2.,False)]:
  d=predict(c,s,tick=t,voltage=v,safe=True);s,_=observe(c,s,d,y,owner=1,zone=0)
 d=predict(c,s,tick=3,voltage=3,safe=True);assert d['status']=='local_bound_refusal' and not d['accepted']
 d=predict(c,s,tick=3,voltage=3,safe=False);assert d['status']=='chemical_refusal'

def test_causal_shuffle_and_fast_counts():
 p=panel();c=config(4,.05,-1,2,bootstrap=.8);a,rows=replay(p,c);b=fast_counts(precompute(p),c);assert all(a[k]==b[k] for k in ('tp','fp','tp64','fp64','both64'));sh=config(4,.05,-1,2,'shuffle',bootstrap=.8);x,u=replay(p,sh);y,v=replay(p,sh);assert x==y and u==v
 # Change a future actual label; all earlier decisions/update receipts exact.
 q=copy.deepcopy(p);q['rows'][-1]['event']=not q['rows'][-1]['event'];_,w=replay(q,sh);assert u[:-1]==w[:-1]

def test_no_observation_and_tamper():
 c=config(0,.1,-1,2);s=begin(c,1,0,1);d=predict(c,s,tick=1,voltage=1,safe=True);assert d['status']=='missing_both_classes'
 bad=dict(d,accepted=True)
 with pytest.raises(ValueError):observe(c,s,bad,True,owner=1,zone=0)
 with pytest.raises(ValueError):predict(c,s,tick=2,voltage=1,safe=True)

def test_frozen_fresh_prequential_learning_summary():
 import json
 from pathlib import Path
 p=Path(__file__).parent;a=json.loads((p/'fresh.json').read_text());s=json.loads((p/'sealed_choices.json').read_text());assert a['seal_sha']==s['original_seal_sha'] and a['physical_ticks_reported_by_capture']==828
 for score,counts in [('voltage',(38,35,13)),('phys',(37,31,29))]:
  for name,n in zip(('adaptive','frozen','shuffle'),counts):assert a['models'][score][name]['summary']['tp']==n and a['models'][score][name]['summary']['fp']==0
 assert a['models']['voltage']['adaptive']['summary']['both2']==4 and a['models']['voltage']['frozen']['summary']['both2']==3
