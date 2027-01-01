"""Trained-D-rest prospective policy transfer, fixed preference before held.
Only independently strict observational union head can enter new physical
pilot. Fallback uses known neutral-history gate, not relaxed threshold."""
from pathlib import Path
from hashlib import sha256
import json
from experiments.knowledge_core_unification.yellow.y512.policy import Gate,load,adapt,HISTORY_SHA,PASSIVE_SHA
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy as Domain
TRAINED_SHA='72da2d0b10bbc4814563df9eb7ea1c762b743c01b9ba6283fc9959638f3b6450'
PREFERENCE=('history','phys_q','recurrent','phys')
def seal(trained,held):
 s=load(trained,TRAINED_SHA);raw=Path(held).read_bytes();h=json.loads(raw)
 if h['seal_sha']!=TRAINED_SHA or h['regime']!='trained' or h['status']!='complete' or h['attempted_count']!=6 :raise ValueError('complete independent held owner panel')
 if h['admitted_count']!=6:return dict(trained_sha=TRAINED_SHA,held_sha=sha256(raw).hexdigest(),predeclared_preference=list(PREFERENCE),strict_eligible=[],selected=None,reason='not_all_held_owners_admitted')
 choices=[]
 for k in PREFERENCE:
  v=h['models']['union'][k];s0=v['summary']
  if s0['fp']==0 and s0['unknown']==0 and all(x['tp']>=1 and x['fp']==0 and x['unknown']==0 for x in v['typed']):
   choices.append(k)
 selected=choices[0] if choices else None
 return dict(trained_sha=TRAINED_SHA,held_sha=sha256(raw).hexdigest(),predeclared_preference=list(PREFERENCE),strict_eligible=choices,selected=selected)
class TrainedGate:
 def __init__(self,trained,held):
  self.admission=seal(trained,held);k=self.admission['selected']
  if k is None:raise ValueError('no strict trained union model; no trained arm')
  d=load(trained,TRAINED_SHA);self.base=Domain(**d['models']['union'][k]['model']);self.mode='history' # same pre-refractory and safety gate for all union heads; base.mode selects features
  self.identity=sha256((TRAINED_SHA+self.base.identity+':pre-refractory-necessary').encode()).hexdigest()
 def predict(self,row):return self.base.predict(row)
