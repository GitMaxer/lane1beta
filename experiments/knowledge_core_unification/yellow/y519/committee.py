"""Pre-only owner-robust lower-margin committee. No future labels or route."""
from dataclasses import dataclass,asdict
from hashlib import sha256
import json,math
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy,fit

PAD=.25;SPREAD=.25
VIEWS=('phys','phys_q','recurrent')
METHODS=('single_phys_margin','loo_phys_min','loo_phys_robust','loo_multiview_robust')
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def req(c,why):
 if not c:raise ValueError(why)
def logit(s):return float(math.log(max(s,1e-12)/max(1-s,1e-12)))
def pre_gate(row):
 p=row['pre'];return bool(p['safe'] and p['pre_refr_any'])
def prep(row):
 p=dict(row['pre']);p['safe']=pre_gate(row);return dict(row,pre=p)
@dataclass(frozen=True)
class Member:
 view:str;left_out:int|None;model:dict;negative_by_owner:tuple;bound:float|None;identity:str
 def policy(self):return Policy(**self.model)
 def value(self,row):
  q=self.policy();s,domain=q.score({'pre':row['pre']});return logit(s),domain

def member(f,c,view,left_out=None):
 train=[p for p in f if p['owner']!=left_out] if left_out is not None else f
 m=fit(train,c,view,alpha=4.,minimum=1,max_false=0,ood_limit=8.)
 # Out-of-fold negative envelope only for that member's omitted owner;
 # full-fit single margin control uses training negatives (weaker provenance).
 pool=([p for p in f if p['owner']==left_out] if left_out is not None else f)+c
 neg=[]
 for p in pool:
  vals=[]
  for r in p['rows']:
   if r['event'] or not pre_gate(r):continue
   s,dom=m.score(r)
   if dom:vals.append(logit(s))
  neg.append((p['owner'],len(vals),max(vals) if vals else None))
 bound=max(q[2] for q in neg)+PAD if all(q[1]>0 for q in neg) else None
 data=dict(view=view,left_out=left_out,model=asdict(m),negative_by_owner=tuple(neg),bound=bound);return Member(**data,identity=digest(data))

@dataclass(frozen=True)
class Committee:
 name:str;members:tuple;penalty:float;admitted:bool;identity:str
 def predict(self,row,*,diagnostic=False):
  safe=pre_gate(row);margins=[];domains=[]
  for m in self.members:
   v,dom=m.value(row);domains.append(dom);margins.append(None if m.bound is None else v-m.bound)
  if any(v is None for v in margins):return dict(accepted=False,status='negative_envelope_refusal',margin=None,spread=None)
  lo=min(margins);spread=max(margins)-lo;value=lo-self.penalty*spread
  if not safe:status='chemical_or_pre_refr_refusal'
  elif not all(domains):status='member_ood_refusal'
  elif not self.admitted and not diagnostic:status='committee_calibration_refusal'
  else:status='availability_forecast' if value>0 else 'margin_refusal'
  return dict(accepted=bool(status=='availability_forecast'),status=status,margin=float(value),spread=float(spread),member_min=float(lo))

def make(name,ms,*,admitted=False):
 req(name in METHODS and len(ms)>0,'fixed committee')
 penalty=0. if name in ('single_phys_margin','loo_phys_min') else SPREAD
 data=dict(name=name,members=tuple(ms),penalty=penalty,admitted=bool(admitted));return Committee(**data,identity=digest(dict(name=name,members=[m.identity for m in ms],penalty=penalty,admitted=bool(admitted))))

def evaluate(q,owners,*,diagnostic=False):
 out=[]
 for p in owners:
  eps=[];tp=fp=unk=stock=reach=0
  for ep in p['episodes']:
   ztrue=[0,0];e=dict(tp=0,fp=0,unknown=0,stock=0,reach=0,ood=0)
   for r in ep['rows']:
    d=q.predict(r,diagnostic=diagnostic);e['ood']+=d['status']=='member_ood_refusal'
    if not d['accepted']:continue
    y=r['union'];e['unknown']+=int(y is None)
    if y is not None:e['tp']+=int(y);e['fp']+=int(not y);ztrue[r['column']]+=int(y)
    e['stock']+=int(r['stock_event']);e['reach']+=int(r['reachable'] is True)
   e['both2']=min(ztrue)>=2;e['both3']=min(ztrue)>=3;e['zone_tp']=ztrue;eps.append(e);tp+=e['tp'];fp+=e['fp'];unk+=e['unknown'];stock+=e['stock'];reach+=e['reach']
  out.append(dict(owner=p['owner'],tp=tp,fp=fp,unknown=unk,stock=stock,reach=reach,both2=sum(e['both2'] for e in eps),both3=sum(e['both3'] for e in eps),episodes=eps))
 return out

def summary(rows):
 return {k:sum(r[k] for r in rows) for k in ('tp','fp','unknown','stock','reach','both2','both3')}

def from_dict(d):
 ms=tuple(Member(view=m['view'],left_out=m['left_out'],model=m['model'],negative_by_owner=tuple(tuple(v) for v in m['negative_by_owner']),bound=m['bound'],identity=m['identity']) for m in d['members'])
 for m in ms:
  req(m.identity==digest({k:v for k,v in asdict(m).items() if k!='identity'}),'sealed member identity')
  bound=max(q[2] for q in m.negative_by_owner)+PAD if all(q[1]>0 for q in m.negative_by_owner) else None
  req(m.bound==bound,'member negative envelope bound')
 q=make(d['name'],ms,admitted=d['admitted']);req(q.identity==d['identity'] and q.penalty==d['penalty'],'sealed committee identity');return q
