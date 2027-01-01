"""Independent learned factor metrics; no identity parameters or answer labels."""
from dataclasses import dataclass,asdict
from hashlib import sha256
import itertools,numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.microfield.geometry import VERTICES
from world import FACETS,SPLITS,marker_world
FACTORS=('context','role');GRID=((.002,.005,.01,.02,.035,.05,.08,.12,.2,.3),(.001,.003,.006,.01,.02,.035,.05,.08),(.4,.6,.75,1.))
def sha(x):return sha256(encode(x)).hexdigest()
def vector(f):
 x=np.zeros((8,3));known=np.zeros(8,bool);idx={v:i for i,v in enumerate(FACETS)}
 for i,l,w in f.rows:
  require(i in idx,'factor marker schema');j=idx[i];known[j]=True;x[j]=np.r_[np.asarray(w)@VERTICES/np.sqrt(6),l/(63*np.sqrt(2))]
 return x,known
def residual(a,b):
 x,k=vector(a);y,m=vector(b);return np.sum((x-y)**2,axis=1),k&m
@dataclass(frozen=True)
class Theta:
 weights:dict
 schema:tuple=FACETS
 version:str='purple.factor-metric-theta.v1'
 @property
 def pin(self):return sha(asdict(self))
@dataclass(frozen=True)
class Policy:
 max_distance:float
 min_margin:float
 min_coverage:float
 enabled:bool=True
@dataclass(frozen=True)
class Score:
 winner:str|None
 score:float|None
 margin:float|None
 coverage:float
 status:str
 ranked:tuple
 veto:tuple=()

def fit(data):
 weights={}
 for factor in FACTORS:
  ps=np.zeros(8);pn=np.zeros(8);ns=np.zeros(8);nn=np.zeros(8)
  for rows,banks in data:
   for r in rows:
    if r['factor']!=factor or r['label'] is None:continue
    require(len(r['pins'])>=2,'actual observed marker groups');x=r['field']
    for key,(f,pins) in banks[factor].items():
     d,m=residual(x,f);require(len(pins)>=2,'qualified descriptor')
     if key==r['label']:ps+=d*m;pn+=m
     else:ns+=d*m;nn+=m
  require(np.all(pn>0)&np.all(nn>0),'fit facet support');pos=ps/pn;neg=ns/nn
  w=np.clip((neg-pos)/(pos+.01),.02,20.);w/=w.sum();weights[factor]=tuple(map(float,w))
 return Theta(weights)

def metric(field,other,weights):
 d,m=residual(field,other);w=np.asarray(weights);coverage=1. if m.all() else float(w[m].sum())
 return (float((d[m]*w[m]).sum()/coverage),coverage) if coverage>0 else (None,0.)

def score(bank,field,weights,policy,unqualified=None):
 # Qualified descriptor bank only; all unresolved raw variants are separate veto.
 rows=[]
 for key,(f,pins) in sorted(bank.items()):
  d,c=metric(field,f,weights)
  if d is not None and c>=policy.min_coverage:rows.append((key,d,c))
 rows.sort(key=lambda r:(r[1],r[0]));veto=[]
 if unqualified:
  for key,variants in sorted(unqualified.items()):
   for f,pin in variants:
    d,c=metric(field,f,weights)
    if d is not None and c>=policy.min_coverage and d<=policy.max_distance:veto.append((key,d,c,pin))
 if not rows:return Score(None,None,None,0.,'no_qualified_descriptor',tuple(rows),tuple(veto))
 best=rows[0];margin=rows[1][1]-best[1] if len(rows)>1 else 1.
 ok=policy.enabled and best[1]<=policy.max_distance and margin>=policy.min_margin and margin>1e-8 and not veto
 return Score(best[0] if ok else None,best[1],margin,best[2],'candidate_only' if ok else 'unqualified_competitor' if veto else 'uncertain',tuple(rows),tuple(veto))

def data(split):return [marker_world(seed,split) for seed in SPLITS[split]]
def eval_policy(data,factor,weights,p):
 worlds={};right=wrong=0
 for rows,banks in data:
  result=worlds.setdefault(str(rows[0]['seed']),dict(correct=0,wrong=0,known=0))
  for r in rows:
   if r['factor']!=factor:continue
   result['known']+=int(r['label'] is not None);s=score(banks[factor],r['field'],weights,p)
   if s.winner is None:continue
   good=s.winner==r['label'];right+=int(good);wrong+=int(not good);result['correct']+=int(good);result['wrong']+=int(not good)
 return dict(correct=right,wrong=wrong,accepted=right+wrong,worlds=worlds)
def _prepared(data,factor,weights,min_coverage):
 values=[]
 permissive=Policy(1e9,0.,min_coverage)
 for rows,banks in data:
  for r in rows:
   if r['factor']!=factor:continue
   s=score(banks[factor],r['field'],weights,permissive)
   values.append((r['seed'],s.winner is not None,s.winner is not None and s.winner==r['label'],s.score if s.score is not None else 1e9,s.margin if s.margin is not None else -1.,r['label'] is not None))
 a=np.array(values);return a[:,0].astype(int),a[:,1].astype(bool),a[:,2].astype(bool),a[:,3],a[:,4],a[:,5].astype(bool)
def _metrics(a,p):
 seeds,valid,good,d,m,known=a;accept=valid&(d<=p.max_distance)&(m>=p.min_margin)&p.enabled;right=int((accept&good).sum());wrong=int((accept&~good).sum());worlds={str(x):dict(correct=int((accept&good&(seeds==x)).sum()),wrong=int((accept&~good&(seeds==x)).sum()),known=int((known&(seeds==x)).sum())) for x in np.unique(seeds)}
 return dict(correct=right,wrong=wrong,accepted=right+wrong,worlds=worlds)
def fit_policy(train,cal,factor,weights):
 ready={c:(_prepared(train,factor,weights,c),_prepared(cal,factor,weights,c)) for c in GRID[2]};best=None;feasible=0
 for args in itertools.product(*GRID):
  p=Policy(*args);tr,cv=ready[p.min_coverage];a,b=_metrics(tr,p),_metrics(cv,p)
  if a['wrong'] or b['wrong'] or min(a['correct'],b['correct'])<12 or any(x['correct']==0 for x in (*a['worlds'].values(),*b['worlds'].values())):continue
  feasible+=1;rank=(b['correct'],a['correct'],-p.max_distance,p.min_margin,p.min_coverage)
  if best is None or rank>best[0]:best=(rank,p,a,b)
 if best is None:p=Policy(0.,1.,1.,False);a,b=eval_policy(train,factor,weights,p),eval_policy(cal,factor,weights,p)
 else:_,p,a,b=best
 assert a==eval_policy(train,factor,weights,p) and b==eval_policy(cal,factor,weights,p)
 return dict(policy=asdict(p),train=a,cal=b,feasible=feasible)
