"""Frozen learned access geometry only: route-family/type labels, never identities."""
from dataclasses import dataclass,asdict
from hashlib import sha256
import itertools,numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from world import FACETS,SPLITS,marker_world
LABELS=(0,1,2,3)
GRID=((.025,.05,.10,.20,.35,.55,.80,1.2,2.,4.),(.02,.05,.10,.20,.35,.5,.75,1.),(.5,.75,1.))
def sha(x):return sha256(encode(x)).hexdigest()
def vector(field):
 x=np.zeros((len(FACETS),4));known=np.zeros(len(FACETS),bool);idx={v:i for i,v in enumerate(FACETS)}
 for i,l,w in field.rows:
  require(i in idx,'explicit marker facet schema');j=idx[i];known[j]=True;x[j]=[l/63.,*w]
 return x,known
@dataclass(frozen=True)
class Theta:
 centers:tuple
 scale:tuple
 schema:tuple=FACETS
 version:str='purple.access-theta.v1'
 @property
 def pin(self):return sha(asdict(self))
@dataclass(frozen=True)
class Policy:
 max_distance:float
 min_margin:float
 min_coverage:float
 enabled:bool=True
@dataclass(frozen=True)
class RouteScore:
 best:int|None
 distances:tuple
 margin:float|None
 coverage:float
 status:str

def fit(rows):
 """Only actual source marker field and route-family label. No content/answer."""
 xs=[];ms=[];ys=[]
 for r in rows:
  if r['label'] is None:continue
  require(r['label'] in LABELS and len(r['pins'])>=2,'qualified marker route-label source');x,m=vector(r['field']);xs.append(x);ms.append(m);ys.append(r['label'])
 x=np.array(xs);mask=np.array(ms);y=np.array(ys);centers=[]
 for lab in LABELS:
  m=mask[y==lab];a=x[y==lab];require(np.all(m.sum(0)>0),'known fit axes per family');centers.append((a*m[:,:,None]).sum(0)/m.sum(0)[:,None])
 centers=np.array(centers);res=(x-centers[y])**2;var=(res*mask[:,:,None]).sum(0)/mask.sum(0)[:,None];scale=np.sqrt(var+.05**2)
 return Theta(tuple(tuple(tuple(map(float,row)) for row in a) for a in centers),tuple(tuple(map(float,row)) for row in scale))
def scores(theta,field):
 x,m=vector(field);coverage=float(m.mean())
 if not m.any():return RouteScore(None,(),None,coverage,'unknown_marker')
 c=np.asarray(theta.centers);s=np.asarray(theta.scale);d=np.mean(((c[:,m,:]-x[m,:])/s[m,:])**2,axis=(1,2));order=sorted(range(4),key=lambda j:(float(d[j]),j));return RouteScore(order[0],tuple(map(float,d)),float(d[order[1]]-d[order[0]]),coverage,'scored')
def choose(score,policy):
 if not policy.enabled or score.status!='scored' or score.best is None:return None
 if score.distances[score.best]<=policy.max_distance and score.margin>1e-8 and score.margin>=policy.min_margin and score.coverage>=policy.min_coverage:return score.best
 return None
def mark_rows(split):
 rows=[]
 for seed in SPLITS[split]:rows+=marker_world(seed,split)
 return rows
def scored(theta,rows):return [dict(seed=r['seed'],kind=r['kind'],label=r['label'],score=asdict(scores(theta,r['field'])),source_key=r['source_key'],pins=r['pins'],field=r['field'].rows) for r in rows]
def metrics(rows,p):
 per={};accepted=right=0
 for r in rows:
  v=choose(RouteScore(**r['score']),p);a=v is not None;c=a and v==r['label'];accepted+=int(a);right+=int(c);s=per.setdefault(str(r['seed']),dict(accepted=0,correct=0,wrong=0));s['accepted']+=int(a);s['correct']+=int(c);s['wrong']+=int(a and not c)
 return dict(accepted=accepted,correct=right,wrong=accepted-right,worlds=per)
def calibrate(train,cal):
 best=None;feasible=0
 for args in itertools.product(*GRID):
  p=Policy(*args);a,b=metrics(train,p),metrics(cal,p)
  if a['wrong'] or b['wrong'] or min(a['correct'],b['correct'])<12 or any(x['correct']==0 for x in (*a['worlds'].values(),*b['worlds'].values())):continue
  feasible+=1;rank=(b['correct'],a['correct'],-p.max_distance,p.min_margin,p.min_coverage)
  if best is None or rank>best[0]:best=(rank,p,a,b)
 if best is None:
  p=Policy(0.,1.,1.,False);a,b=metrics(train,p),metrics(cal,p)
 else:_,p,a,b=best
 return p,a,b,feasible
