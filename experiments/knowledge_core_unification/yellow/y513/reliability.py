"""Source-independent action-reliability g. Learn only verified paid route
outcomes; skipped/missing observations are not negative labels. No changes h,
weights or physiological chemistry. Explicit adaptive/frozen/lag-label control.
"""
from dataclasses import dataclass,asdict
from fractions import Fraction as F
from hashlib import sha256
import json,math
import numpy as np

def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def fraction(v):
 if not isinstance(v,(tuple,list)) or len(v)!=2 or any(type(x) is not int for x in v) or v[1]<=0:raise ValueError('exact rational dose')
 return F(*v)
def pair(x):return (x.numerator,x.denominator)
@dataclass(frozen=True)
class Local:
 success:int=0;failure:int=0;last_paid:int=-1
@dataclass(frozen=True)
class State:
 cells:tuple;tick:int;previous_label:bool|None;mode:str;chain:str

def init(mode,clock):
 if mode not in ('adaptive','frozen','lag') or type(clock) is not int or clock<0:raise ValueError('fixed controller and actual clock')
 return State(tuple(Local() for _ in range(8)),clock,None,mode,digest([mode,clock]))
def context(z,history):
 if type(z) is not int or z not in (0,1) or len(history)!=8 or any(len(x)!=2 or any(type(v) is not bool for v in x) for x in history):raise ValueError('actual preceding event history')
 # Context uses last own/peer event only, no source address or factual h.
 return 4*z+2*int(history[-1][z])+int(history[-1][1-z])
def mean(c):return F(c.success+1,c.success+c.failure+2)

def decide(s,history,eligible,costs,remaining,*,tick,temperature=1.):
 if tick!=s.tick+1 or len(eligible)!=2 or any(type(v) is not bool for v in eligible) or len(costs)!=2 or not math.isfinite(temperature) or temperature!=1.:raise ValueError('fixed causal before-tick decision contract')
 costs=tuple(fraction(v) for v in costs);budget=fraction(remaining)
 if min(costs)<0 or budget<0:raise ValueError('nonnegative exact dose')
 keys=[context(z,history) for z in range(2)];posterior=[mean(s.cells[k]) for k in keys]
 # Fixed posterior prior, threshold and eight-tick re-exploration, chosen before data.
 score=[posterior[z]/costs[z] if eligible[z] and costs[z]>0 else F(0) for z in range(2)]
 feasible=[bool(eligible[z] and costs[z]>0 and (s.mode=='frozen' or posterior[z]>=F(2,5) or s.cells[keys[z]].last_paid<0 or tick-s.cells[keys[z]].last_paid>=8)) for z in range(2)]
 priorities=sorted(range(2),key=lambda z:(-score[z],z));allow=[False,False];remain=budget
 for z in priorities:
  if feasible[z] and costs[z]<=remain:allow[z]=True;remain-=costs[z]
 # Temperature-controlled weights separate from h; weights are reporting/local
 # priorities, never multiplied into physical factual amplitudes.
 g=np.zeros(2,dtype='f8');ids=np.flatnonzero(feasible)
 if len(ids):
  a=np.array([float(score[z]) for z in ids]);u=np.exp((a-a.max())/temperature);g[ids]=u/u.sum()
 data=dict(prior=s.chain,tick=tick,history=[list(v) for v in history],keys=keys,eligible=list(eligible),costs=[pair(v) for v in costs],remaining=pair(budget),mode=s.mode,posterior=[pair(v) for v in posterior],priority=priorities,weights=g.tolist(),temperature=temperature,allow=allow)
 return dict(data,sha=digest(data))

def update(s,decision,observations):
 # One verification object per column: actual current paid branch dose and
 # actual qualified success. Unknown or absent observation cannot be fitted.
 if decision['sha']!=digest({k:v for k,v in decision.items() if k!='sha'}) or decision['prior']!=s.chain or decision['tick']!=s.tick+1:raise ValueError('current decision provenance')
 expected=decide(s,decision['history'],decision['eligible'],decision['costs'],decision['remaining'],tick=decision['tick'],temperature=decision['temperature'])
 if digest(expected)!=digest(decision) or len(observations)!=2:raise ValueError('deterministic pre-state receipt')
 cells=list(s.cells);previous=s.previous_label;events=[]
 for z,o in enumerate(observations):
  if o is None:continue
  if not decision['allow'][z] or o['tick']!=decision['tick'] or o['zone']!=z or not isinstance(o['receipt_sha'],str) or len(o['receipt_sha'])!=64 or any(c not in '0123456789abcdef' for c in o['receipt_sha']):raise ValueError('current performed action and receipt')
  dose=fraction(o['dose']);y=o['qualified']
  if dose<=0 or dose!=fraction(decision['costs'][z]) or type(y) is not bool:raise ValueError('only actual positive paid branch and verified label')
  k=decision['keys'][z];c=cells[k];label=y if s.mode=='adaptive' else previous if s.mode=='lag' else None
  if s.mode!='frozen':cells[k]=Local(c.success+int(label is True),c.failure+int(label is False),decision['tick'])
  # Lag uses already observed prior label (including prior column on this
  # completed tick), not future. No effect on already executed actions.
  previous=y;events.append(dict(zone=z,actual_label=y,learned_label=label,receipt_sha=o['receipt_sha'],dose=pair(dose)))
 chain=digest([s.chain,decision['sha'],events,[asdict(c) for c in cells],previous])
 return State(tuple(cells),decision['tick'],previous,s.mode,chain),dict(events=events,chain=chain)
