"""Variable positive-branch capacity and explicit zero-column support.
All actual positive coordinates physically assigned, omitted zeros declared by
current HKB support only; no fabricated branch or inactive-column delivery.
"""
from dataclasses import dataclass
from itertools import product
from fractions import Fraction
from hashlib import sha256
import json,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import _compositions,PacketPin
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y478.support_lane import coords

def _hash(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class Column:
 positions:tuple;actual_branches:tuple;electrodes:tuple;gains:tuple;width:int;physical_k:int;tree_sha:str
 @classmethod
 def fit(cls,tree,positions):
  p=tuple(positions);a=tuple(sorted(valid(tree))) if p else ();b,e,g=tuple(zip(*a)) if a else ((),(),());return cls(p,b,e,g,tree.d,tree.k,BranchCodec.pin(tree))
 def verify(self,tree):
  if self!=type(self).fit(tree,self.positions):raise ValueError('stale or forged current positive-branch map')
 def __post_init__(self):
  if len(set(self.positions))!=len(self.positions) or any(type(p) is not int or not 0<=p<128 for p in self.positions) or len(self.actual_branches)!=len(self.electrodes) or len(self.gains)!=len(self.actual_branches) or len(set(self.actual_branches))!=len(self.actual_branches) or len(set(self.electrodes))!=len(self.electrodes) or any(not 0<=b<self.physical_k for b in self.actual_branches) or any(not 0<=e<self.width for e in self.electrodes) or any(not math.isfinite(g) or g<=1e-6 for g in self.gains):raise ValueError('invalid native column geometry')
  if self.positions and not self.actual_branches:raise ValueError('required positive coordinates without physical branches')
  if not self.positions and self.actual_branches:raise ValueError('zero column may not have assigned physical lanes')

@dataclass(frozen=True)
class FlexPlan:
 columns:tuple;opportunities:tuple;assignments:tuple;counts:tuple;peak_bound:tuple;total_bound:tuple;searched_pairs:int;digest:str
 @property
 def ticks(self):return len(self.opportunities)

def plan(columns,opportunities,*,limit=200000):
 c=tuple(columns);op=np.asarray(opportunities)
 if len(c)!=2 or any(type(x) is not Column for x in c) or op.dtype!=bool or op.ndim!=3 or op.shape[1]!=2 or not 1<=len(op)<=128 or any(x.physical_k!=op.shape[2] for x in c) or not any(x.positions for x in c):raise ValueError('explicit physical geometry/opportunities')
 if type(limit) is not int or not 1<=limit<=2_000_000:raise ValueError('bounded search')
 T=len(op);choices=[];cost=[];comps=[]
 for z,x in enumerate(c):
  gain=tuple(Fraction(1)/Fraction.from_float(float(g)) for g in x.gains);ch=[];pr=[]
  for t in range(T):
   ordered=tuple(sorted((b for b,physical in enumerate(x.actual_branches) if op[t,z,physical]),key=lambda b:(gain[b],b)));ch.append(ordered);pr.append(tuple(sum((gain[b] for b in ordered[:k]),Fraction()) for k in range(len(ordered)+1)))
  choices.append(ch);cost.append(pr);comps.append(_compositions(tuple(map(len,ch)),len(x.positions),limit))
 n=len(comps[0])*len(comps[1]);
 if not n or n>limit:raise ValueError('insufficient or bounded variable-capacity search')
 best=None
 for a,b in product(*comps):
  v=tuple(cost[0][t][a[t]]+cost[1][t][b[t]] for t in range(T));key=(max(v),sum(v,Fraction()),a,b)
  if best is None or key<best:best=key
 peak,total,*counts=best;ass=[]
 for z,x in enumerate(c):
  slots=[(t,choices[z][t][j]) for j in range(len(x.actual_branches)) for t in range(T) if j<counts[z][t]];ass.append(tuple((p,t,b) for p,(t,b) in zip(x.positions,slots,strict=True)))
 op_tuple=tuple(tuple(tuple(map(bool,b)) for b in r) for r in op);ass=tuple(ass);counts=tuple(counts);pin=_hash([[x.__dict__ for x in c],op_tuple,ass,counts]);return FlexPlan(c,op_tuple,ass,counts,(peak.numerator,peak.denominator),(total.numerator,total.denominator),n,pin)

@dataclass(frozen=True)
class QualifiedFlex:
 source_pin:str;field_sha:str;generation:str;positive:tuple;zero_mask_sha:str;physical:FlexPlan;zones:tuple;map_sha:str
 def verify(self,q,m,trees):
  if self!=build(q,m,trees,np.asarray(self.physical.opportunities)):raise ValueError('stale/forged current support or geometry')

def build(q,m,trees,opportunities):
 p=q.validate(m);before=p.payload;pos=coords(q,m);cols=tuple(Column.fit(t,a) for t,a in zip(trees,pos,strict=True));mp=plan(cols,opportunities);mask=p.h().reshape(2,128)>0;zero=sha256((~mask).tobytes()).hexdigest();zones=tuple(sorted(set(int(i)//8 for i in np.flatnonzero(np.any(p.h()>0,axis=1)))));assert q.validate(m).payload==before
 return QualifiedFlex(p.source_pin,p.h_sha,q.generation,pos,zero,mp,zones,_hash([p.source_pin,p.h_sha,q.generation,pos,zero,mp.digest,zones]))

def schedule(route,q,m,trees,pin,dose,mode='temporal'):
 route.verify(q,m,trees);pin.verify(q,m);p=q.validate(m);before=p.payload;field=p.h().reshape(2,128);mp=route.physical
 if not math.isfinite(dose) or dose<=0 or mode not in ('temporal','sham'):raise ValueError('defined dose/mode')
 ds=[]
 for z,c in enumerate(mp.columns):
  a=np.zeros((mp.ticks,c.width),float)
  for j,t,b in mp.assignments[z]:a[t,c.electrodes[b]]=field[z,j]/c.gains[b]
  if mode=='sham':
   for t in range(mp.ticks):
    e=[c.electrodes[b] for p,tt,b in mp.assignments[z] if tt==t];a[t,e]=a[t,e[::-1]]
  ds.append(a)
 scale=dose/sum(float(a.sum()) for a in ds);assert math.isfinite(scale) and scale>0 and q.validate(m).payload==before;return [a*scale for a in ds],scale

def inverse(route,ds,scale):
 if not math.isfinite(scale) or scale<=0:raise ValueError('explicit scale')
 mp=route.physical;out=np.zeros((2,128),float)
 for z,c in enumerate(mp.columns):
  a=np.asarray(ds[z]);mask=np.zeros((mp.ticks,c.width),bool)
  if a.shape!=mask.shape or not np.isfinite(a).all():raise ValueError('malformed configured drive')
  for p,t,b in mp.assignments[z]:mask[t,c.electrodes[b]]=True;out[z,p]=a[t,c.electrodes[b]]*c.gains[b]/scale
  if np.any(a[~mask]!=0):raise ValueError('unassigned or zero-column physical drive')
 return out
