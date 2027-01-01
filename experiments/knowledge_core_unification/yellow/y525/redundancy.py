"""Source-support-only redundancy in otherwise unused physical batch slots.
No new physical tick/batch promised; repeated measurements cost dose and may
reduce scale. Optimize mathematical deficiency under one entire batch loss.
"""
import itertools
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin

def deficiency(mask,observed):
 obs=set(observed);unresolved=0
 for i in range(32):
  idx=[4*i+j for j in range(3) if mask[4*i+j]];need=max(0,len(idx)-1)
  unresolved+=max(0,need-sum(j in obs for j in idx));unresolved+=int(mask[4*i+3] and 4*i+3 not in obs)
 return unresolved
def loss_profile(mask,batches):
 return tuple(deficiency(mask,[x for i,b in enumerate(batches) if i!=lost for x in b]) for lost in range(len(batches)))
def objective(mask,batches):
 p=loss_profile(mask,batches)
 return (sum(x==0 for x in p),-max(p,default=0),-sum(p))
@dataclass(frozen=True)
class Redundant:
 base:tuple;proposed:tuple;capacity:int;added:tuple;profile_base:tuple;profile_new:tuple;checked:int;exact:bool

def optimize(mask,original,capacity,*,limit=200000):
 mask=np.asarray(mask)
 if mask.shape!=(128,) or mask.dtype!=np.bool_ or type(capacity) is not int or not 1<=capacity<=128 or not 1<=limit<=200000:raise ValueError('fixed current support/capacity')
 base=tuple(tuple(b) for b in original)
 if any(len(b)>capacity or len(set(b))!=len(b) or any(type(x) is not int or not 0<=x<128 or not mask[x] for x in b) for b in base):raise ValueError('explicit positive support batches')
 if deficiency(mask,[x for b in base for x in b])!=0:raise ValueError('primary schedule must be independent complete')
 if not base:return Redundant(base,base,capacity,(),(),(),1,True)
 positive=tuple(np.flatnonzero(mask).tolist())
 # Exact enumeration of maximal fill per existing batch if bounded. Extra
 # measurements cannot increase mathematical deficiency; physical cost is
 # separately evaluated, and no amplitude enters this optimization.
 alternatives=[];count=1
 import math
 for b in base:
  cand=[x for x in positive if x not in b];n=min(capacity-len(b),len(cand));count*=math.comb(len(cand),n)
  if count>limit:break
  alternatives.append([tuple(b)+tuple(v) for v in itertools.combinations(cand,n)])
 if len(alternatives)==len(base) and count<=limit:
  best=None;out=None;checked=0
  for x in itertools.product(*alternatives):
   checked+=1;k=objective(mask,x)
   if best is None or k>best or (k==best and x<out):best=k;out=x
  exact=True
 else:
  out=[list(x) for x in base];checked=0
  # Greedy deterministic with all possible remaining single additions.
  while True:
   best=None;sel=None
   for j,b in enumerate(out):
    if len(b)>=capacity:continue
    for v in positive:
     if v in b:continue
     x=[list(u) for u in out];x[j].append(v);k=objective(mask,x);checked+=1
     if best is None or k>best or (k==best and (j,v)<sel):best=k;sel=(j,v)
   if sel is None:break
   out[sel[0]].append(sel[1])
  out=tuple(tuple(x) for x in out);exact=False
 added=tuple((j,v) for j,b in enumerate(out) for v in b if v not in base[j]);pb=loss_profile(mask,base);pn=loss_profile(mask,out)
 assert len(out)==len(base) and all(len(b)<=capacity for b in out) and objective(mask,out)>=objective(mask,base)
 return Redundant(base,out,capacity,added,pb,pn,checked,exact)
def for_packet(q,m,pin,columns,capacities):
 if type(q) is not QualifiedPacket or type(pin) is not PacketPin:raise ValueError('current source proof')
 pin.verify(q,m);p=q.validate(m);before=p.payload;mask=(p.h().reshape(2,128)>0)
 result=tuple(optimize(mask[z],columns[z],capacities[z]) for z in range(2));assert q.validate(m).payload==before;return result
