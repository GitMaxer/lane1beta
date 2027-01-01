"""Detached event-history zone controller; no source/answer features in learned
state. Only committed current native event masks may be observations; provenance
is external. Model assumes IID next masks; expected wait is a model estimate,
not a native availability guarantee. No intervention authority.
"""
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y556.map import choose,bound,EXACT_ASSIGNMENT_CAP
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair,unpair
MASKS=tuple(i for i in range(16) if i.bit_count()<=2)
FAST=F(1,2);SLOW=F(7,8);PRIOR=F(1,11)
@dataclass(frozen=True)
class History:
 owner:str
 next_tick:int
 fast:tuple
 slow:tuple
 observations:int
 chain:str
 seal:str=''
 def material(self):return {k:v for k,v in asdict(self).items() if k!='seal'}
def _seal(h):return replace(h,seal=digest(h.material()))
def begin(owner,next_tick):
 if not isinstance(owner,str) or len(owner)!=64 or type(next_tick) is not int or next_tick<1:raise ValueError('owner and absolute next tick')
 v=((0,1),)*len(MASKS);return _seal(History(owner,next_tick,v,v,0,digest([owner,next_tick])))
def check(h):
 if type(h) is not History or h.seal!=digest(h.material()) or len(h.fast)!=len(MASKS) or len(h.slow)!=len(MASKS) or any(unpair(x)<0 for x in (*h.fast,*h.slow)) or h.observations<0:raise ValueError('current history seal')
def observe(h,owner,frame,*,kind):
 check(h)
 if kind!='committed' or owner!=h.owner or frame['tick']!=h.next_tick:raise ValueError('only next actual committed event; no preview or foreign observation')
 mask=sum((1<<z for z,v in enumerate(events(frame,h.next_tick,4,2)) if v),0)
 if mask not in MASKS:raise ValueError('native top2')
 idx=MASKS.index(mask)
 fast=tuple(pair(FAST*unpair(v)+int(i==idx)) for i,v in enumerate(h.fast));slow=tuple(pair(SLOW*unpair(v)+int(i==idx)) for i,v in enumerate(h.slow))
 return _seal(History(h.owner,h.next_tick+1,fast,slow,h.observations+1,digest([h.chain,digest(frame),mask,h.next_tick])))
def distribution(h,mode):
 check(h)
 def one(values):
  v=tuple(unpair(x)+PRIOR for x in values);t=sum(v,F(0));return tuple(x/t for x in v)
 fast,slow=one(h.fast),one(h.slow)
 if mode=='fast':return fast
 if mode=='slow':return slow
 if mode=='mix':return tuple((a+b)/2 for a,b in zip(fast,slow))
 raise ValueError('predeclared history timescale')
def decrement(d,mask):return tuple(max(0,v-int(bool(mask&(1<<z)))) for z,v in enumerate(d))
@lru_cache(maxsize=200000)
def expectation(d,dist):
 """Exact rational absorbing recursion for stationary independent future masks.
 E[d]=(1+sum(progress prob*E[d']))/P(progress). No time leak."""
 if not any(d):return F(0)
 p=F(0);v=F(1)
 for mask,w in zip(MASKS,dist,strict=True):
  nxt=decrement(d,mask)
  if nxt!=d:p+=w;v+=w*expectation(nxt,dist)
 if p<=0:raise ValueError('infinite expected wait')
 return v/p
def select(support,caps,safe,h,mode,*,cells=128,active_cap=2):
 """Whole-facet geometry ranking by explicit learned source-free history.
 Returns a detached assignment hypothesis, not Y556/Y557 authority."""
 check(h);g=choose(support,caps,safe,cells=cells,active_cap=active_cap);x=np.asarray(support);active=tuple(map(int,np.flatnonzero(x.any(axis=1))));sizes=tuple(int(x[i].sum()) for i in active);dist=distribution(h,mode)
 options=[tuple(z for z in range(4) if safe[z] and caps[z]>=max(3,n)) for n in sizes]
 if g.zones!=4 or active_cap!=2:raise ValueError('fixed four-zone top2')
 states=math.prod(map(len,options))
 if states>EXACT_ASSIGNMENT_CAP:return dict(status='search_cap_refusal',physical_authority=False,states=states,history_sha=h.seal)
 best=None;chosen=None;counts=0
 for a in product(*options):
  if any(a.count(z)>cells//4 for z in range(4)):continue
  p=bound(a,sizes,caps,active_cap)
  if p is None:continue
  key,d=p;counts+=1
  rank=(expectation(d,dist),key[0],key[1],key[2],a)
  if best is None or rank<best:best=rank;chosen=(a,d)
 if chosen is None:raise ValueError('no legal assignment')
 a,d=chosen
 return dict(status='detached_hypothesis',physical_authority=False,history_sha=h.seal,mode=mode,active_facets=active,assignment=a,demand=d,baseline_demand=g.demand,baseline_assignment=tuple(g.facet_zone[i] for i in active),estimated_wait=pair(best[0]),baseline_estimated_wait=pair(expectation(g.demand,dist)),states=states,legal=counts)
def replay_opportunity(d,frames):
 """Stock equal-history opportunity only, not delivered source or qualified
 read. At most one batch per witnessed own-spike/Mesh event per zone."""
 initial=tuple(d);remain=initial;finish=None
 for i,f in enumerate(frames):
  mask=sum(1<<z for z,v in enumerate(events(f,f['tick'],4,2)) if v)
  remain=decrement(remain,mask)
  if not any(remain) and finish is None:finish=i+1
 return dict(horizon=len(frames),demand=initial,remaining=remain,complete_tick=finish,served=sum(initial)-sum(remain),required=sum(initial),physical_authority=False)
