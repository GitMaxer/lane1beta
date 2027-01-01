"""Constrained event-history geometry, no permission to deliver or update h.
Use all observed contiguous committed neutral windows as safety comparisons
against the support-only map. This is empirical dominance on known
history, not future safety. Source-free mask model only ranks admitted
assignments; no tuning from held windows.
"""
from fractions import Fraction as F
from itertools import product
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y556.map import choose,bound,EXACT_ASSIGNMENT_CAP
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y565.learn import begin,observe,distribution,expectation
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair

def history(owner,frames):
 if not frames:raise ValueError('actual committed observations required')
 h=begin(owner,frames[0]['tick']);masks=[]
 for f in frames:
  h=observe(h,owner,f,kind='committed');masks.append(tuple(map(int,events(f,f['tick'],4,2))))
 return h,tuple(masks)
def windows(masks):
 """All nonempty contiguous past windows, not a future/circular forecast."""
 totals=set()
 for i in range(len(masks)):
  v=[0]*4
  for x in masks[i:]:
   v=[a+b for a,b in zip(v,x,strict=True)];totals.add(tuple(v))
 return tuple(sorted(totals))
def remain(d,w):return sum(max(0,a-b) for a,b in zip(d,w,strict=True))
def dominates(d,base,ws):
 return sum(d)<=sum(base) and all(remain(d,w)<=remain(base,w) for w in ws)
def select(support,caps,safe,owner,frames,*,cells=128,active_cap=2):
 """One fixed fast/slow mixture ranking constrained by observed prefix
 windows. No held temporal frames; all legal whole-facet assignments."""
 h,masks=history(owner,frames);ws=windows(masks);dist=distribution(h,'mix')
 g=choose(support,caps,safe,cells=cells,active_cap=active_cap);x=np.asarray(support);active=tuple(map(int,np.flatnonzero(x.any(axis=1))));sizes=tuple(int(x[i].sum()) for i in active);base=g.demand
 if g.zones!=4 or active_cap!=2:raise ValueError('four zone top2')
 opts=[tuple(z for z in range(4) if safe[z] and caps[z]>=max(3,n)) for n in sizes];states=math.prod(map(len,opts))
 if states>EXACT_ASSIGNMENT_CAP:return dict(status='search_cap_refusal',physical_authority=False,states=states)
 # The support-only chart is always the incumbent; ties keep its exact
 # assignment, not a chart churn with no forecast improvement.
 ba=tuple(g.facet_zone[i] for i in active);base_key=bound(ba,sizes,caps,active_cap)[0]
 best=(expectation(base,dist),base_key[0],base_key[1],base_key[2],0,ba);chosen=(ba,base)
 considered=admitted=0;bad_demands=set();legal_demands=set()
 for ass in product(*opts):
  if any(ass.count(z)>cells//4 for z in range(4)):continue
  p=bound(ass,sizes,caps,active_cap)
  if p is None:continue
  key,d=p;considered+=1;legal_demands.add(d)
  if not dominates(d,base,ws):bad_demands.add(d);continue
  admitted+=1
  rank=(expectation(d,dist),key[0],key[1],key[2],int(ass!=ba),ass)
  if rank<best:best=rank;chosen=(ass,d)
 ass,d=chosen
 return dict(status='detached_hypothesis',physical_authority=False,history_sha=h.seal,window_sha=digest(ws),windows=len(ws),states=states,legal=considered,admitted=admitted,distinct_demands=len(legal_demands),rejected_demands=len(bad_demands),active_facets=active,assignment=ass,demand=d,baseline_assignment=ba,baseline_demand=base,wait=pair(best[0]),baseline_wait=pair(expectation(base,dist)),changed=ass!=ba)
