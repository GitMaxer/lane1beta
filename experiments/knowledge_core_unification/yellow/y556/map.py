"""Independent multi-zone geometry g for immutable factual HKB h (64x4).
Whole facets stay four distinct coordinates in a native zone. Map selection
uses positive support, genuine capacity/control inputs, not amplitudes,
source identity, target or held answers. Detached map grants no event authority.
"""
from dataclasses import dataclass,asdict
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
from hashlib import sha256
import json,math
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket

EXACT_ASSIGNMENT_CAP=200_000
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def support_sha(x):return sha256(np.ascontiguousarray(x,dtype=np.bool_).tobytes()).hexdigest()

@lru_cache(None)
def bins(counts,cap):
 if not any(counts):return 0
 if any(n and i>cap for i,n in enumerate(counts,1)):return math.inf
 best=math.inf
 for pat in product(*(range(min(n,cap//i)+1) for i,n in enumerate(counts,1))):
  used=sum(i*c for i,c in enumerate(pat,1))
  if used and used<=cap:
   k=bins(tuple(n-c for n,c in zip(counts,pat)),cap)
   best=min(best,1+k)
 return best

def bound(assign,sizes,capacities,active_cap):
 counts=[[0]*4 for _ in capacities]
 for z,n in zip(assign,sizes,strict=True):counts[z][n-1]+=1
 demand=tuple(bins(tuple(c),k) if any(c) else 0 for c,k in zip(counts,capacities,strict=True))
 if any(not math.isfinite(x) for x in demand):return None
 lower=max(max(demand),(sum(demand)+active_cap-1)//active_cap)
 load=tuple(sum(i*n for i,n in enumerate(c,1)) for c in counts)
 ratio=max((F(n,k) for n,k in zip(load,capacities,strict=True) if n),default=F(0))
 return (lower,sum(demand),ratio,tuple(assign)),demand

@dataclass(frozen=True)
class ZoneMap:
 zones:int;cells:int;capacities:tuple;safe:tuple;active_cap:int
 facet_zone:tuple;facet_offset:tuple;support_sha:str
 demand:tuple;lower_ticks:int;total_events:int
 optimal:bool;search_states:int;identity:str
 def material(self):return {k:v for k,v in asdict(self).items() if k!='identity'}
 def report(self):return dict(zones=self.zones,capacities=self.capacities,safe=self.safe,active_cap=self.active_cap,demand=self.demand,lower_ticks=self.lower_ticks,total_events=self.total_events,optimal=self.optimal,search_states=self.search_states,identity=self.identity)

def choose(support,capacities,safe,*,cells=128,active_cap=3):
 x=np.asarray(support);n=len(capacities);caps=tuple(capacities);safe=tuple(safe)
 if x.shape!=(64,4) or x.dtype!=np.bool_ or not x.any() or type(cells) is not int or cells%4 or cells<4 or n not in (2,3,4) or n*cells<256 or len(safe)!=n or any(type(v) is not bool for v in safe) or any(type(k) is not int or not(0<=k<=16) for k in caps) or type(active_cap) is not int or not 1<=active_cap<=n:raise ValueError('bounded native geometry/control')
 slots=cells//4;active=tuple(map(int,np.flatnonzero(x.any(axis=1))));sizes=tuple(int(x[i].sum()) for i in active)
 choices=[tuple(z for z in range(n) if safe[z] and caps[z]>=max(3,m)) for m in sizes]
 if any(not v for v in choices) or sum(safe[z] and caps[z]>=3 for z in range(n))*slots<len(active):raise ValueError('no safe native capacity for factual support')
 states=math.prod(map(len,choices));best=None;best_a=None;best_d=None;optimal=states<=EXACT_ASSIGNMENT_CAP
 if optimal:
  for a in product(*choices):
   if any(a.count(z)>slots for z in range(n)):continue
   v=bound(a,sizes,caps,active_cap)
   if v is not None and (best is None or v[0]<best):best,best_a,best_d=v[0],a,v[1]
 else:
  # Bounded deterministic fallback, explicit non-optimal. Largest whole facet
  # first, choose least optimistic load with available slot.
  a=[-1]*len(active);occupied=[0]*n
  for i in sorted(range(len(active)),key=lambda i:(-sizes[i],active[i])):
   opts=[]
   for z in choices[i]:
    if occupied[z]>=slots:continue
    q=a.copy();q[i]=z;ids=[j for j,t in enumerate(q) if t>=0]
    v=bound([q[j] for j in ids],[sizes[j] for j in ids],caps,active_cap)
    if v is not None:opts.append((v[0],z))
   if not opts:raise ValueError('bounded geometry fallback refused')
   z=min(opts)[1];a[i]=z;occupied[z]+=1
  best_a=tuple(a);best,best_d=bound(best_a,sizes,caps,active_cap)
 if best is None:raise ValueError('no complete factual geometry assignment')
 owners=[-1]*64;occ=[0]*n
 for i,z in zip(active,best_a,strict=True):owners[i]=z;occ[z]+=1
 for i in range(64):
  if owners[i]>=0:continue
  options=[z for z in range(n) if occ[z]<slots]
  if not options:raise ValueError('no structural zero slot')
  z=min(options,key=lambda z:(occ[z],z));owners[i]=z;occ[z]+=1
 offsets=[-1]*64;used=[0]*n
 for i,z in enumerate(owners):offsets[i]=4*used[z];used[z]+=1
 assert all(0<=a<=cells-4 for a in offsets) and len(set(zip(owners,offsets)))==64
 data=dict(zones=n,cells=cells,capacities=caps,safe=safe,active_cap=active_cap,facet_zone=tuple(owners),facet_offset=tuple(offsets),support_sha=support_sha(x),demand=tuple(best_d),lower_ticks=best[0],total_events=best[1],optimal=optimal,search_states=states)
 return ZoneMap(**data,identity=digest(data))

def bind(q,memory,g):
 if type(q) is not QualifiedPacket or type(g) is not ZoneMap:raise ValueError('current qualified source and independent geometry required')
 p=q.validate(memory);h=p.h();expected=choose(h>0,g.capacities,g.safe,cells=g.cells,active_cap=g.active_cap)
 if g!=expected or g.identity!=digest(g.material()):raise ValueError('stale or forged current geometry')
 out=np.zeros((g.zones,g.cells),dtype=h.dtype)
 for i,(z,j) in enumerate(zip(g.facet_zone,g.facet_offset,strict=True)):out[z,j:j+4]=h[i]
 assert q.validate(memory).payload==p.payload
 return out

def inverse_numeric(q,memory,g,measured,observed,*,max_error=1e-4):
 """Only detached numeric check; a mask does NOT grant physical authority."""
 expected=bind(q,memory,g);p=q.validate(memory);v=np.asarray(measured);o=np.asarray(observed)
 if v.shape!=expected.shape or o.shape!=expected.shape or o.dtype!=np.bool_ or not np.isfinite(v).all() or not np.array_equal(o,expected>0) or np.any(v[o]<=0) or np.any(v[~o]!=0) or not 0<max_error<=1e-4:raise ValueError('incomplete or invalid measured support')
 h=np.zeros((64,4),dtype='<f8')
 for i,(z,j) in enumerate(zip(g.facet_zone,g.facet_offset,strict=True)):h[i]=v[z,j:j+4]
 err=float(np.max(abs(h-p.h())))
 if err>max_error:raise ValueError('factual numeric reconstruction refused')
 return dict(status='detached_numeric_only',physical_authority=False,source_pin=p.source_pin,h_sha=p.h_sha,g_sha=g.identity,observed=int(o.sum()),max_error=err,values=h)
