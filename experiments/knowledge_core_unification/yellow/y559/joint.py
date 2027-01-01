"""Detached exact joint N-zone nonnegative dyadic tonic feasibility.
N=2..4 current observed comparator rows only. Fixed current root/action
scope, no missing-peer imputation, no native/physical authority.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256
from fractions import Fraction as F
from itertools import combinations
import json,math
import numpy as np
Q=256;BASE=1.5;MAX_CELL_EXTRA=1152;GUARD=2e-4;PAD=1e-10;CELLS=128

def require(c,m):
 if not c:raise ValueError(m)
def digest(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def pin(v):return type(v) is str and len(v)==64 and all(x in '0123456789abcdef' for x in v)
def pack(a):
 a=np.ascontiguousarray(a);b=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=b.hex(),sha=sha256(b).hexdigest())
def unpack(v):
 b=bytes.fromhex(v['data']);require(sha256(b).hexdigest()==v['sha'],'local raw payload SHA');a=np.frombuffer(b,dtype=v['dtype']).reshape(v['shape']);require(np.isfinite(a).all(),'finite local payload');return a
def f(x):return F(float(x))

@dataclass(frozen=True)
class Scope:
 owner_sha:str;root_sha:str;action_sha:str;tick:int;n_zones:int;kind:str='observed_current'
 def validate(self):
  require(all(pin(v) for v in (self.owner_sha,self.root_sha,self.action_sha)) and type(self.tick) is int and self.tick>=0 and type(self.n_zones) is int and 2<=self.n_zones<=4 and self.kind in ('observed_current','synthetic'),'same owner/current native root/action/tick scope')
 @property
 def identity(self):self.validate();return digest(asdict(self))

@dataclass(frozen=True)
class LocalLimits:
 min_spikes:int=1;max_spikes:int=3;cell_extra_units:int=MAX_CELL_EXTRA;call_extra_units:int=1536
 def validate(self):
  require(all(type(x) is int for x in (self.min_spikes,self.max_spikes,self.cell_extra_units,self.call_extra_units)) and 1<=self.min_spikes<=self.max_spikes<=8 and 0<=self.cell_extra_units<=MAX_CELL_EXTRA and 0<=self.call_extra_units,'nonnegative exact per-zone limits')

@dataclass(frozen=True)
class SharedLimits:
 per_tick_units:int=1536;cumulative_units:int=6144;spent_before_units:int=0;chemistry_mode:str='local'
 def validate(self):
  require(all(type(v) is int for v in (self.per_tick_units,self.cumulative_units,self.spent_before_units)) and 0<=self.per_tick_units<=self.cumulative_units and 0<=self.spent_before_units<=self.cumulative_units and self.chemistry_mode in ('local','all_zones'),'nonnegative exact shared tick/cumulative limits')
 @property
 def remaining(self):self.validate();return min(self.per_tick_units,self.cumulative_units-self.spent_before_units)

def check(gap,slope,eligible,stock):
 g=np.asarray(gap,dtype='f8');k=np.asarray(slope,dtype='f8');e=np.asarray(eligible);s=np.asarray(stock)
 require(g.shape==k.shape==e.shape==s.shape==(CELLS,) and e.dtype==s.dtype==np.bool_ and np.isfinite(g).all() and np.isfinite(k).all() and np.all(k[e]>0),'actual finite local comparator geometry')
 require(np.array_equal(s,e&(g>0)),'stock local comparator mismatch')
 return g,k,e,s

def chem_safe(chem,scope,z,mode):
 require(type(chem['tick']) is int and chem['tick']==scope.tick and type(chem['phase']) is str,'actual current chemistry clock/phase')
 a=np.asarray(chem['atp'],dtype='f8');d=np.asarray(chem['ado'],dtype='f8');g=float(chem['global_ado'])
 require(a.shape==d.shape==(scope.n_zones,) and np.isfinite(a).all() and np.isfinite(d).all() and math.isfinite(g) and np.all(a>=0) and np.all(d>=0) and g>=0,'finite actual N-zone chemistry')
 awake=chem['phase']=='awake' and g<=.75
 return bool(awake and ((np.min(a)>=.25 and np.max(d)<=.75) if mode=='all_zones' else (a[z]>=.25 and d[z]<=.75)))

def observation(scope,z,gap,slope,eligible,stock,chem,local_receipt_sha):
 scope.validate();require(type(z) is int and 0<=z<scope.n_zones and pin(local_receipt_sha),'actual current local receipt identity')
 g,k,e,s=check(gap,slope,eligible,stock);chem_safe(chem,scope,z,'local')
 data=dict(scope_sha=scope.identity,zone=z,local_receipt_sha=local_receipt_sha,chem=chem,gap=pack(g),slope=pack(k),eligible=pack(e),stock=pack(s))
 return dict(data,sha=digest(data))

def validate_observation(o,scope,z):
 require(o['sha']==digest({k:v for k,v in o.items() if k!='sha'}) and o['scope_sha']==scope.identity and o['zone']==z and pin(o['local_receipt_sha']),'stale/wrong owner/current action peer receipt')
 g,k,e,s=check(unpack(o['gap']),unpack(o['slope']),unpack(o['eligible']),unpack(o['stock']));chem_safe(o['chem'],scope,z,'local');return g,k,e,s

def _minimum(g,k,e,limits):
 # Guard pad and strict ON inequality remain exactly in Y501.
 guard=f(GUARD)+f(PAD);mandatory=[];costs={}
 for i0 in np.flatnonzero(e):
  i=int(i0);gap=f(g[i]);slope=f(k[i]);q=(guard-gap)*Q/slope
  steps=max(1,q.numerator//q.denominator+1)
  if gap>-guard:mandatory.append(i)
  if steps<=limits.cell_extra_units:costs[i]=steps
 if any(i not in costs for i in mandatory):return None,mandatory,costs,'mandatory_unreachable'
 if len(mandatory)>limits.max_spikes:return None,mandatory,costs,'too_many_near_threshold_cells'
 target=max(limits.min_spikes,len(mandatory));free=sorted((n,i) for i,n in costs.items() if i not in set(mandatory));need=target-len(mandatory)
 if len(free)<need:return None,mandatory,costs,'insufficient_reachable_eligible'
 chosen=sorted(mandatory+[i for _,i in free[:need]]);n=np.zeros(CELLS,dtype='i8')
 for i in chosen:n[i]=costs[i]
 if int(n.sum())>limits.call_extra_units:return None,mandatory,costs,'local_call_budget_refusal'
 return n,mandatory,costs,'minimum_exact'

def _represented(g,k,e,n):
 guard=f(GUARD)+f(PAD);tonic=(BASE+n.astype('f8')/Q).astype('f4');require(np.array_equal((tonic.astype('f8')-BASE)*Q,n) and np.all(n>=0) and np.all(n[~e]==0),'exact represented nonnegative eligible-only dyadic action')
 m=np.zeros(CELLS,dtype=bool);guarded=True
 for i in np.flatnonzero(e):
  i=int(i);v=f(g[i])+f(k[i])*F(int(n[i]),Q);m[i]=v>0
  if (m[i] and v<=guard) or (not m[i] and v>-guard):guarded=False
 return tonic,m,guarded

def local_assess(o,scope,z,limits,chemistry_mode):
 limits.validate();zero=np.zeros(CELLS,dtype='i8')
 if o is None:return dict(zone=z,observation_sha=None,status='unobserved',reason='missing_actual_current_comparator',ready=False,cost_units=None,steps=None,stock_count=None,physical_authority=False)
 g,k,e,s=validate_observation(o,scope,z);safe=chem_safe(o['chem'],scope,z,chemistry_mode);mandatory=[];costs={};n=zero;status='refused';why='chemical_refusal'
 if safe:
  if s.any():status='stock_existing';why='preserve_existing_stock_spikes'
  else:
   v,mandatory,costs,why=_minimum(g,k,e,limits)
   if v is not None:n=v;status='active_minimum'
 tonic,m,guarded=_represented(g,k,e,n)
 if status=='active_minimum':
  require(guarded and limits.min_spikes<=int(m.sum())<=limits.max_spikes and int(n.sum())<=limits.call_extra_units and np.max(n,initial=0)<=limits.cell_extra_units,'exact active local guard/target/cap')
 ready=status in ('stock_existing','active_minimum')
 return dict(zone=z,observation_sha=o['sha'],status=status,reason=why,ready=ready,chem_safe=safe,cost_units=int(n.sum()) if ready else None,stock_count=int(s.sum()),mandatory=mandatory,reachable_costs=[[i,v] for i,v in sorted(costs.items())],steps=pack(n),tonic=pack(tonic),predicted_mask=pack(m),guarded=guarded,physical_authority=False)

def allocate(scope,observations,requested,local_limits,shared):
 scope.validate();shared.validate();N=scope.n_zones
 require(type(requested) is tuple and tuple(sorted(set(requested)))==requested and all(type(z) is int and 0<=z<N for z in requested),'explicit sorted unique requested zone obligations')
 require(len(observations)==len(local_limits)==N,'explicit all-zone observation slots and limits')
 local=[local_assess(o,scope,z,l,shared.chemistry_mode) for z,(o,l) in enumerate(zip(observations,local_limits,strict=True))]
 budget=shared.remaining;subsets=[]
 for k in range(len(requested)+1):
  for ss in combinations(requested,k):
   blockers=[dict(zone=z,reason=local[z]['reason']) for z in ss if not local[z]['ready']]
   cost=None if blockers else sum(local[z]['cost_units'] for z in ss)
   status='local_unavailable' if blockers else 'joint_budget_refusal' if cost>budget else 'feasible'
   subsets.append(dict(subset=list(ss),cardinality=k,cost_units=cost,status=status,blockers=blockers))
 feasible=sorted((s for s in subsets if s['status']=='feasible'),key=lambda s:(-s['cardinality'],s['cost_units'],s['subset']))
 best=feasible[0];frontier=[]
 for k in range(len(requested)+1):
  a=[s for s in feasible if s['cardinality']==k]
  if a:
   c=a[0]['cost_units'];frontier.append(dict(cardinality=k,min_units=c,equal_cost_subsets=[s['subset'] for s in a if s['cost_units']==c]))
 status='no_obligations' if not requested else 'full_local_conditional' if best['cardinality']==len(requested) else 'partial_local_conditional' if best['cardinality'] else 'refused_local'
 data=dict(scope=asdict(scope),requested=list(requested),local_limits=[asdict(v) for v in local_limits],shared=asdict(shared),remaining_units=budget,local=local,subsets=subsets,cardinality_frontier=frontier,selected=best['subset'],selected_units=best['cost_units'],unmet=[z for z in requested if z not in best['subset']],spent_after_if_committed=shared.spent_before_units+best['cost_units'],status=status,physical_authority=False,scope_limit='detached fixed actual comparator conditional allocation only; no simultaneous native dynamic/mesh evidence')
 return dict(data,sha=digest(data))

def verify(receipt,scope,observations,requested,local_limits,shared):
 require(receipt['sha']==digest({k:v for k,v in receipt.items() if k!='sha'}) and digest(allocate(scope,observations,requested,local_limits,shared))==digest(receipt),'deterministic joint exact allocation replay');return True

def greedy(receipt,order):
 """Detached resource-order control only; never native action."""
 require(sorted(order)==receipt['requested'],'explicit permutation of obligations')
 rest=receipt['remaining_units'];selected=[]
 for z in order:
  r=receipt['local'][z]
  if r['ready'] and r['cost_units']<=rest:rest-=r['cost_units'];selected.append(z)
 return dict(subset=sorted(selected),units=receipt['remaining_units']-rest)
