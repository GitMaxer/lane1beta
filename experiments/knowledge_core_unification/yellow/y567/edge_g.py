"""Directed native Mesh edge g candidate contract, no physical authority.
Actual sparse positive architecture slots; no invented zone-to-zone links.
Independent resonance shares are NOT native learned weights or factual h.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256
from fractions import Fraction as F
from itertools import combinations
import json,math
import numpy as np
Q=65536;MAX_CANDIDATES=18
def require(c,m):
 if not c:raise ValueError(m)
def pin(s):return type(s) is str and len(s)==64 and all(x in '0123456789abcdef' for x in s)
def digest(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def fingerprint(a):
 x=np.asarray(a);require(x.dtype.kind in 'biuf' and np.isfinite(x).all(),'finite actual native array');return sha256(repr((x.dtype.str,x.shape)).encode()+x.tobytes(order='C')).hexdigest()
def h_fingerprint(h):
 a=np.asarray(h);require(a.dtype in (np.float32,np.float64) and a.size in (64,256,512) and a.ndim in (1,2) and np.isfinite(a).all(),'immutable factual h typed coordinates');return fingerprint(a)
def _float(x,lo,hi):require(type(x) in (float,int) and math.isfinite(x) and lo<=x<=hi,'bounded finite score');return float(x)
@dataclass(frozen=True)
class Edge:
 kind:str;zone:int;source:int;slot:int;target:int;cost:int
 @property
 def identity(self):return (self.kind,self.zone,self.source,self.slot,self.target)
 @property
 def sender(self):return (self.kind,self.zone,self.source)
@dataclass(frozen=True)
class Architecture:
 owner_pin:str;generation:int;zones:int;population:int;fanout:int
 map_sha:str;weight_sha:str;edges:tuple;identity:str
 def material(self):return {k:v for k,v in asdict(self).items() if k!='identity'}
 def validate(self):
  require(pin(self.owner_pin) and type(self.generation) is int and self.generation>=0 and 2<=self.zones<=8 and 1<=self.population<=4096 and 1<=self.fanout<=16 and pin(self.map_sha) and pin(self.weight_sha) and self.identity==digest(self.material()),'current actual architecture pin')
  ids=[];slots=[]
  for e in self.edges:
   require(type(e) is Edge and e.kind in ('zonal','recurrent') and type(e.zone) is int and ((e.kind=='zonal' and 0<=e.zone<self.zones) or (e.kind=='recurrent' and e.zone==-1)) and all(type(v) is int for v in (e.source,e.slot,e.target,e.cost)) and 0<=e.source<self.population and 0<=e.target<self.population and 0<=e.slot<self.fanout and 1<=e.cost<=1_000_000,'allowed physical directed edge slot')
   ids.append(e.identity);slots.append((e.kind,e.zone,e.source,e.slot))
  require(ids==sorted(set(ids)) and len(slots)==len(set(slots)),'exact unique native edge slots, duplicate destinations allowed by slot')
  return True
def architecture(owner,generation,zone_targets,zone_positive,recurrent_targets,recurrent_positive,weight_sha,*,zonal_cost=1,recurrent_cost=1):
 a=np.asarray(zone_targets);b=np.asarray(recurrent_targets);pa=np.asarray(zone_positive);pb=np.asarray(recurrent_positive)
 require(a.ndim==3 and a.dtype==b.dtype==np.int64 and pa.dtype==pb.dtype==np.bool_ and pa.shape==a.shape and pb.shape==b.shape and b.shape==a.shape[1:],'actual native target index/positive mask geometry')
 z,p,k=a.shape;require(2<=z<=8 and 1<=p<=4096 and 1<=k<=min(16,p) and np.all((a>=0)&(a<p)) and np.all((b>=0)&(b<p)) and pin(weight_sha) and pin(owner),'actual positive native slot map')
 require(type(zonal_cost) is int and type(recurrent_cost) is int and 1<=zonal_cost<=1_000_000 and 1<=recurrent_cost<=1_000_000,'explicit integer edge compute cost')
 edges=[Edge('zonal',int(i),int(j),int(k0),int(a[i,j,k0]),zonal_cost) for i,j,k0 in np.argwhere(pa)]
 edges.extend(Edge('recurrent',-1,int(j),int(k0),int(b[j,k0]),recurrent_cost) for j,k0 in np.argwhere(pb))
 edges=tuple(sorted(edges,key=lambda e:e.identity));m=dict(owner_pin=owner,generation=generation,zones=z,population=p,fanout=k,map_sha=digest([fingerprint(a),fingerprint(pa),fingerprint(b),fingerprint(pb)]),weight_sha=weight_sha,edges=edges)
 x=Architecture(**m,identity=digest(dict(m,edges=[asdict(e) for e in edges])));x.validate();return x
def capture_architecture(mesh,owner,generation,*,zonal_cost=1,recurrent_cost=1):
 """Read-only actual native object, return addresses+positive masks/weight
 pin only; no raw weights in architecture receipt. Caller pins live owner."""
 import torch
 a=mesh.zone_targets.detach().cpu().contiguous().numpy();b=mesh.recurrent_targets.detach().cpu().contiguous().numpy();w=mesh.zone_connection_weights.detach().cpu().contiguous().numpy();v=mesh.recurrent_connection_weights.detach().cpu().contiguous().numpy()
 require(w.dtype==v.dtype==np.float32 and w.shape==a.shape and v.shape==b.shape and np.isfinite(w).all() and np.isfinite(v).all() and np.all(w>=0) and np.all(v>=0),'actual finite nonnegative native edge weights')
 require(a.shape==(mesh.n_zones,mesh.n_population,mesh.connections_per_source),'actual owner geometry')
 return architecture(owner,generation,a,w>0,b,v>0,digest([fingerprint(w),fingerprint(v)]),zonal_cost=zonal_cost,recurrent_cost=recurrent_cost)
def verify_architecture_current(graph,mesh,owner,generation):
 graph.validate();zc={e.cost for e in graph.edges if e.kind=='zonal'};rc={e.cost for e in graph.edges if e.kind=='recurrent'}
 # Costs homogeneous by kind in this reference; empty lane default1.
 require(len(zc)<=1 and len(rc)<=1,'explicit architecture cost policy')
 require(graph==capture_architecture(mesh,owner,generation,zonal_cost=next(iter(zc),1),recurrent_cost=next(iter(rc),1)),'stale actual owner native topology or learned weight pin');return True

@dataclass(frozen=True)
class Scope:
 owner_pin:str;generation:int;graph_sha:str;root_sha:str;tick:int
 source_pin:str;h_sha:str;geometry_sha:str;context:str
 def validate(self,graph,h):
  graph.validate();require(self.owner_pin==graph.owner_pin and self.generation==graph.generation and self.graph_sha==graph.identity and all(pin(v) for v in (self.root_sha,self.source_pin,self.h_sha,self.geometry_sha)) and type(self.tick) is int and self.tick>=1 and type(self.context) is str and 0<len(self.context)<=128 and self.h_sha==h_fingerprint(h),'same current owner/topology/source/geometry/context and immutable h')
 @property
 def identity(self):return digest(asdict(self))

@dataclass(frozen=True)
class Score:
 edge:tuple;scope_sha:str;utility:int;logit:float;observed_tick:int;evidence_sha:str
 kind:str='architecture_pre_prior' # not an observed edge
 def validate(self,scope,edge):
  require(self.edge==edge.identity and self.scope_sha==scope.identity and type(self.utility) is int and -1_000_000<=self.utility<=1_000_000 and pin(self.evidence_sha) and type(self.observed_tick) is int and 0<=self.observed_tick<scope.tick and self.kind=='architecture_pre_prior','current source-free candidate prior, never current/future edge observation')
  _float(self.logit,-32,32)
@dataclass(frozen=True)
class Costs:
 zone:tuple;budget:int;active_cap:int
 def validate(self,graph):
  require(len(self.zone)==graph.zones and all(type(v) is int and 1<=v<=1_000_000 for v in self.zone) and type(self.budget) is int and self.budget>=0 and type(self.active_cap) is int and 1<=self.active_cap<=graph.zones,'explicit candidate compute cost budget; not energy')

def normalized(logits,temperature,identities,units=Q):
 """Positive exact integer shares per sender. Stable softmax approximate
 candidate utility, then exact largest-remainder on binary-float masses.
 Not a native learned weight vector or physical dose."""
 require(type(units) is int and len(logits)==len(identities)>0 and units>=len(logits) and len(set(identities))==len(identities),'positive unit share support')
 t=_float(temperature,.25,8.);l=[_float(v,-32,32)/t for v in logits];m=max(l);w=[F(math.exp(x-m)) for x in l];den=sum(w);require(den>0 and all(x>0 for x in w),'strict positive candidate mass')
 k=len(w);raw=[F(units-k)*x/den for x in w];base=[1+r.numerator//r.denominator for r in raw];remain=units-sum(base)
 order=sorted(range(k),key=lambda j:(-(raw[j]-(base[j]-1)),identities[j]))
 require(0<=remain<k,'exact largest remainder');out=base[:]
 for i in order[:remain]:out[i]+=1
 require(sum(out)==units and min(out)>=1,'exact positive normalized dyadic shares')
 return tuple(out)

def select(h,graph,scope,scores,allowed_zones,required_senders,costs,*,temperature=1.,temperature_pin=None):
 """Exact bounded shortlist only, not global topology enumeration.
 Coverage-first; utility integer; minimum cost, deterministic identity tie.
 Explicit missing candidate evidence refuses required sender; no direct
 zone-to-zone inference. Every selected zonal edge induces its source zone.
 """
 scope.validate(graph,h);costs.validate(graph);require(len(allowed_zones)==graph.zones and all(type(x) is bool for x in allowed_zones),'actual current safe/topology allowed zone mask')
 require(tuple(sorted(set(required_senders)))==required_senders and all(type(s) is tuple and len(s)==3 for s in required_senders),'canonical required sender groups')
 require(temperature_pin is None or pin(temperature_pin),'temperature calibration pin or explicit fixed T')
 t=_float(temperature,.25,8.);lookup={e.identity:e for e in graph.edges};senders={e.sender for e in graph.edges}
 require(all(s in senders for s in required_senders),'required sender must be actual positive architecture')
 # Oversized shortlist explicitly refuses, no hidden truncation or invented scores.
 if len(scores)>MAX_CANDIDATES:
  return dict(status='bounded_shortlist_refusal',physical_authority=False,scope_sha=scope.identity,h_sha=scope.h_sha,selected=[],reason='explicit candidate set too large')
 ids=[];active=[]
 for s in scores:
  require(type(s) is Score and s.edge in lookup,'score addresses actual native positive edge slot')
  e=lookup[s.edge];s.validate(scope,e);ids.append(s.edge)
  if e.kind=='recurrent' or allowed_zones[e.zone]:active.append((e,s))
 require(len(set(ids))==len(ids),'unique candidate edge score')
 active.sort(key=lambda t:t[0].identity);required=set(required_senders);best=None;choices=[];feasible_count=0;front={}
 # Enumerate at most2^18 explicit scored edges, all graph weights unchanged.
 for k in range(len(active)+1):
  for ids0 in combinations(range(len(active)),k):
   edges=tuple(active[j][0] for j in ids0);zones=tuple(sorted({e.zone for e in edges if e.kind=='zonal'}))
   if len(zones)>costs.active_cap:continue
   cost=sum(costs.zone[z] for z in zones)+sum(e.cost for e in edges)
   if cost>costs.budget:continue
   feasible_count+=1;coverage=tuple(sorted(required&{e.sender for e in edges}));utility=sum(active[j][1].utility for j in ids0);eids=tuple(e.identity for e in edges);key=(-len(coverage),-utility,cost,eids)
   row=dict(edges=eids,zones=zones,coverage=coverage,cost=cost,utility=utility)
   if len(coverage) not in front or key<front[len(coverage)][0]:front[len(coverage)]=(key,row)
   if best is None or key<best[0]:best=(key,row)
   # Keep top 4 deterministic exact alternatives, not all large subsets.
   choices.append((key,row));choices.sort(key=lambda v:v[0]);choices=choices[:4]
 require(best is not None,'empty candidate must be feasible');row=best[1];covered=set(row['coverage']);full=covered==required
 scoremap={e.identity:s for e,s in active};groups={}
 for k in row['edges']:groups.setdefault(lookup[k].sender,[]).append(k)
 shares=[]
 for sender,edges in sorted(groups.items()):
  w=normalized([scoremap[e].logit for e in edges],t,edges)
  shares.append(dict(sender=sender,edges=edges,units=w,total_units=Q))
 # If full is false, this remains a diagnostic candidate (no executable g).
 status='configured_candidate_only' if full and row['edges'] else 'refused_required_coverage' if not full else 'no_edge_selected'
 out=dict(scope=asdict(scope),graph_sha=graph.identity,required_senders=required_senders,allowed_zones=tuple(allowed_zones),candidate_count=len(scores),eligible_count=len(active),temperature=t,temperature_pin=temperature_pin,temperature_status='externally_pinned_candidate_temperature' if temperature_pin else 'fixed_uncalibrated',costs=asdict(costs),selected=row['edges'],zones=row['zones'],covered=row['coverage'],unmet=tuple(sorted(required-covered)),cost=row['cost'],utility=row['utility'],shares=shares,status=status,physical_authority=False,alternatives=[v for _,v in choices],coverage_frontier=[front[k][1] for k in sorted(front)],feasible_count=feasible_count,scope_limit='candidate g only; exact explicit shortlist, no native current event or causal authority')
 require(h_fingerprint(h)==scope.h_sha,'h bitwise unchanged')
 return dict(out,sha=digest(out))
def verify(plan,h,graph,scope,scores,allowed_zones,required_senders,costs,*,temperature=1.,temperature_pin=None):
 require(plan.get('sha')==digest({k:v for k,v in plan.items() if k!='sha'}) and digest(plan)==digest(select(h,graph,scope,scores,allowed_zones,required_senders,costs,temperature=temperature,temperature_pin=temperature_pin)),'deterministic current candidate g replay');return True

def ephemeral_shares(plan,graph):
 """Candidate array, separate from native weights, no activation or write.
 Per sender exact integer Q shares. Only configured full shortlist accepted."""
 graph.validate();require(plan['sha']==digest({k:v for k,v in plan.items() if k!='sha'}) and plan['graph_sha']==graph.identity and plan['status']=='configured_candidate_only' and plan['physical_authority'] is False,'configured candidate graph pin only')
 lookup={e.identity:e for e in graph.edges};z=np.zeros((graph.zones,graph.population,graph.fanout),dtype='i8');r=np.zeros((graph.population,graph.fanout),dtype='i8');seen=set()
 for row in plan['shares']:
  ids=tuple(tuple(v) for v in row['edges']);u=row['units'];require(row['total_units']==Q and len(ids)==len(u)>0 and sum(u)==Q and all(type(x) is int and x>0 for x in u),'exact candidate shares')
  for eid,v in zip(ids,u):
   require(eid in lookup and eid not in seen and lookup[eid].sender==tuple(row['sender']),'actual permitted edge/positive sender scope');seen.add(eid);e=lookup[eid]
   if e.kind=='zonal':z[e.zone,e.source,e.slot]=v
   else:r[e.source,e.slot]=v
 require(seen=={tuple(x) for x in plan['selected']},'selected edge shares exact')
 return dict(zone_units=z,recurrent_units=r,quantum=Q,physical_authority=False)
