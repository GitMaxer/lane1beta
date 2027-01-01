"""Directed native inter_column_32x32 previous-tick feedback candidate g.
Separate from Mesh sparse edges; signed connector values never converted to
positive weights. Positive Q16 shares are independent multipliers only.
"""
from dataclasses import dataclass,asdict
from itertools import combinations
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y567.edge_g import require,pin,digest,fingerprint,h_fingerprint,normalized,_float,Q

@dataclass(frozen=True)
class Connector:
 source:int;target:int;n_pre:int;n_post:int;block_size:int;index_sha:str;weight_sha:str;tile_cost:int;nonzero:bool
 @property
 def identity(self):return (self.source,self.target)
@dataclass(frozen=True)
class FeedbackGraph:
 owner_pin:str;generation:int;zones:int;population:int;edges:tuple;ignored_keys:tuple;identity:str
 def material(self):return {k:v for k,v in asdict(self).items() if k!='identity'}
 def validate(self):
  require(pin(self.owner_pin) and type(self.generation) is int and self.generation>=0 and 2<=self.zones<=8 and 32<=self.population<=4096 and self.population%32==0 and self.identity==digest(self.material()),'actual native connector graph pin')
  ids=[]
  for e in self.edges:
   require(type(e) is Connector and type(e.source) is int and type(e.target) is int and 0<=e.source<self.zones and 0<=e.target<self.zones and e.source!=e.target and e.source in ((e.target-1)%self.zones,(e.target-2)%self.zones) and e.n_pre==e.n_post==self.population and e.block_size==32 and pin(e.index_sha) and pin(e.weight_sha) and type(e.tile_cost) is int and e.tile_cost>0 and type(e.nonzero) is bool,'native read-compatible configured connector')
   ids.append(e.identity)
  require(ids==sorted(set(ids)) and tuple(sorted(set(self.ignored_keys)))==self.ignored_keys and not set(ids)&set(self.ignored_keys),'unique actual connector keys')
  return True

def capture_feedback(cortex,owner,generation):
 """Read actual configured connector objects and signed weight pins only.
 Native forward reads only actual keys matching predecessor offsets."""
 n=cortex.n_columns;p=cortex.neurons_per_column;require(type(n) is int and type(p) is int and pin(owner),'actual native cortex owner')
 edges=[];ignored=[]
 for key,c in sorted(cortex.inter_column_32x32.items()):
  require(type(key) is tuple and len(key)==2 and all(type(v) is int and 0<=v<n for v in key),'native directed connector key')
  src,dst=key
  if src==dst or src not in ((dst-1)%n,(dst-2)%n):ignored.append(key);continue
  idx=c.col_indices.detach().cpu().contiguous().numpy();w=c.block_weights.detach().cpu().contiguous().numpy()
  require(c.n_pre==c.n_post==p and c.block_size==32 and c.n_blocks_pre==c.n_blocks_post==p//32 and idx.dtype==np.int64 and idx.shape==(c.n_blocks_post,c.active_blocks_per_row) and np.all((idx>=0)&(idx<c.n_blocks_pre)) and w.dtype==np.float32 and w.shape==idx.shape+(32,32) and np.isfinite(w).all(),'actual signed 32x32 connector layout')
  # Explicit tile-operation proxy, not joules or measured GPU wall time.
  density=c.active_blocks_per_row/float(c.n_blocks_pre);tiles=c.n_blocks_post*(c.n_blocks_pre if density>c.crossover_density else c.active_blocks_per_row)
  edges.append(Connector(src,dst,p,p,32,fingerprint(idx),fingerprint(w),int(tiles),bool(np.any(w!=0))))
 data=dict(owner_pin=owner,generation=generation,zones=n,population=p,edges=tuple(edges),ignored_keys=tuple(ignored))
 g=FeedbackGraph(**data,identity=digest(dict(data,edges=[asdict(e) for e in edges])));g.validate();return g
def verify_current(graph,cortex):
 graph.validate();require(graph==capture_feedback(cortex,graph.owner_pin,graph.generation),'stale actual configured connector/index/signed-weight pin');return True

@dataclass(frozen=True)
class FeedbackScope:
 owner_pin:str;generation:int;graph_sha:str;root_sha:str;tick:int
 source_pin:str;h_sha:str;geometry_sha:str;context:str
 def validate(self,g,h):
  g.validate();require(self.owner_pin==g.owner_pin and self.generation==g.generation and self.graph_sha==g.identity and type(self.tick) is int and self.tick>=1 and type(self.context) is str and 0<len(self.context)<=128 and all(pin(v) for v in (self.root_sha,self.source_pin,self.h_sha,self.geometry_sha)) and self.h_sha==h_fingerprint(h),'same current owner/root/graph/source/geometry h')
 @property
 def identity(self):return digest(asdict(self))

def observe_pre(scope,graph,h,previous_events,last_active,active_targets,chemistry,route_pin):
 """Actual previous source events and observed target top-k from same
 current root. Caller captures native _previous_tick_col_spikes, not
 approximates from another trace. No current connector output input."""
 scope.validate(graph,h);n=graph.zones;p=graph.population
 require(len(previous_events)==len(last_active)==n and all(type(v) is int and v<scope.tick for v in last_active) and pin(route_pin),'actual prior event/last-active and observed native target route pin')
 require(tuple(dict.fromkeys(active_targets))==active_targets and active_targets and all(type(z) is int and 0<=z<n for z in active_targets),'actual current native active target ordering')
 rows=[];nonzero=[]
 for z,v in enumerate(previous_events):
  a=np.asarray(v);require(a.shape==(1,p) and a.dtype==np.float32 and np.isfinite(a).all() and np.all((a==0)|(a==1)),'actual native binary prior source event')
  nz=bool(np.any(a));require(last_active[z]==scope.tick-1 or not nz,'stale previous event must be exact zero')
  rows.append(fingerprint(a));nonzero.append(nz)
 require(type(chemistry['tick']) is int and chemistry['tick']==scope.tick-1,'current before-tick actual chemistry clock')
 atp=np.asarray(chemistry['atp'],dtype='f8');ado=np.asarray(chemistry['ado'],dtype='f8');ga=float(chemistry['global_ado']);require(atp.shape==ado.shape==(n,) and np.isfinite(atp).all() and np.isfinite(ado).all() and math.isfinite(ga) and np.all(atp>=0) and np.all(ado>=0) and ga>=0,'actual local chemistry')
 safe=tuple(bool(chemistry['phase']=='awake' and a>=.25 and b<=.75 and ga<=.75) for a,b in zip(atp,ado))
 data=dict(scope_sha=scope.identity,previous_event_sha=rows,last_active=list(last_active),nonzero=nonzero,active_targets=list(active_targets),route_pin=route_pin,chemistry=chemistry,safe=list(safe),physical_authority=False)
 return dict(data,sha=digest(data))

@dataclass(frozen=True)
class FeedbackScore:
 edge:tuple;observation_sha:str;utility:int;logit:float;evidence_sha:str
 def validate(self,obs):
  require(self.observation_sha==obs['sha'] and type(self.utility) is int and -1_000_000<=self.utility<=1_000_000 and pin(self.evidence_sha),'bounded current pre-only candidate utility evidence');_float(self.logit,-32,32)
@dataclass(frozen=True)
class FeedbackBudget:
 zone_cost:tuple;budget:int;active_cap:int
 def validate(self,graph):
  require(len(self.zone_cost)==graph.zones and all(type(v) is int and 1<=v<=1_000_000 for v in self.zone_cost) and type(self.budget) is int and self.budget>=0 and type(self.active_cap) is int and 1<=self.active_cap<=graph.zones,'explicit candidate tile/zone compute cost')

def select_feedback(h,graph,scope,obs,scores,required_targets,budget,*,temperature=1.,temperature_pin=None):
 scope.validate(graph,h);budget.validate(graph);require(obs['sha']==digest({k:v for k,v in obs.items() if k!='sha'}) and obs['scope_sha']==scope.identity and obs['physical_authority'] is False,'current actual pre observation pin')
 require(tuple(sorted(set(required_targets)))==required_targets and all(type(z) is int and 0<=z<graph.zones for z in required_targets),'explicit required target zone coverage')
 require(len(obs['previous_event_sha'])==len(obs['nonzero'])==len(obs['safe'])==graph.zones and all(pin(v) for v in obs['previous_event_sha']) and all(type(x) is bool for x in obs['nonzero']+obs['safe']) and len(obs['active_targets'])<=budget.active_cap,'actual observed native target cap')
 require(temperature_pin is None or pin(temperature_pin),'fixed or explicitly pinned temperature');t=_float(temperature,.25,8.)
 lookup={e.identity:e for e in graph.edges};scores0={};valid=[]
 for s in scores:
  require(type(s) is FeedbackScore and s.edge in lookup and s.edge not in scores0,'explicit actual configured feedback edge score');s.validate(obs);scores0[s.edge]=s;e=lookup[s.edge]
  # Source can be currently dormant, but actual t−1 event must exist.
  # Conservative independent g chemistry requires both endpoints safe.
  if e.nonzero and obs['nonzero'][e.source] and obs['safe'][e.source] and obs['safe'][e.target] and e.target in obs['active_targets']:valid.append(e)
 valid.sort(key=lambda e:e.identity);required=set(required_targets);best=None;front={};alts=[];count=0
 require(len(valid)<=16,'bounded native configured predecessor edges')
 for k in range(len(valid)+1):
  for ids in combinations(valid,k):
   targets=tuple(sorted({e.target for e in ids}));cost=sum(e.tile_cost for e in ids)+sum(budget.zone_cost[z] for z in targets)
   if len(targets)>budget.active_cap or cost>budget.budget:continue
   count+=1;edges=tuple(e.identity for e in ids);coverage=tuple(sorted(required&set(targets)));utility=sum(scores0[e].utility for e in edges);key=(-len(coverage),-utility,cost,edges);row=dict(edges=edges,targets=targets,coverage=coverage,cost=cost,utility=utility)
   if best is None or key<best[0]:best=(key,row)
   if len(coverage) not in front or key<front[len(coverage)][0]:front[len(coverage)]=(key,row)
   alts.append((key,row));alts.sort(key=lambda r:r[0]);alts=alts[:4]
 require(best is not None,'empty feedback shortlist feasible');r=best[1];covered=set(r['coverage']);groups=[]
 for z in r['targets']:
  edges=tuple(e for e in r['edges'] if e[1]==z);weights=normalized([scores0[e].logit for e in edges],t,edges)
  groups.append(dict(target=z,edges=edges,units=weights,total_units=Q))
 status='configured_feedback_candidate_only' if covered==required and r['edges'] else 'refused_required_target_coverage' if covered!=required else 'no_feedback_edge_selected'
 out=dict(scope=asdict(scope),observation_sha=obs['sha'],graph_sha=graph.identity,required_targets=required_targets,selected=r['edges'],targets=r['targets'],covered=r['coverage'],unmet=tuple(sorted(required-covered)),cost=r['cost'],utility=r['utility'],budget=asdict(budget),shares=groups,status=status,temperature=t,temperature_pin=temperature_pin,temperature_status='externally_pinned_candidate_temperature' if temperature_pin else 'fixed_uncalibrated',available_count=len(valid),scored_count=len(scores),feasible_count=count,alternatives=[v for _,v in alts],coverage_frontier=[front[k][1] for k in sorted(front)],physical_authority=False,scope_limit='candidate positive relative incoming connector multipliers only; observed native signed output not equal causal effect')
 require(h_fingerprint(h)==scope.h_sha,'h bitwise unchanged')
 return dict(out,sha=digest(out))
def verify_feedback(plan,h,graph,scope,obs,scores,targets,budget,*,temperature=1.,temperature_pin=None):
 require(plan['sha']==digest({k:v for k,v in plan.items() if k!='sha'}) and digest(plan)==digest(select_feedback(h,graph,scope,obs,scores,targets,budget,temperature=temperature,temperature_pin=temperature_pin)),'deterministic candidate feedback replay');return True

def get_feedback_shares(plan,graph):
 graph.validate();require(plan['sha']==digest({k:v for k,v in plan.items() if k!='sha'}) and plan['graph_sha']==graph.identity and plan['status']=='configured_feedback_candidate_only' and plan['physical_authority'] is False,'configured candidate feedback, no execution authority')
 lookup={e.identity for e in graph.edges};out={}
 for row in plan['shares']:
  require(row['total_units']==Q and len(row['units'])==len(row['edges']) and sum(row['units'])==Q,'exact incoming target share total')
  for eid,u in zip(row['edges'],row['units']):
   eid=tuple(eid);require(eid in lookup and eid not in out and eid[1]==row['target'] and type(u) is int and u>0,'positive actual connector candidate multiplier')
   out[eid]=u
 require(set(out)=={tuple(e) for e in plan['selected']},'candidate selected feedback share support')
 return dict(units=out,quantum=Q,physical_authority=False)
