"""Experimental native tick-root per-candidate + whole-owner boundary guard.
Distinct from Y521 full-owner per-candidate preview. Root exactness cannot be
promoted to whole-owner exactness between group boundaries. No authority for
actual factual source; actual committed verifier remains separate.
"""
from dataclasses import dataclass,asdict,replace
from experiments.knowledge_core_unification.yellow.y521.authority import Scope,digest,pin,require,fraction

@dataclass(frozen=True)
class Group:
 scope:Scope;root_sha:str;native_snapshot_contract:str;no_external_callback:bool;quiescent_credit:bool
 def validate(self):
  self.scope.validate();require(pin(self.root_sha) and self.native_snapshot_contract=='integrated.native_tick_snapshot.v2' and self.no_external_callback is True and self.quiescent_credit is True,'explicit native root scope, no external callback or pending credit')
@dataclass(frozen=True)
class Candidate:
 group:Group;subset:tuple;action_sha:str;frame_sha:str;branch_sha:str;qualified:tuple;branch_mass:tuple;tonic_units:int;restored_root_sha:str;restored_rng:str;restored_clock:tuple;restored_full_sha:str|None;identity:str;status:str='dual_preview_only'
 def digest(self):return digest({k:v for k,v in asdict(self).items() if k!='identity'})
 def validate(self):
  g=self.group;g.validate();require(self.status=='dual_preview_only' and self.identity==self.digest(),'immutable dual-preview receipt')
  require(type(self.subset) is tuple and len(self.subset) in (1,2) and self.subset==tuple(sorted(set(self.subset))) and all(type(z) is int and z in (0,1) for z in self.subset),'current subset')
  require(len(self.qualified)==2 and all(type(v) is bool for v in self.qualified) and all(not self.qualified[z] for z in (0,1) if z not in self.subset),'qualified only planned zones')
  require(all(pin(x) for x in (self.action_sha,self.frame_sha,self.branch_sha)) and fraction(self.branch_mass)>0 and type(self.tonic_units) is int and self.tonic_units>=0,'exact speculative receipt and cost')
  require((self.restored_root_sha,self.restored_rng,self.restored_clock)==(g.root_sha,g.scope.rng_sha,g.scope.clock),'same current native roots/RNG/clock')
  if self.restored_full_sha is not None:require(self.restored_full_sha==g.scope.state_sha,'full owner control mismatch')

def candidate(**kw):
 c=Candidate(**kw,identity='');c=replace(c,identity=c.digest());c.validate();return c

def close(group,candidates,*,current_scope,current_root_sha,no_external_callback,quiescent_credit,branch_remaining,tonic_remaining):
 group.validate();require(current_scope==group.scope and current_root_sha==group.root_sha,'full owner + native root boundary exact before actual commitment')
 require(no_external_callback is True and quiescent_credit is True,'current native scope still safe')
 b=fraction(branch_remaining);require(b>=0 and type(tonic_remaining) is int and tonic_remaining>=0,'current actual budgets')
 ids=set();subsets=set();accepted=[];full=0
 for c in candidates:
  require(type(c) is Candidate,'distinct dual-preview type');c.validate()
  require(c.group==group and c.identity not in ids and c.subset not in subsets,'same current group, unique planned subset');ids.add(c.identity);subsets.add(c.subset)
  full+=int(c.restored_full_sha is not None)
  if all(c.qualified[z] for z in c.subset) and fraction(c.branch_mass)<=b and c.tonic_units<=tonic_remaining:accepted.append(c)
 selected=min(accepted,key=lambda c:(-len(c.subset),fraction(c.branch_mass),c.tonic_units,c.subset)) if accepted else None
 row=dict(status='proposed_only' if selected else 'wait',scope=asdict(group.scope),root_sha=group.root_sha,candidates=sorted(ids),full_per_candidate_count=full,root_per_candidate_count=len(candidates),intermediate_full_scope='verified' if full==len(candidates) else 'not_fully_observed',full_group_boundary=True,selected=selected.identity if selected else None,action_sha=selected.action_sha if selected else None,physical_authority=False)
 return selected,dict(row,sha=digest(row))
