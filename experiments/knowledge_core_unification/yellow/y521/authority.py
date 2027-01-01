"""Detached preview selection authority. Speculative receipts authorize only
the proposed action; cannot be cast to actual native factual observation.
A caller must separately verify real committed branch/event/field receipts.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256
from fractions import Fraction as F
import json

def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def pin(s):return isinstance(s,str) and len(s)==64 and all(v in '0123456789abcdef' for v in s)
def require(c,why):
 if not c:raise ValueError(why)
def fraction(x):
 require(isinstance(x,(list,tuple)) and len(x)==2 and all(type(v) is int for v in x) and x[1]>0,'exact rational');return F(*x)

@dataclass(frozen=True)
class Scope:
 owner_pin:str;source_pin:str;field_sha:str;generation:str;state_sha:str;rng_sha:str;clock:tuple;route_sha:str
 def validate(self):
  require(all(pin(x) for x in (self.owner_pin,self.source_pin,self.field_sha,self.state_sha,self.rng_sha,self.route_sha)) and isinstance(self.generation,str) and bool(self.generation),'exact current owner/source/geometry')
  require(type(self.clock) is tuple and len(self.clock)==2 and all(type(v) is int and v>=0 for v in self.clock) and self.clock[0]==self.clock[1],'exact current clocks')

@dataclass(frozen=True)
class Preview:
 scope:Scope;subset:tuple;action_sha:str;preview_frame_sha:str;preview_branch_sha:str;qualified:tuple;branch_mass:tuple;tonic_units:int;restored_state_sha:str;restored_rng_sha:str;restored_clock:tuple;identity:str;status:str='preview_only'
 def digest(self):return digest({k:v for k,v in asdict(self).items() if k!='identity'})
 def validate(self):
  self.scope.validate();require(self.status=='preview_only' and self.identity==self.digest(),'immutable preview-only receipt')
  require(type(self.subset) is tuple and len(self.subset) in (1,2) and self.subset==tuple(sorted(set(self.subset))) and all(type(x) is int and x in (0,1) for x in self.subset),'fixed current nonempty candidate subset')
  require(len(self.qualified)==2 and all(type(x) is bool for x in self.qualified) and all(not self.qualified[z] for z in range(2) if z not in self.subset),'qualified only planned current zones')
  require(all(pin(x) for x in (self.action_sha,self.preview_frame_sha,self.preview_branch_sha)) and fraction(self.branch_mass)>0 and type(self.tonic_units) is int and self.tonic_units>=0,'speculative action/physical receipt and exact cost')
  require((self.restored_state_sha,self.restored_rng_sha,self.restored_clock)==(self.scope.state_sha,self.scope.rng_sha,self.scope.clock),'verified rollback before commitment')

def make_preview(scope,subset,action_sha,preview_frame_sha,preview_branch_sha,qualified,branch_mass,tonic_units,restored_state_sha,restored_rng_sha,restored_clock):
 from dataclasses import replace
 p=Preview(scope,subset,action_sha,preview_frame_sha,preview_branch_sha,qualified,branch_mass,tonic_units,restored_state_sha,restored_rng_sha,restored_clock,'');p=replace(p,identity=p.digest());p.validate();return p

def select(scope,candidates,*,branch_remaining,tonic_remaining):
 scope.validate();budget=fraction(branch_remaining);require(budget>=0 and type(tonic_remaining) is int and tonic_remaining>=0,'current actual remaining budget')
 ids=set();subsets=set();accepted=[]
 for p in candidates:
  require(type(p) is Preview,'preview-only receipt');p.validate();require(p.scope==scope and p.identity not in ids and p.subset not in subsets,'same current scope unique subset');ids.add(p.identity);subsets.add(p.subset)
  if all(p.qualified[z] for z in p.subset) and fraction(p.branch_mass)<=budget and p.tonic_units<=tonic_remaining:accepted.append(p)
 selected=min(accepted,key=lambda p:(-len(p.subset),fraction(p.branch_mass),p.tonic_units,p.subset,p.identity)) if accepted else None
 data=dict(scope=asdict(scope),candidates=sorted(ids),selected=selected.identity if selected else None,action_sha=selected.action_sha if selected else None,status='proposed_only' if selected else 'wait',remaining=branch_remaining,tonic_remaining=tonic_remaining)
 return selected,dict(data,sha=digest(data))

def check_current(scope,selected,selection,*,current_scope):
 require(current_scope==scope,'stale owner/source/generation/geometry/state/RNG/clock')
 require(selection['sha']==digest({k:v for k,v in selection.items() if k!='sha'}) and digest(selection['scope'])==digest(asdict(scope)),'current selection receipt')
 if selected is None:require(selection['status']=='wait' and selection['selected'] is None and selection['action_sha'] is None,'no selected action')
 else:
  selected.validate();require(selected.scope==scope and selection['status']=='proposed_only' and selection['selected']==selected.identity and selection['action_sha']==selected.action_sha and selected.identity in selection['candidates'] and fraction(selected.branch_mass)<=fraction(selection['remaining']) and selected.tonic_units<=selection['tonic_remaining'],'selected action current and budget')
 return True

def compare_committed(scope,selected,selection,actual):
 """Report parity only. Actual type must independently be verified by
 native physical transport verifier; no qualification is returned here."""
 check_current(scope,selected,selection,current_scope=scope)
 require(selected is not None and digest(actual['scope'])==digest(asdict(scope)) and actual['action_sha']==selected.action_sha,'same current committed action')
 require(actual['tick']==scope.clock[0]+1 and pin(actual['frame_sha']) and pin(actual['branch_sha']) and actual['scope_type']=='committed_native_receipt','actual committed receipt scope')
 return dict(status='exact_preview_parity' if (actual['frame_sha'],actual['branch_sha'])==(selected.preview_frame_sha,selected.preview_branch_sha) else 'preview_diverged',action_sha=selected.action_sha,preview_id=selected.identity,actual_frame_sha=actual['frame_sha'],actual_branch_sha=actual['branch_sha'],physical_authority=False)
