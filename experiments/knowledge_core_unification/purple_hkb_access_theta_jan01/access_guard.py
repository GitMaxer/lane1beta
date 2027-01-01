"""Optional verified input marker boundary; frozen Theta has no authority itself."""
from dataclasses import dataclass,field
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from theta import scores,choose
@dataclass(frozen=True)
class AccessHint:
 status:str
 route_family:int|None
 theta_sha:str
 source_epoch:int|None
 memory_generation:str|None
 source_directory:str|None
 marker_key:tuple
 marker_pins:tuple
 source_authority:bool=field(default=False,init=False)
 execution_permitted:bool=field(default=False,init=False)

def access_hint(theta,policy,body,marker_key,field,expected_pins):
 """Independent caller-supplied marker receipt; exact current source or refuse.
 No query target/content/result is accepted by access selector.
 """
 def out(status,route=None,state=(None,None,None),pins=()):return AccessHint(status,route,theta.pin,*state,marker_key,pins)
 try:
  body._source_ready();state=body._state()
  if type(marker_key)is not tuple or len(marker_key)!=7 or (marker_key[3],marker_key[4],marker_key[6])!=('route-marker','sensor','descriptor'):return out('marker_unqualified',state=state)
  q=_probe(marker_key);actual=factual(body.owner,q);ex=body.owner.read(q.wire(),exhaustive=True)
  if actual.evidence.status!='observed' or any(getattr(actual.evidence,k)!=getattr(ex,k) for k in ('status','identity','anchor','events','groups','pins','intervals','facets')) or actual.paired.rows!=field.rows or set(actual.evidence.pins)!=set(expected_pins):return out('marker_unqualified',state=state)
  selected=choose(scores(theta,field),policy)
  body._source_ready()
  if body._state()!=state:return out('source_changed')
  return out('route_proposal_only' if selected is not None else 'route_abstain',selected,state,actual.evidence.pins)
 except (ValueError,TypeError,KeyError,AttributeError):return out('marker_unavailable')
