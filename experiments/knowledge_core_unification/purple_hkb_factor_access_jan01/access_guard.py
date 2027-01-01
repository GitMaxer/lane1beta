"""Detached current-source typed factor marker boundary, no answer or authority."""
from dataclasses import dataclass,field
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from factor import Policy
from evaluate import CurrentBank,same
from world import IROLES
@dataclass(frozen=True)
class FactorRouteHint:
 status:str
 route:tuple|None
 theta_sha:str
 source_epoch:int|None
 generation:str|None
 directory:str|None
 context_marker_pins:tuple=()
 role_marker_pins:tuple=()
 source_authority:bool=field(default=False,init=False)
 execution_permitted:bool=field(default=False,init=False)

def route_hint(theta,policies,body,registry,scope,time,predicate,context_input,role_input):
 """Input triple is exact caller-registered source key, field, receipt pins.
 Outputs descriptor-derived actual typed route, never source facts or answers.
 """
 def out(status,route=None,state=(None,None,None),cp=(),rp=()):return FactorRouteHint(status,route,theta.pin,*state,cp,rp)
 try:
  body._source_ready();state=body._state();owner=body.owner
  if predicate not in owner.roles:return out('unknown_predicate',state=state)
  for factor,(key,field,pins) in zip(('context','role'),(context_input,role_input)):
   if type(key)is not tuple or len(key)!=7 or (key[3],key[4],key[6])!=(f'{factor}-input',*IROLES):return out('marker_type_unqualified',state=state)
   q=_probe(key);f=factual(owner,q);ex=owner.read(q.wire(),exhaustive=True)
   if f.evidence.status!='observed' or not same(f.evidence,ex) or f.paired.rows!=field.rows or set(f.evidence.pins)!=set(pins):return out('marker_unqualified',state=state)
  bank=CurrentBank(body,registry,scope,time,{predicate:owner.roles[predicate]});c=bank.factor('context',predicate,context_input[1],theta.weights['context'],Policy(**policies['context']['policy']));r=bank.factor('role',predicate,role_input[1],theta.weights['role'],Policy(**policies['role']['policy']))
  body._source_ready()
  if body._state()!=state:return out('source_changed')
  if c.winner is None or r.winner is None:return out('factor_abstain',state=state)
  pair=owner.roles[predicate];route=((scope,c.winner,time),predicate,r.winner,pair[1-pair.index(r.winner)])
  return out('route_proposal_only',route,state,context_input[2],role_input[2])
 except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError):return out('input_or_source_unavailable')
