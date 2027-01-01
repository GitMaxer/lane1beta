"""Carrier-neutral proposal interchange using complete issued M.

Each side independently holds an exact current SessionV2, not a received
frame or a result cache. Same canonical v1 wire as the ordinary bridge.
Pending state can issue explicit refusal but no geometry. Source changes
require explicit rebind; stale endpoints do not silently revive.
"""
from ..purple_hkb_unified_carrier_jan01.bridge import (
    CARRIERS,Route,Verified,state,bind,bounded_policy,parse,field_lane,envelope,
    check_envelope,pack_snapshot,unpack_snapshot,require,issue_read,receive_read,
)
from ..purple_hkb_issued_search_jan01.session_v2 import SessionV2

class Endpoint:
    def __init__(self,body):
        require(type(body)in CARRIERS,'trusted concrete body');self.body=body;self.pin=state(body)
        self.session=None if self.pin[1]is None else SessionV2(body)
        require(self.session is None or self.session.pin==self.pin,'source changed during binding')
    def _frame(self,routes,policy):
        if self.session is None:
            require(state(self.body)==self.pin and self.pin[1]is None,'stale pending endpoint')
            frame=self.body.propose(routes,**policy);require(frame.status=='pending_memory','pending proposal refusal only');return frame
        require(type(self.session)is SessionV2 and self.session.body is self.body and self.session.pin==self.pin,'foreign session')
        return self.session.propose(routes,**policy)[0]
    def issue_proposal(self,routes,**policy):return _issue(self,routes,**policy)
    def receive_proposal(self,raw,routes,**policy):
        """Receiver independently scores actual current M and verifies live displayed proofs."""
        try:
            ep,gen,directory=state(self.body);canonical=unpack_snapshot(raw);x=check_envelope(parse(canonical));b=x['binding']
            if b['owner']!=self.body.owner._owner.namespace:return Verified('foreign',None)
            if (b['source_epoch'],b['memory_generation'],b['source_directory'])!=(ep,gen,directory):return Verified('stale_or_wrong_directory',None)
            if x['kind']!='resonance_proposal':return Verified('wrong_kind',None)
            if self.pin!=(ep,gen,directory):return Verified('stale_endpoint',None)
            actual=self.issue_proposal(routes,**policy)
            if actual!=canonical:return Verified('mismatch',None)
            require(state(self.body)==(ep,gen,directory),'changed source during receipt')
            return Verified('verified_resonance_only' if x['body']['status']=='candidate_only' else 'verified_proposal_refusal',canonical)
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,RecursionError,OverflowError):return Verified('invalid_or_unavailable',None)

def _issue(endpoint,routes,**policy):
 body=endpoint.body
 require(type(body) in CARRIERS and type(routes)is tuple and 1<=len(routes)<=16 and all(type(r)is Route for r in routes),'actual typed route inputs');p=bounded_policy(policy);frame=endpoint._frame(routes,p);binding=bind(body,frame);raw=parse(frame.wire());outs=raw['routes'];require(len(outs) in (0,len(routes)),'route output arity')
 blue=[];yellow=[];uncertain=[]
 for i,r in enumerate(routes):
  out=outs[i] if outs else None
  b=field_lane(r.cue.rows,'independent_input_cue_not_source_fact');b.update(route_index=i,location=r.location,predicate=r.predicate,from_role=r.from_role,to_role=r.to_role,status=out['status'] if out else raw['status']);blue.append(b)
  hits=[] if out is None else out['hits'];eligible=0 if out is None else out['eligible'];local=None if out is None else out['candidate'];status=raw['status'] if out is None else out['status']
  require(eligible>=len(hits),'eligible candidate count');
  # Body hit proofs are *candidate* geometry proof references, never UKC Cue
  # witnesses or a newly observed relation. Keep input orientation independent.
  y=dict(type='purple.yellow.role-context-resonance.v1',route_index=i,location=r.location,predicate=r.predicate,from_role=r.from_role,to_role=r.to_role,cue_mask=hex(r.cue.mask),status=status,local_candidate=local,candidate_path=None if out is None else ('body','routes',i,'hits'),candidate_count=eligible,displayed_count=len(hits),answer=None,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False);yellow.append(y)
  # A top_k prefix can't certify entropy/full competitor margin. Do not guess.
  uncertain.append(dict(route_index=i,status=status,eligible=eligible,displayed=len(hits),truncated=eligible>len(hits),displayed_margin=(hits[1]['distance']-hits[0]['distance']) if len(hits)>=2 else None,numerical_bound=raw['numerical_bound'],confidence=None,entropy=None))
 selected=raw['selected'];require(selected is None or raw['status']=='candidate_only','global candidate only')
 lanes=dict(source=dict(type='purple.candidate-proof-reference.v1',status='candidate_proofs_only_not_source_read',source_path=None,proof_path=('body','routes'),source_authority=False,execution_permitted=False),blue=blue,yellow=dict(type='purple.yellow.resonance-set.v1',status=raw['status'],global_candidate_hint=selected,routes=yellow,answer=None,token_id=None,logit=None,source_authority=False,execution_permitted=False),uncertainty=dict(type='purple.proposal-uncertainty.v1',status=raw['status'],policy=p,pages_checked=raw['pages_checked'],routes=uncertain,confidence=None))
 return envelope(binding,'resonance_proposal',raw,lanes)
