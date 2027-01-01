"""Detached current W38 + complete W39 margin certificate wrapper, no source writer."""
from dataclasses import dataclass
from types import MappingProxyType
from hashlib import sha256
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from request38 import Broker,Request
from source35 import Offer
from transfer32 import TransferCue,prepare_transfer,model_result
from pair34 import pair_guard,pair_query,pair_frame,apply_guard
from margin39 import margin_certify
from cover35 import from_pair
VERSION='purple.hkb.external-measurement-margin-request.v1'
PROOF_VERSION='purple.hkb.external-measurement-margin-proof.v1'
MAX_PROOF=8<<20

def digest(x):return sha256(x).hexdigest()
@dataclass(frozen=True)
class MarginRequest:
 wire:bytes
 inner:Request
 cue:TransferCue
 offer:Offer|None
 budget:int
 batch:bool
class MarginBroker:
 """Existing read-only source-guard broker; exact current proof reconstruction."""
 def __init__(self,base):
  require(type(base)is Broker,'exact existing W38 broker');self.base=base;self._seal=(base,base.view,base.provider,base._identity());self._requests=MappingProxyType({});self._guard=self._requests
 def _body(self):
  a,v,o,b=self._seal;require(self.base is a and a.view is v and a.provider is o and a._identity() is b and self._guard is self._requests,'foreign/replaced margin broker authority');return b
 def _compose(self,cue,offer,budget,batch,active,inner_wire=None):
  body=self._body();state=body._state();n=len(body.owner._journal);base_raw=self.base._frame(cue,offer,budget,batch,active);require(inner_wire is None or base_raw==inner_wire,'stale or foreign underlying current measurement frame');d=json.loads(base_raw);status=d['status'];selected=tuple(tuple(a) for a in d['selected']);source=None;margin=None;source_sha=d.get('source_proof_sha');actual_keys=tuple(tuple(k) for k in d.get('actual_keys',()));actual_types=tuple(d.get('actual_types',()));v=self.base.view
  if state[1] is not None and v.current() and source_sha is not None:
   p=prepare_transfer(v.bp,cue);g=pair_guard(v,p);r=apply_guard(p,g,pair_query(v.cal,p,'sparse'));source_raw=pair_frame(v,cue,p,model_result(v.cap,p,'sparse'),r);require(digest(source_raw)==source_sha and p['keys']==actual_keys and p['types']==actual_types,'complete current W38 source proof/roster mismatch');source=json.loads(source_raw)
   if p['status']=='current' and g['compatible'] and offer is not None:
    require(type(offer)is Offer and offer.owner==body._namespace() and offer.state==state and offer.keys==cue.measurement and offer.fingerprint==p['measurement'].ref.fingerprint and offer.observed==from_pair(p['measurement']),'foreign or stale actual margin availability')
    if active:require(self.base.provider.issued.get(id(offer)) is offer,'non-issued actual margin availability')
    q=margin_certify(v.cal,p['measurement'],p['types'],p['keys'],offer.available);require(not q['all_impossible'] or r['preferred'] is None,'margin certificate contradicts actual current preference');margin={k:x for k,x in q.items() if k!='selection_ns'}
    if q['all_impossible'] and not d.get('optimistic_all_impossible',False):status='certified_after_only_margin_refusal';selected=()
  require(body._state()==state and len(body.owner._journal)==n,'source changed during detached margin proof');mb=None if margin is None else encode(margin);proof=encode(dict(version=PROOF_VERSION,owner=body._namespace(),state=state,request_sha=digest(cue.wire()),base_request_sha=digest(base_raw),source_frame=source,source_frame_sha=source_sha,source_proof_complete=source is not None,margin_certificate=margin,margin_certificate_sha=None if mb is None else digest(mb),final_status=status,final_selected=selected,source_authority=False,execution_permitted=False));require(len(proof)<=MAX_PROOF,'complete margin proof budget exceeded')
  frame=dict(version=VERSION,owner=body._namespace(),state=state,request_sha=digest(cue.wire()),base_request_sha=digest(base_raw),base_status=d['status'],source_proof_sha=source_sha,source_proof_complete=source is not None,guard_manifest_sha=d.get('guard_manifest_sha'),measurement_fingerprint=d.get('measurement_fingerprint'),fit_policy_sha=d.get('fit_policy_sha'),pair_cal_policy_sha=d.get('pair_cal_policy_sha'),actual_keys=actual_keys,actual_types=actual_types,observed=d.get('observed'),available=d.get('available'),budget=budget,batch=batch,status=status,selected=selected,margin_status=None if margin is None else margin['status'],margin_all_impossible=bool(margin and margin['all_impossible']),margin_subsets=0 if margin is None else margin['subset_count'],margin_feasible_subsets=0 if margin is None else margin['feasible_subsets'],margin_certificate_sha=None if mb is None else digest(mb),complete_current_proof_sha=digest(proof),complete_current_proof_B=len(proof),blue=dict(type='purple.blue.external-measurement-margin-reference.v1',origin='requested_external_observation_only',facet_ids=selected,weights=None,ordinal=None,source_authority=False,execution_permitted=False),yellow=dict(type='purple.yellow.external-measurement-margin-reference.v1',status=status,facet_ids=selected,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False),source_authority=False,execution_permitted=False);return encode(frame),proof
 def _refused(self,cue,budget,batch):
  b=self._body();return encode(dict(version=VERSION,owner=b._namespace(),state=b._state(),request_sha=digest(cue.wire()),budget=budget,batch=batch,status='foreign_stale_or_invalid_margin_request',selected=(),source_authority=False,execution_permitted=False))
 def issue(self,cue,offer,budget,*,batch):
  inner=self.base.issue(cue,offer,budget,batch=batch)
  try:wire,_=self._compose(cue,offer,budget,batch,True,inner.wire)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):wire=self._refused(cue,budget,batch)
  item=MarginRequest(wire,inner,cue,offer,budget,batch);state=self._body()._state();r={k:v for k,v in self._requests.items() if tuple(json.loads(v.wire)['state'])==state};require(len(r)<64,'bounded local margin request capability roster');r[id(item)]=item;self._requests=MappingProxyType(r);self._guard=self._requests;return item
 def verify(self,raw,cue,offer,budget,*,batch):
  try:return type(raw)is bytes and raw==self._compose(cue,offer,budget,batch,True)[0]
  except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
 def proof(self,item):
  require(type(item)is MarginRequest and self._requests.get(id(item)) is item,'local current margin request capability required');wire,proof=self._compose(item.cue,item.offer,item.budget,item.batch,True,item.inner.wire);require(wire==item.wire,'stale current margin proof request');return proof
 def verify_proof(self,raw,proof,cue,offer,budget,*,batch):
  try:
   a,b=self._compose(cue,offer,budget,batch,True);return type(raw)is bytes and type(proof)is bytes and raw==a and proof==b
  except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
 def validate_receipts(self,item,ops):
  try:
   require(type(item)is MarginRequest and self._requests.get(id(item)) is item,'local current margin request capability');d=json.loads(item.wire);require(d['status']=='external_measurement_candidate_only' and d['selected'] and d['selected']==json.loads(item.inner.wire)['selected'],'margin refusal cannot authorize receipt');wire,_=self._compose(item.cue,item.offer,item.budget,item.batch,False,item.inner.wire);require(wire==item.wire,'stale current margin receipt request');r=self.base.validate_receipts(item.inner,ops);require(r['status']=='receipt_shape_current' and not r['source_authority'] and not r['execution_permitted'],'underlying actual receipt shape refused');return r|dict(margin_request_sha=digest(item.wire),source_authority=False,execution_permitted=False)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return dict(status='receipt_shape_refused',source_authority=False,execution_permitted=False)
