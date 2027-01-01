"""Detached read-only actual source measurement request; no writer or execution authority."""
from dataclasses import dataclass
from hashlib import sha256
import json
from types import MappingProxyType
from experiments.knowledge_core_unification.hkb.contract import Observation,encode,require
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write
from cover35 import from_pair,requirements,structural,exact,N,IDS
from source35 import Observer,Offer
from pairs32 import read_pair
from pair34 import pair_guard,pair_query,pair_frame,apply_guard
from guard33 import CompatibilityView
from transfer32 import TransferCue,prepare_transfer,model_result
from policy36 import choose_step
from bound37 import certify
VERSION='purple.hkb.external-measurement-request.v1'

def digest(x):return sha256(x).hexdigest()
@dataclass(frozen=True)
class Request:
 wire:bytes
 cue:TransferCue
 offer:Offer|None
 budget:int
 batch:bool
class Broker:
 """Existing one-owner view only. External actor is separate, never invoked here."""
 def __init__(self,view,provider):
  require(type(view)is CompatibilityView and type(provider)is Observer and provider.body is view.bp.body,'one exact existing source/availability provider');self.view=view;self.provider=provider;self._seal=(view,provider,view.bp,view.bp.body,view.bp.public);self._issued=MappingProxyType({});self._issued_guard=self._issued
 def _identity(self):
  a,b,p,body,f=self._seal;require(self.view is a and self.provider is b and a.bp is p and p.body is body and p.public is f and b.body is body,'foreign/replaced measurement authority');require(self._issued is self._issued_guard,'replaced request capability roster');return body
 def _frame(self,cue,offer,budget,batch,active):
  body=self._identity();require(type(cue)is TransferCue and type(budget)is int and 0<=budget<=2*N and type(batch)is bool,'typed bounded measurement request');state=body._state();base=dict(version=VERSION,owner=body._namespace(),state=state,request_sha=digest(cue.wire()),budget=budget,batch=batch,source_authority=False,execution_permitted=False);selected=();status='source_or_guard_not_current';detail={}
  if state[1] is None:status='pending_memory'
  elif self.view.current():
   p=prepare_transfer(self.view.bp,cue);g=pair_guard(self.view,p);r=apply_guard(p,g,pair_query(self.view.cal,p,'sparse'));raw=pair_frame(self.view,cue,p,model_result(self.view.cap,p,'sparse'),r);detail=dict(source_proof_sha=digest(raw),guard_manifest_sha=self.view.manifest_sha,fit_policy_sha=self.view.cap.policy_sha,pair_cal_policy_sha=self.view.cal.policy_sha,actual_keys=p['keys'],actual_types=p['types'],path_result=p.get('path_result'),current_candidate_status=r['status'])
   if p['status']!='current':status=p['status']
   elif not g['compatible']:status='actual_source_guard_unqualified'
   elif r['preferred'] is not None:status='already_direct_candidate_hint'
   elif offer is None:status='availability_not_issued'
   else:
    require(type(offer)is Offer and offer.owner==body._namespace() and offer.state==state and offer.keys==cue.measurement and offer.fingerprint==p['measurement'].ref.fingerprint and offer.observed==from_pair(p['measurement']),'foreign or stale actual availability offer')
    if active:require(self.provider.issued.get(id(offer)) is offer,'non-issued availability offer')
    models=self.view.cap.policy['models']['sparse'];m=offer.observed;req=requirements(models,p['types']);s=structural(m,req);b=certify(self.view.cal,p['measurement'],p['types'],p['keys'],offer.available);bc={k:v for k,v in b.items() if k!='selection_ns'};detail|=dict(measurement_fingerprint=offer.fingerprint,measurement_keys=offer.keys,observed=(m.before,m.after),available=offer.available,source_offer_event=offer.event,structural=s,optimistic_bound_sha=digest(encode(bc)),optimistic_all_impossible=b['all_impossible'])
    if b['all_impossible']:status='certified_no_possible_direct_completion'
    elif budget==0:status='budget_exhausted'
    elif not s['supported']:
     plan,n=exact(m,req,offer.available);detail|=dict(minimum_structural=None if plan is None else len(plan),minimum_set=plan,structural_subsets_tested=n)
     if plan is None or len(plan)>budget:status='structural_cover_unavailable_or_overbudget'
     else:selected=plan if batch else plan[:1];status='external_measurement_candidate_only'
    else:
     plan=choose_step(p['measurement'],p['types'],models,offer.available,budget,'worst',r,0);selected=plan['actions'];status='external_measurement_candidate_only' if selected else plan['status'];detail|=dict(minimum_structural=0,measurement_value_status=plan['status'],output_separation=plan['output_separation'],input_unlock=plan['input_unlock'])
  require(body._state()==state,'source changed while forming measurement request')
  frame=base|detail|dict(status=status,selected=selected,blue=dict(type='purple.blue.external-measurement-reference.v1',origin='requested_external_observation_only',facet_ids=selected,weights=None,ordinal=None,source_authority=False,execution_permitted=False),yellow=dict(type='purple.yellow.external-measurement-reference.v1',status=status,facet_ids=selected,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False));wire=encode(frame);require(len(wire)<=256<<10,'bounded detached measurement wire');return wire
 def _refused(self,cue,budget,batch):
  body=self._identity();return encode(dict(version=VERSION,owner=body._namespace(),state=body._state(),request_sha=digest(cue.wire()),budget=budget,batch=batch,status='foreign_stale_or_invalid_measurement_request',selected=(),source_authority=False,execution_permitted=False))
 def issue(self,cue,offer,budget,*,batch):
  try:wire=self._frame(cue,offer,budget,batch,True)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):wire=self._refused(cue,budget,batch)
  item=Request(wire,cue,offer,budget,batch);state=self._identity()._state();roster={k:r for k,r in self._issued.items() if tuple(json.loads(r.wire)['state'])==state};require(len(roster)<64,'bounded issued external request roster');roster[id(item)]=item;self._issued=MappingProxyType(roster);self._issued_guard=self._issued;return item
 def verify(self,raw,cue,offer,budget,*,batch):
  try:return type(raw)is bytes and len(raw)<=256<<10 and raw==self._frame(cue,offer,budget,batch,True)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
 def validate_receipts(self,item,ops):
  """Read-only lineage/shape check; an external source controller alone may write."""
  try:
   body=self._identity();require(type(item)is Request and self._issued.get(id(item)) is item and item.offer is not None and type(ops)is tuple and len(ops)==2 and all(type(o)is Write for o in ops),'typed local request and two actual witness packets required');d=json.loads(item.wire);require(d['status']=='external_measurement_candidate_only' and item.wire==self._frame(item.cue,item.offer,item.budget,item.batch,False),'stale or unauthorized request frame');offer=item.offer;actions=tuple(tuple(a) for a in d['selected']);require(actions and len(actions)<=item.budget,'empty/overbudget selected observation');pair,status=read_pair(body,offer.keys);require(status=='observed' and pair.ref.fingerprint==offer.fingerprint,'actual source pair changed');old={sid:body.owner._active[sid][1] for sid in pair.ref.source_ids};require(len(old)==2 and len({r.group for r in old.values()})==2,'source needs two current distinct witness groups');seen=set();packets=[]
   for op in ops:
    new=Observation.parse(op.packet,body.owner.parameters);require(new.source in old and new.source not in seen,'foreign/duplicate actual witness');seen.add(new.source);prior=old[new.source];require(op.expected_prior==prior.revision and new.revision==prior.revision+1,'actual source revision CAS mismatch');fields=('source','group','event','scope','context','time','predicate','left','right','present','intervals','partition');require(all(getattr(new,k)==getattr(prior,k) for k in fields),'actual observation changed source scope/identity/polarity')
    for side,(a,b,la,lb) in enumerate(((prior.before,new.before,prior.before_levels,new.before_levels),(prior.after,new.after,prior.after_levels,new.after_levels))):
     aa,bb,al,bl=map(dict,(a,b,la,lb));new_ids={i for i in bb if i not in aa};expect={i for i,j in IDS.items() if (side,j) in actions};require(new_ids==expect and set(bb)==set(aa)|expect and set(bl)==set(al)|expect and all(bb.get(i)==v for i,v in aa.items()) and all(bl.get(i)==v for i,v in al.items()),'receipt supplied forbidden/missing facet or changed prior raw measurement')
    packets.append((new.source,new.revision,digest(op.packet)))
   require(seen==set(old) and body._state()==offer.state,'incomplete or stale actual witness receipt set');return dict(status='receipt_shape_current',request_sha=digest(item.wire),source_state=offer.state,packets=tuple(packets),selected=actions,source_authority=False,execution_permitted=False)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return dict(status='receipt_shape_refused',source_authority=False,execution_permitted=False)
