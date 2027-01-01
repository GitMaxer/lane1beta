"""Explicit multi-carrier read/proposal interchange, detached.

Original v1 wire schema preserved; only trusted local concrete carriers allowed.
No duck typing, type monkey-patching, extra raw M, or authority upgrade.
"""
from ..purple_hkb_cross_color_jan01.bridge import (
    ReadFrame,ProposalFrame,Route,Query,Field,Geometry,Typed64,SCHEMA,
    sha,parse,exact,digest,hexmask,bounded_policy,field_lane,envelope,check_envelope,
    pack_snapshot,unpack_snapshot,Verified,blue_encode,blue_decode,require,name,integer,encode,
)
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
import numpy as np
import math

CARRIERS=(BodyInterface,CompactGate,PersistentCompactGate)

def state(body):
    require(type(body) in CARRIERS,'trusted concrete HKB carrier')
    if type(body)is BodyInterface:body._source_ready()
    return body._state()

def bind(body,frame):
 require(type(body) in CARRIERS and type(frame) in (ReadFrame,ProposalFrame),'actual root public interface')
 ep,gen,directory=state(body);require(frame.owner==body.owner._owner.namespace and (frame.epoch,frame.generation,frame.source_directory)==(ep,gen,directory),'current body binding')
 require(directory is not None,'issued or pending source directory required');digest(directory)
 if gen is not None:digest(gen)
 return dict(owner=name(frame.owner),source_epoch=integer(ep),memory_generation=gen,source_directory=directory,request_sha=digest(frame.request_sha),frame_sha=sha(frame.wire()))

def issue_read(body,packet):
 require(type(body) in CARRIERS,'actual body');q=Query.parse(packet);frame=body.read(packet);binding=bind(body,frame);raw=parse(frame.wire());f=raw['factual'];g=raw['geometry'];u=raw['uncertainty']
 rows=()
 if g['status']=='recovered':
  require(f['status']=='observed' and raw['generation'] is not None and not q.uncertain and len(q.orientations)==1,'paired source geometry')
  require([z[0] for z in g['levels']]==[z[0] for z in g['relations']],'paired facet identity')
  rows=tuple((a,lev,tuple(w)) for (a,lev),(j,w) in zip(g['levels'],g['relations'],strict=True));require(g['address'] is not None and g['proof'] is not None,'qualified geometry proof')
 blue=field_lane(rows,'recovered_source_geometry' if rows else 'unavailable');blue.update(status=g['status'],address=g['address'],proof=g['proof'],conflict_mask=f['conflict_mask'],insufficient_mask=f['insufficient_mask'],micro_mask=f['micro_mask'],level_mask=f['level_mask'],unknown_mask=u['unknown_mask'])
 for k in ('conflict_mask','insufficient_mask','micro_mask','level_mask','unknown_mask'):hexmask(blue[k])
 # Keep all orientations of the actual caller packet, not an inferred identity.
 yellow=dict(type='purple.yellow.role-context-reference.v1',origin='addressed_source_read',location=(q.scope,q.context,q.time),routes=tuple(dict(predicate=o.predicate,from_role=o.from_role,to_role=o.to_role,addressed_identity=o.identity,declared_route_confidence=o.confidence) for o in q.orientations),uncertain=q.uncertain,answer=None,token_id=None,logit=None,feature_authority=False,execution_permitted=False)
 source=dict(type='purple.source-receipt-reference.v1',status=f['status'],source_path=('body','factual'),witness_count=len(f['pins']),receipt_use='source_receipt_only_not_UKC_cue',source_authority=False,execution_permitted=False)
 uncertainty=dict(type='purple.read-uncertainty.v1',source_status=f['status'],geometry_status=g['status'],confidence=u['confidence'],unknown_mask=u['unknown_mask'],conflict_mask=f['conflict_mask'],insufficient_mask=f['insufficient_mask'])
 return envelope(binding,'source_read',raw,dict(source=source,blue=blue,yellow=yellow,uncertainty=uncertainty))

def issue_proposal(body,routes,**policy):
 require(type(body) in CARRIERS and type(routes)is tuple and 1<=len(routes)<=16 and all(type(r)is Route for r in routes),'actual typed route inputs');p=bounded_policy(policy);frame=body.propose(routes,**p);binding=bind(body,frame);raw=parse(frame.wire());outs=raw['routes'];require(len(outs) in (0,len(routes)),'route output arity')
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

def _receive(raw,body,kind,expected,policy=None):
 require(type(body) in CARRIERS,'trusted actual root body')
 try:
  ep,gen,directory=state(body);canonical=unpack_snapshot(raw);x=check_envelope(parse(canonical));b=x['binding']
  if b['owner']!=body.owner._owner.namespace:return Verified('foreign',None)
  if b['source_epoch']!=ep or b['memory_generation']!=gen or b['source_directory']!=directory:return Verified('stale_or_wrong_directory',None)
  if x['kind']!=kind:return Verified('wrong_kind',None)
  # Query/Route objects supplied by trusted caller, not from received packet.
  actual=issue_read(body,expected) if kind=='source_read' else issue_proposal(body,expected,**(policy or {}))
  if actual!=canonical:return Verified('mismatch',None)
  require(state(body)==(ep,gen,directory),'source changed during receive')
  if kind=='source_read':status='verified_source_receipt' if x['body']['factual']['status']=='observed' else 'verified_source_refusal'
  else:status='verified_resonance_only' if x['body']['status']=='candidate_only' else 'verified_proposal_refusal'
  return Verified(status,canonical)
 except (ValueError,TypeError,KeyError,AttributeError,IndexError,RecursionError,OverflowError):return Verified('invalid_or_unavailable',None)
def receive_read(raw,body,packet):return _receive(raw,body,'source_read',packet)
def receive_proposal(raw,body,routes,**policy):return _receive(raw,body,'resonance_proposal',routes,policy)

def blue_projection(verified,reliability,body,packet,*,width=256):
 """Detached Blue Typed64 numerical control, no HKB confidence invented.

External diagnostic reliability explicitly provided, not source evidence. The
private geometry adapter does not produce native spikes or Blue sensor labels.
"""
 require(type(verified)is Verified and verified.status=='verified_source_receipt' and verified.canonical is not None,'verified read required');current=receive_read(verified.canonical,body,packet);require(current.status=='verified_source_receipt','fresh current source receipt required');x=check_envelope(parse(current.canonical));lane=x['lanes']['blue'];require(lane['status']=='recovered' and lane['origin']=='recovered_source_geometry' and lane['schema']==SCHEMA,'actual recovered local triad')
 rows=tuple((i,l,tuple(w)) for i,l,w in lane['rows']);f=Field(rows);require(type(reliability)is dict and set(reliability)=={i for i,l,w in rows} and all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in reliability.values()),'external per-facet diagnostic reliability required')
 known=np.zeros(64,dtype=bool);levels=np.full(64,-1,dtype=np.int16);weights=np.zeros((64,3),float);rel=np.zeros(64,float)
 for i,l,w in f.rows:known[i]=True;levels[i]=l;weights[i]=w;rel[i]=reliability[i]
 t=Typed64(Geometry(3),levels,weights,rel,known);proj=blue_encode(t,width);back=blue_decode(proj)
 require(np.array_equal(back.known,known) and np.array_equal(back.level,levels),'exact mask/ordinal preservation')
 return dict(type='purple.blue.projection-diagnostic.v1',width=width,schema=SCHEMA,topology=t.spec.key,exact_basis=proj.exact_basis,known_mask=hex(f.mask),max_occupancy_error=float(np.max(np.abs(back.occupancy-weights))),max_reliability_error=float(np.max(np.abs(back.reliability-rel))),reliability_origin='caller_diagnostic_not_HKB_confidence',source_authority=False,execution_permitted=False,projection=proj)
