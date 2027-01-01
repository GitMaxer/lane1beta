"""Detached Purple -> Blue/Yellow candidate/read envelope for actual BodyInterface.

No local lexical ID, answer, logit, motor, write, native or execution authority.
Receiver independently re-reads complete exact BodyInterface expected request.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import math,re,copy
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import Query,encode,decode,require,name,integer
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,ReadFrame,ProposalFrame
from experiments.knowledge_core_unification.purple_hkb_sparse_route_certificate_jan01.adapter import Route
from experiments.knowledge_core_unification.hmce.vsa2_microzones.geometry import Geometry,Typed64,encode as blue_encode,decode as blue_decode,SCHEMA
VERSION='purple.cross-color.read.v1';COMPACT='purple.cross-color.pin-table.v1';MAX=4<<20;MAX_PINS=16384
POLICY={'top_k':4,'max_pages':64,'min_coverage':.5,'min_margin':.01,'max_score':.4,'level_weight':.5}
DIGEST=re.compile(r'^[0-9a-f]{64}$')
def sha(raw):return sha256(raw).hexdigest()
def parse(raw,cap=MAX):
 try:
  x=decode(raw,limit=cap);require(type(x)is dict and encode(x)==raw,'exact canonical object');return x
 except (ValueError,TypeError,UnicodeError,RecursionError,OverflowError) as e:raise ValueError('invalid bridge packet') from e
def exact(x,keys):require(type(x)is dict and set(x)==set(keys),'exact bridge schema');return x
def digest(x):require(type(x)is str and DIGEST.fullmatch(x) is not None,'SHA256');return x
def hexmask(x):
 require(type(x)is str and x.startswith('0x'),'mask string');v=int(x,16);require(0<=v<1<<64 and hex(v)==x,'64-axis mask');return v
def bounded_policy(policy):
 require(set(policy)<=set(POLICY),'explicit proposal policy');p=POLICY|policy
 require(type(p['top_k'])is int and 1<=p['top_k']<=16 and type(p['max_pages'])is int and 1<=p['max_pages']<=256,'bounded routes')
 require(all(type(p[k])in (int,float) and math.isfinite(p[k]) and 0<=p[k]<=1 for k in ('min_coverage','min_margin','max_score','level_weight')),'finite policy');return p
def bind(body,frame):
 require(type(body)is BodyInterface and type(frame) in (ReadFrame,ProposalFrame),'actual root public interface')
 body._source_ready();ep,gen,directory=body._state();require(frame.owner==body.owner._owner.namespace and (frame.epoch,frame.generation,frame.source_directory)==(ep,gen,directory),'current body binding')
 require(directory is not None,'issued or pending source directory required');digest(directory)
 if gen is not None:digest(gen)
 return dict(owner=name(frame.owner),source_epoch=integer(ep),memory_generation=gen,source_directory=directory,request_sha=digest(frame.request_sha),frame_sha=sha(frame.wire()))
def field_lane(rows,origin):
 f=Field(tuple((i,lev,tuple(w)) for i,lev,w in rows))
 return dict(type='purple.blue.local-triad.v1',schema=SCHEMA,origin=origin,rows=f.rows,paired_mask=hex(f.mask),reliability=None,reliability_origin='not_supplied_by_HKB',source_authority=False,execution_permitted=False)
def envelope(binding,kind,body_frame,lanes):
 raw=encode(dict(version=VERSION,binding=binding,kind=kind,body=body_frame,lanes=lanes,source_authority=False,proposal_authority=False,execution_permitted=False))
 require(len(raw)<=MAX,'full bridge byte budget');return raw

def issue_read(body,packet):
 require(type(body)is BodyInterface,'actual body');q=Query.parse(packet);frame=body.read(packet);binding=bind(body,frame);raw=parse(frame.wire());f=raw['factual'];g=raw['geometry'];u=raw['uncertainty']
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
 require(type(body)is BodyInterface and type(routes)is tuple and 1<=len(routes)<=16 and all(type(r)is Route for r in routes),'actual typed route inputs');p=bounded_policy(policy);frame=body.propose(routes,**p);binding=bind(body,frame);raw=parse(frame.wire());outs=raw['routes'];require(len(outs) in (0,len(routes)),'route output arity')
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

def check_envelope(x):
 exact(x,('version','binding','kind','body','lanes','source_authority','proposal_authority','execution_permitted'));require(x['version']==VERSION and x['kind'] in ('source_read','resonance_proposal') and all(x[k] is False for k in ('source_authority','proposal_authority','execution_permitted')),'bridge authority/version')
 b=exact(x['binding'],('owner','source_epoch','memory_generation','source_directory','request_sha','frame_sha'));name(b['owner']);integer(b['source_epoch']);digest(b['source_directory']);digest(b['request_sha']);digest(b['frame_sha'])
 if b['memory_generation'] is not None:digest(b['memory_generation'])
 f=x['body'];require(type(f)is dict and f.get('owner')==b['owner'] and f.get('epoch')==b['source_epoch'] and f.get('generation')==b['memory_generation'] and f.get('source_directory')==b['source_directory'] and f.get('request_sha')==b['request_sha'] and f.get('execution_permitted') is False,'body header pin')
 require(sha(encode(f))==b['frame_sha'],'body frame hash')
 if x['kind']=='source_read':require(f.get('version')=='hkb.source-read.v1' and f.get('proposal_authority')is False,'read frame type')
 else:require(f.get('version')=='hkb.resonances.v1' and f.get('source_authority')is False,'proposal frame type')
 return x

def pin_lists(x):
 if x['kind']=='source_read':yield x['body']['factual'],'pins'
 else:
  for route in x['body']['routes']:
   for hit in route['hits']:yield hit,'pins'
def check_pin(p):
 require(type(p)is list and len(p)==5,'exact source receipt');name(p[0]);integer(p[1]);name(p[2]);digest(p[3]);digest(p[4]);return p

def pack_snapshot(raw):
 x=check_envelope(parse(raw));y=copy.deepcopy(x);table=[];index={};total=0
 for obj,k in pin_lists(y):
  refs=[];require(type(obj[k])is list and len(obj[k])<=MAX_PINS,'pin list budget');total+=len(obj[k]);require(total<=MAX_PINS,'total pin refs budget')
  for pin in obj[k]:
   ck=encode(check_pin(pin))
   if ck not in index:require(len(table)<MAX_PINS,'pin table budget');index[ck]=len(table);table.append(pin)
   refs.append(index[ck])
  obj[k]={'pin_refs':refs}
 result=encode(dict(version=COMPACT,canonical_sha=sha(raw),pin_table=table,envelope=y,source_authority=False,execution_permitted=False));require(len(result)<=MAX,'compact bridge byte budget');return result

def unpack_snapshot(raw):
 try:
  x=parse(raw)
  if x.get('version')==VERSION:check_envelope(x);return raw
  exact(x,('version','canonical_sha','pin_table','envelope','source_authority','execution_permitted'));require(x['version']==COMPACT and x['source_authority']is False and x['execution_permitted']is False,'compact type/no authority');digest(x['canonical_sha']);table=x['pin_table'];require(type(table)is list and len(table)<=MAX_PINS,'pin table bound');keys=[encode(check_pin(p)) for p in table];require(len(keys)==len(set(keys)),'duplicate pin')
  y=x['envelope'];require(type(y)is dict,'envelope object');total=0
  for obj,k in pin_lists(y):
   refs=exact(obj[k],('pin_refs',))['pin_refs'];require(type(refs)is list,'pin refs');total+=len(refs);require(total<=MAX_PINS,'expanded pin reference cap');out=[]
   for i in refs:require(type(i)is int and 0<=i<len(table),'pin reference');out.append(table[i])
   obj[k]=out
  result=encode(y);require(len(result)<=MAX and sha(result)==x['canonical_sha'],'reconstruction bytes');check_envelope(y);require(pack_snapshot(result)==raw,'canonical pin table/no orphan refs');return result
 except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError,OverflowError) as e:raise ValueError('invalid compact bridge') from e

@dataclass(frozen=True)
class Verified:
 status:str
 canonical:bytes|None
 source_authority:bool=field(default=False,init=False)
 proposal_authority:bool=field(default=False,init=False)
 execution_permitted:bool=field(default=False,init=False)

def _receive(raw,body,kind,expected,policy=None):
 require(type(body)is BodyInterface,'trusted actual root body')
 try:
  body._source_ready();ep,gen,directory=body._state();canonical=unpack_snapshot(raw);x=check_envelope(parse(canonical));b=x['binding']
  if b['owner']!=body.owner._owner.namespace:return Verified('foreign',None)
  if b['source_epoch']!=ep or b['memory_generation']!=gen or b['source_directory']!=directory:return Verified('stale_or_wrong_directory',None)
  if x['kind']!=kind:return Verified('wrong_kind',None)
  # Query/Route objects supplied by trusted caller, not from received packet.
  actual=issue_read(body,expected) if kind=='source_read' else issue_proposal(body,expected,**(policy or {}))
  if actual!=canonical:return Verified('mismatch',None)
  body._source_ready();require(body._state()==(ep,gen,directory),'source changed during receive')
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
