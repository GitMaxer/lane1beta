"""One current source authority; exact factor roster across actual raw/sole carriers."""
from collections import Counter,defaultdict
from hashlib import sha256
from types import MappingProxyType
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import Observation,encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import Memory,Slot,_probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,ReadFrame
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.purple_hkb_complete_issuance_jan01.complete import _same_field
from experiments.knowledge_core_unification.purple_hkb_delta_issuance_jan01.directory import lookup,descriptor,seal
from experiments.knowledge_core_unification.purple_compact_sole_jan01.gate import CompactGate,CompactIssued
from experiments.knowledge_core_unification.purple_compact_sole_jan01.carrier import CompactM
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from adapter27 import Adapter,Cursor,Record,relevant,fullkey,anchor_sign,CONTENT
from fixture27 import FACTORS,DESC,PRED,ROLES
from lineage import full
from factor import sha
from sole_deep import SoleSurface,inventory as sole_inventory,DecodeSession,event_ids

def authority(body):
 if type(body)is BodyInterface:
  m=body.gate.issued.memory;require(type(m)is Memory,'raw authority lacks actual raw Memory');return 'stock-raw',sha(('raw',m.predicates,m.width,m.seed))
 require(type(body)is SoleSurface and type(body.gate) in (CompactGate,PersistentCompactGate),'explicit sole authority surface')
 m=body.gate.issued.memory;require(type(m)is CompactM,'sole authority must not contain raw M');return ('persistent' if type(body.gate)is PersistentCompactGate else 'stock')+'-sole-'+body.gate.policy.representation,sha(body.gate.policy.wire())
def ids(body,event):
 if type(body)is BodyInterface:return tuple(body.gate.incidence.sources.get(event,()))
 return event_ids(body,event)
def observed_roster(body,tag):
 body._source_ready();st=body._state();post=defaultdict(Counter);events=defaultdict(set)
 for pin,row in body.owner._active.values():
  require(body.owner._atlas.current(body.owner._owner,pin),'stale raw source receipt')
  e=_id(row.scope,row.event);events[e].add(row.source)
  for p in body.owner._keys(row):post[p][e]+=1
 require({p:dict(v) for p,v in post.items()}=={p:dict(v) for p,v in body.owner._postings.items()},'independent owner posting roster incomplete')
 require(set(events)==set(body.gate.incidence.sources) and all(v==set(ids(body,e)) for e,v in events.items()),'independent source event roster incomplete')
 if type(body)is BodyInterface or type(body.gate)is CompactGate:require({p:dict(v) for p,v in post.items()}=={p:dict(v) for p,v in body.gate.incidence.postings.items()},'stock incidence posting roster incomplete')
 require(body._state()==st,'source changed during roster');return {p for p in post if relevant(p,tag)}

class CarrierAdapter(Adapter):
 def __init__(self,w,theta):
  self.w=w;self.body=w['body'];self.tag=w['tag'];self.theta=theta;self.theta_sha=sha(theta);self._theta_pin=self.theta_sha;self.weights=MappingProxyType(dict(theta['factor_weights']));self.state=self.body._state();require(self.state[1] is not None,'source memory pending')
  self.access_width=w['width'];require(self.access_width in (256,512),'fixed factor access dimension');self.authority,self.policy_sha=authority(self.body);self._authority_pin=(self.authority,self.policy_sha,self.access_width)
  self.cursor=Cursor(self.body,self.tag);self._inventory();roster=observed_roster(self.body,self.tag);self.records={};cache=self._session()
  for p in sorted(roster):self.records[p]=self._record(p,cache)
  self.bootstrap_pages=self._pages(cache);self._atlas_pin=self.atlas_pin();self._finish();self.current()
 def atlas_pin(self):
  if type(self.body)is SoleSurface and type(self.body.gate)is PersistentCompactGate:
   a=self.body.owner._atlas._state;return (id(a),a.seal,a.epoch,len(self.body.owner._journal))
  return None
 def _inventory(self):
  body=self.body;body._source_ready();g=body.gate;self.m=g.issued.memory;self._issue=g.issued
  require(authority(body)==(self.authority,self.policy_sha),'changed explicit carrier authority')
  if type(body)is BodyInterface:
   m=self.m;require(type(m)is Memory and m.current() and m.content_current(),'actual current raw stock M required');slots={};pages={}
   for page in m.pages:
    psha=sha256(page.signal).hexdigest();pages[id(page)]=(page,psha)
    for s in page.slots:
     require(s.key not in slots and lookup(g.issued.root,s.key)==descriptor(s),'raw issued slot directory incomplete');slots[s.key]=(s,page)
   require(len(slots)==g.issued.count,'raw issued slot count mismatch')
   self.slots=MappingProxyType(slots);self._pages_index=MappingProxyType(pages);self._prov=None
  else:
   issue,prov,pages=sole_inventory(body);require(issue is self._issue and type(self.m)is CompactM,'invalid sole compact source issue')
   self._prov=prov;self._pages_index=pages;self.slots=MappingProxyType({k:(v.slot,v.page) for k,v in prov.items()})
 def _session(self):return {} if type(self.body)is BodyInterface else DecodeSession(self.body,self._issue,self._prov)
 def _pages(self,cache):return len(cache) if type(cache)is dict else len(cache.entries)
 def _record(self,p,cache):
  b=self.body;key=fullkey(b.owner,p);f=full(b.owner,key);e=f.evidence;raw=[]
  for event in b.owner._postings.get(p,{}):
   for sid in ids(b,event):
    pin,row=b.owner._active[sid];require(b.owner._atlas.current(b.owner._owner,pin),'stale raw source competitor')
    if row.present and p in tuple(b.owner._keys(row)):raw.append((row.right,_receipt(pin),row.group))
  raw=tuple(sorted(raw));sl=self.slots.get(key);slotproof=sl[0].proof if sl else None
  valid=e.status=='observed' and len(e.groups)>=2 and bool(e.pins) and f.paired.rows and not f.conflict_mask and all(x[0]==e.identity for x in raw)
  proof=sha((key,e.status,e.identity,e.pins,e.groups,e.events,raw,f.paired.rows,slotproof))
  if not valid:return Record(key,'unqualified',None,slotproof,proof,sha(f.paired.rows))
  require(sl is not None and Slot.from_facts(key,f)==sl[0],'source slot mismatch');s,page=sl
  if type(cache)is dict:
   if id(page) not in cache:
    recovered=page.unbind(self.m.seed);require(recovered is not None,'actual raw current page recovery failed');cache[id(page)]=recovered
   geom=cache[id(page)][key]
  else:geom=cache.get(key)
  require(_same_field(geom,f.paired),'actual carrier source paired field mismatch');descriptor_kind=key[3] in DESC.values()
  return Record(key,'qualified',e.identity,slotproof,proof,sha(f.paired.rows),f.paired if descriptor_kind else None,anchor_sign(s,self.access_width,self.m.seed) if descriptor_kind else None)
 def _finish(self):
  previous=(self.axes,self.banks,self.dims,self.A,self.O) if hasattr(self,'axes') else None
  b=self.body;actual={p for p,v in b.owner._postings.items() if v and relevant(p,self.tag)};require(set(self.records)==actual,'current source record roster omitted or extra')
  require(all(k[:-1] in self.records for k in self.slots if relevant(k[:-1],self.tag)),'issued carrier slot omitted')
  dims={f:{} for f in FACTORS};routes={};blocked=[]
  for p,r in sorted(self.records.items()):
   s=self.slots.get(r.key);require((s[0].proof if s else None)==r.slot_proof,'untouched source slot proof differs')
   if p[3] in DESC.values():
    f=next(k for k in FACTORS if DESC[k]==p[3]);dims[f][p[5]]=r
    if r.status!='qualified':blocked.append((f,p[5]))
   else:routes[p[1],p[3],p[5]]=r
  for c,p,o in routes:
   for f,v in zip(FACTORS,(c,p,o)):
    if v not in dims[f]:blocked.append((f,v))
  self.blocked=tuple(sorted(set(blocked)));self.axes=tuple(tuple(sorted(k for k,r in dims[f].items() if r.status=='qualified')) for f in FACTORS);require(all(self.axes),'empty factor descriptor roster')
  self.banks=tuple(tuple(dims[f][k] for k in axis) for f,axis in zip(FACTORS,self.axes));self.routes=MappingProxyType(routes);self.records=MappingProxyType(dict(self.records));self.shape=tuple(map(len,self.axes))
  reuse=tuple(previous is not None and axis==previous[0][i] and tuple(r.anchor for r in bank)==tuple(r.anchor for r in previous[1][i]) for i,(axis,bank) in enumerate(zip(self.axes,self.banks)))
  self.dims=tuple(previous[2][i] if reuse[i] else np.frombuffer(b''.join(r.anchor for r in bank),np.int8).reshape(len(bank),self.access_width) for i,bank in enumerate(self.banks))
  if reuse[0] and reuse[1]:self.A=previous[3]
  else:
   v=((self.dims[0][:,None,:]*self.dims[1][None,:,:]).reshape(-1,self.access_width)).astype(np.float64);self.A=np.frombuffer(v.tobytes(),'<f8').reshape(v.shape)
  if reuse[2]:self.O=previous[4]
  else:
   v=self.dims[2].astype(np.float64);self.O=np.frombuffer(v.tobytes(),'<f8').reshape(v.shape)
  self.numeric_reuse=dict(context=reuse[0],role=reuse[1],object=reuse[2],pair=reuse[0] and reuse[1],object_matrix=reuse[2])
  self.active=tuple(sorted((self.index(k),k) for k,r in self.routes.items() if r.status=='qualified' and all(v in axis for v,axis in zip(k,self.axes))))
  records=tuple(r.wire() for p,r in sorted(self.records.items()));self.source_roster_sha=sha(records)
  self.manifest=encode(dict(owner=b._namespace(),state=self.state,carrier_authority=self.authority,carrier_policy_sha=self.policy_sha,access_width=self.access_width,theta_sha=self.theta_sha,records=records,axes=self.axes,blocked=self.blocked,active=self.active,source_authority=False));self.manifest_sha=sha256(self.manifest).hexdigest()
  self._issued=(self.records,self.slots,self.routes,self.axes,self.banks,self.dims,self.A,self.O,self.active,self.manifest,self.weights,self.blocked,self.m);self._issued_state=self.state;self._manifest_sha=self.manifest_sha;self._slot_issue=(self._issue,self._prov,self._pages_index,self._atlas_pin)
 def prior_sealed(self):
  super().prior_sealed();require((self.authority,self.policy_sha,self.access_width)==self._authority_pin and self._issue is self._slot_issue[0] and self._prov is self._slot_issue[1] and self._pages_index is self._slot_issue[2] and self._atlas_pin==self._slot_issue[3],'changed previous carrier capability')
 def current(self):
  super().current();require(authority(self.body)==(self.authority,self.policy_sha) and self.body.gate.issued is self._issue and self.atlas_pin()==self._atlas_pin,'stale source carrier authority')
 def _advance(self):
  self.prior_sealed();state=self.body._state();require(state[1] is not None,'actual source committed memory pending');old_atlas=self._atlas_pin
  if self.authority in ('persistent-sole-compact','persistent-sole-flat'):
   t=self.body.gate.transition;require(t is not None and t.current() and (t.prior_state_id,t.prior_root,t.prior_epoch,t.prior_journal_len)==old_atlas,'missing sequential actual persistent transition')
   events=set();active=self.cursor.sources
   for op,raw in self.body.owner._journal[self.cursor.n:]:
    if op=='write':row=Observation.parse(raw,self.body.owner.parameters);events.add(_id(row.scope,row.event));sid=row.source
    else:sid=raw[0]
    if sid in active:events.add(active[sid][0])
   require(events<=set(t.events),'persistent transition source event closure missing')
  before,after,affected,n=self.cursor.advance();require(before==self.state and after==state,'stale carrier cursor')
  touched={p for p in self.body.gate.guard.tracker.touched['postings'] if relevant(p,self.tag)};require(touched<=affected,'committed direct closure missing')
  prior_slots=self.slots;prior_pages=self._pages_index;prior=self.records;self._inventory();actual={p for p,v in self.body.owner._postings.items() if v and relevant(p,self.tag)};require((set(prior)^actual)<=affected,'untracked source roster change')
  cache=self._session();records={};reused=refreshed=anchors=routes=0
  for p in sorted(actual):
   r=prior.get(p);key=fullkey(self.body.owner,p);old=prior_slots.get(key);new=self.slots.get(key);same_page=old is None and new is None
   if old is not None and new is not None:
    same_page=old[0]==new[0] and old[1] is new[1] and prior_pages.get(id(old[1]))==self._pages_index.get(id(new[1]))
   if p not in affected and r is not None and same_page:records[p]=r;reused+=1
   else:
    records[p]=self._record(p,cache);refreshed+=1
    if p[3] in DESC.values():anchors+=1
    else:routes+=1
  self.records=records;self.state=after;self._atlas_pin=self.atlas_pin();self._finish();self.current()
  return dict(before=before,after=after,affected=len(affected),refreshed=refreshed,reused=reused,refreshed_anchor=anchors,refreshed_route=routes,decoded_pages=self._pages(cache),numeric_reuse=self.numeric_reuse,journal_ops=n,authority=self.authority)
 def update(self,ops):
  self.current();change=self.body.write(ops)
  if change.status=='source_committed_memory_pending':return dict(status=change.status,reason=change.reason,source_epoch=change.source_epoch)
  require(change.status=='source_and_memory_current','carrier source issue failed');return self._advance()|dict(status=change.status,source_operations=change.operations)
 def follow(self):return self._advance()
 def resume(self,budget):
  require(type(self.body)is SoleSurface,'raw carrier no budget resume');change=self.body.resume(budget=budget);require(change.status=='source_and_memory_current','sole reissue failed');return self._advance()|dict(status=change.status,source_operations=change.operations)
 def resolve_route(self,k,cue):
  # Within this single call, exact current factual + numeric ReadFrame verified
  # once and returned as explicit observed evidence. No retained read cache.
  self.current();r=self.routes.get(k)
  if r is None:return None,'unobserved_product',None
  if r.status!='qualified':return None,'unqualified_product',None
  f=full(self.body.owner,r.key);packet=_probe(r.key).wire();rr=self.body.read(packet)
  require(type(rr)is ReadFrame and f.evidence.status=='observed' and sha(f.paired.rows)==r.field_sha and Slot.from_facts(r.key,f).proof==r.slot_proof and rr.factual['pins']==f.evidence.pins and rr.geometry['status']=='recovered' and rr.geometry['proof']==r.slot_proof and not rr.proposal_authority and not rr.execution_permitted and self.body.verify_read(rr,packet),'actual current public route read proof mismatch')
  if cue is not None:
   d,c,n=distance(cue,f.paired,.5)
   if d is None or c<.5 or d>CONTENT:return None,'content_mismatch',None
  self.current()
  return dict(key=r.key,pins=f.evidence.pins,slot_proof=r.slot_proof,field_sha=r.field_sha,target=f.evidence.identity,source_authority=False,execution_permitted=False),'candidate_only',rr
 def verify_route(self,k,cue):
  proof,status,_=self.resolve_route(k,cue);return proof,status
 def footprint(self):
  return dict(anchor_int8_B=sum(x.nbytes for x in self.dims),factor_pair_object_float_B=self.A.nbytes+self.O.nbytes,manifest_B=len(self.manifest),cursor_metadata_B=self.cursor.bytes(),active_index_B=len(encode(self.active)),full_complement_matrix_B=int(np.prod(self.shape))*self.access_width*8,active_only_matrix_B=len(self.active)*self.access_width*8,access_width=self.access_width,bootstrap_decoded_pages=self.bootstrap_pages,pages=len(self._pages_index))
