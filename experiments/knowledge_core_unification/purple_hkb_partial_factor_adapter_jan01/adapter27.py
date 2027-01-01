"""Actual source-complete sparse product roster; detached anchor factors."""
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict,Counter
from hashlib import sha256
import sys
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import Observation,encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import Memory,Slot,_probe,basis
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.purple_hkb_complete_issuance_jan01.complete import _same_field
from experiments.knowledge_core_unification.purple_hkb_delta_issuance_jan01.directory import lookup,descriptor,seal
from lineage import full,mutation
from factor import sha,metric
from fixture27 import FACTORS,DESC,DROLES,PRED,ROLES,dkey,target_key
FLOOR=.35;MARGIN=.08;MARKER_MAX=.16;COVER=.25;CONTENT=.05
def relevant(p,tag):
 return p[0]==tag and ((p[3] in DESC.values() and p[1:3]==('registry',0) and p[4]==DROLES[0]) or (p[3] in PRED and p[2]==0 and p[4]==ROLES[p[3]][0]))
def fullkey(owner,p):return p+(owner.roles[p[3]][1],)
def anchor_sign(slot,width,seed):
 i=slot.indices()[0];a=np.rint(slot.columns(width,seed)[:,0]/basis(width)[:,3*i]).astype(np.int8);require(np.isin(a,(-1,1)).all(),'actual anchor sign invalid');return a.tobytes()
def source_roster(body,tag):
 body._source_ready();st=body._state();raw=defaultdict(Counter)
 for pin,row in body.owner._active.values():
  require(body.owner._atlas.current(body.owner._owner,pin),'stale source receipt')
  for p in body.owner._keys(row):raw[p][_id(row.scope,row.event)]+=1
 require({p:dict(v) for p,v in raw.items()}=={p:dict(v) for p,v in body.gate.incidence.postings.items()},'complete source posting mismatch')
 require(body._state()==st,'source changed');return {p for p in raw if relevant(p,tag)}
def meta(row,owner,tag):return (_id(row.scope,row.event),tuple(p for p in owner._keys(row) if relevant(p,tag)),row.revision)
class Cursor:
 """Independent append-only current source closure metadata, no raw fields."""
 def __init__(self,body,tag):
  self.body=body;self.tag=tag;self.state=body._state();self.n=len(body.owner._journal);self.sources={sid:meta(row,body.owner,tag) for sid,(pin,row) in body.owner._active.items()};self.events=defaultdict(Counter)
  for e,ps,rev in self.sources.values():self.events[e].update(ps)
  self.seal()
 def seal(self):
  self.sources=MappingProxyType(dict(self.sources));self.events=MappingProxyType({e:MappingProxyType(dict(v)) for e,v in self.events.items() if v});self._issued=(self.sources,self.events,self.state,self.n)
 def advance(self):
  require(self.sources is self._issued[0] and self.events is self._issued[1] and self.state==self._issued[2] and self.n==self._issued[3],'untrusted previous source cursor')
  b=self.body;b._source_ready();after=b._state();suffix=b.owner._journal[self.n:];require(after[0]-self.state[0]==len(suffix) and len(b.owner._journal)==b.gate.guard.journal_len,'noncontiguous source journal')
  src=dict(self.sources);events={k:Counter(v) for k,v in self.events.items()};affected=set();touched=set()
  def remove(sid):
   e,ps,rev=src[sid];c=events.setdefault(e,Counter());affected.update(c);affected.update(ps)
   for p in ps:c[p]-=1;require(c[p]>=0,'source incidence underflow')
   for p in list(c):
    if not c[p]:del c[p]
   del src[sid]
  for op,raw in suffix:
   if op=='write':
    row=Observation.parse(raw,b.owner.parameters);sid=row.source;touched.add(sid)
    if sid in src:remove(sid)
    z=meta(row,b.owner,self.tag);src[sid]=z;e,ps,rev=z;c=events.setdefault(e,Counter());affected.update(c);c.update(ps);affected.update(c)
   elif op=='revoke':
    sid=raw[0];touched.add(sid);require(sid in src and src[sid][2]==raw[1],'unqualified source revoke');remove(sid)
   else:raise ValueError('unknown source journal op')
  require(len(src)==len(b.owner._active),'source active count mismatch')
  for sid in touched:
   live=b.owner._active.get(sid);require((live is None)==(sid not in src),'source cursor active mismatch')
   if live is not None:require(src[sid]==meta(live[1],b.owner,self.tag) and b.owner._atlas.current(b.owner._owner,live[0]),'source cursor pin mismatch')
  require(b._state()==after,'source changed during cursor');prior=self.state;self.state=after;self.n+=len(suffix);self.sources=src;self.events=events;self.seal();return prior,after,affected,len(suffix)
 def bytes(self):return sum(len(encode((k,v))) for k,v in self.sources.items())+sum(len(encode((k,sorted(v.items())))) for k,v in self.events.items())
@dataclass(frozen=True)
class Record:
 key:tuple
 status:str
 target:str|None
 slot_proof:str|None
 proof_sha:str
 field_sha:str
 field:object=None
 anchor:bytes|None=None
 def wire(self):return (self.key,self.status,self.target,self.slot_proof,self.proof_sha,self.field_sha,self.field.rows if self.field is not None else None,sha256(self.anchor).hexdigest() if self.anchor is not None else None)

class Adapter:
 def __init__(self,w,theta):
  self.w=w;self.body=w['body'];self.tag=w['tag'];self.theta=theta;self.theta_sha=sha(theta);self._theta_pin=self.theta_sha;self.weights=MappingProxyType(dict(theta['factor_weights']));self.state=self.body._state();require(self.state[1] is not None,'source memory pending');self.cursor=Cursor(self.body,self.tag);self._inventory();roster=source_roster(self.body,self.tag);self.records={};cache={}
  for p in sorted(roster):self.records[p]=self._record(p,cache)
  self.bootstrap_pages=len(cache);self._finish();self.current()
 def _inventory(self):
  b=self.body;b._source_ready();m=b.gate.issued.memory;require(type(m)is Memory and m.current() and m.content_current(),'stock HKB memory not current');slots={}
  for page in m.pages:
   for s in page.slots:
    require(s.key not in slots and lookup(b.gate.issued.root,s.key)==descriptor(s),'incomplete stock issued slot directory');slots[s.key]=(s,page)
  require(len(slots)==b.gate.issued.count,'issued slot count mismatch')
  self.m=m;self.slots=MappingProxyType(slots)
 def _record(self,p,cache):
  b=self.body;key=fullkey(b.owner,p);f=full(b.owner,key);e=f.evidence;raw=[]
  for event in b.gate.incidence.postings.get(p,{}):
   for sid in b.gate.incidence.sources.get(event,()):
    pin,row=b.owner._active[sid];require(b.owner._atlas.current(b.owner._owner,pin),'stale raw source competitor')
    if row.present and p in tuple(b.owner._keys(row)):raw.append((row.right,_receipt(pin),row.group))
  raw=tuple(sorted(raw));sl=self.slots.get(key);slotproof=sl[0].proof if sl else None
  valid=e.status=='observed' and len(e.groups)>=2 and bool(e.pins) and f.paired.rows and not f.conflict_mask and all(x[0]==e.identity for x in raw)
  proof=sha((key,e.status,e.identity,e.pins,e.groups,e.events,raw,f.paired.rows,slotproof))
  if not valid:return Record(key,'unqualified',None,slotproof,proof,sha(f.paired.rows))
  require(sl is not None and Slot.from_facts(key,f)==sl[0],'source slot mismatch');s,page=sl
  if id(page) not in cache:
   recovered=page.unbind(self.m.seed);require(recovered is not None,'actual source page recovery failed');cache[id(page)]=recovered
  require(_same_field(cache[id(page)][key],f.paired),'actual source field mismatch')
  descriptor_kind=key[3] in DESC.values()
  return Record(key,'qualified',e.identity,slotproof,proof,sha(f.paired.rows),f.paired if descriptor_kind else None,anchor_sign(s,self.m.width,self.m.seed) if descriptor_kind else None)
 def _finish(self):
  previous=(self.axes,self.banks,self.dims,self.A,self.O) if hasattr(self,'axes') else None
  b=self.body;actual={p for p,v in b.gate.incidence.postings.items() if v and relevant(p,self.tag)};require(set(self.records)==actual,'current source record roster omitted or extra')
  require(all(k[:-1] in self.records for k in self.slots if relevant(k[:-1],self.tag)),'issued slot omitted from source roster')
  dims={f:{} for f in FACTORS};routes={};blocked=[]
  for p,r in sorted(self.records.items()):
   s=self.slots.get(r.key);require((s[0].proof if s else None)==r.slot_proof,'untouched source slot proof changed')
   if p[3] in DESC.values():
    f=next(k for k in FACTORS if DESC[k]==p[3]);dims[f][p[5]]=r
    if r.status!='qualified':blocked.append((f,p[5]))
   else:routes[p[1],p[3],p[5]]=r
  for c,p,o in routes:
   for f,v in zip(FACTORS,(c,p,o)):
    if v not in dims[f]:blocked.append((f,v))
  self.blocked=tuple(sorted(set(blocked)));self.axes=tuple(tuple(sorted(k for k,r in dims[f].items() if r.status=='qualified')) for f in FACTORS);require(all(self.axes),'empty factor descriptor roster')
  self.banks=tuple(tuple(dims[f][k] for k in axis) for f,axis in zip(FACTORS,self.axes));self.routes=MappingProxyType(routes);self.records=MappingProxyType(dict(self.records));self.shape=tuple(map(len,self.axes))
  # Reuse only exact currently verified anchor signs, never old marker-field or
  # receipt authority. Every codeword is a pure address function; new descriptor
  # source proof/marker values remain in the newly issued banks even if signs equal.
  reuse=tuple(previous is not None and axis==previous[0][i] and tuple(r.anchor for r in bank)==tuple(r.anchor for r in previous[1][i]) for i,(axis,bank) in enumerate(zip(self.axes,self.banks)))
  self.dims=tuple(previous[2][i] if reuse[i] else np.frombuffer(b''.join(r.anchor for r in bank),np.int8).reshape(len(bank),self.m.width) for i,bank in enumerate(self.banks))
  if reuse[0] and reuse[1]:self.A=previous[3]
  else:
   v=((self.dims[0][:,None,:]*self.dims[1][None,:,:]).reshape(-1,self.m.width)).astype(np.float64);self.A=np.frombuffer(v.tobytes(),'<f8').reshape(v.shape)
  if reuse[2]:self.O=previous[4]
  else:
   v=self.dims[2].astype(np.float64);self.O=np.frombuffer(v.tobytes(),'<f8').reshape(v.shape)
  self.numeric_reuse=dict(context=reuse[0],role=reuse[1],object=reuse[2],pair=reuse[0] and reuse[1],object_matrix=reuse[2])
  self.active=tuple(sorted((self.index(k),k) for k,r in self.routes.items() if r.status=='qualified' and all(v in axis for v,axis in zip(k,self.axes))))
  self.manifest=encode(dict(owner=b._namespace(),state=self.state,theta_sha=self.theta_sha,records=[r.wire() for p,r in sorted(self.records.items())],axes=self.axes,blocked=self.blocked,active=self.active,source_authority=False));self.manifest_sha=sha256(self.manifest).hexdigest();self._issued=(self.records,self.slots,self.routes,self.axes,self.banks,self.dims,self.A,self.O,self.active,self.manifest,self.weights,self.blocked,self.m);self._issued_state=self.state;self._manifest_sha=self.manifest_sha
 def prior_sealed(self):
  require(self.cursor.state==self.state==self._issued_state and self.shape==tuple(map(len,self.axes)) and self.manifest_sha==self._manifest_sha==sha256(self.manifest).hexdigest() and sha(self.theta)==self.theta_sha==self._theta_pin and all(a is b for a,b in zip(self._issued,(self.records,self.slots,self.routes,self.axes,self.banks,self.dims,self.A,self.O,self.active,self.manifest,self.weights,self.blocked,self.m))),'changed previous factor access capability')
 def current(self):
  self.prior_sealed();self.body._source_ready();require(self.body._state()==self.state and self.cursor.n==len(self.body.owner._journal) and self.body.gate.issued.memory is self.m,'stale factor access capability')
 def index(self,k):
  return int(np.ravel_multi_index(tuple(axis.index(v) for axis,v in zip(self.axes,k)),self.shape))
 def tuple(self,i):return tuple(ax[int(j)] for ax,j in zip(self.axes,np.unravel_index(i,self.shape)))
 def refresh(self,prior,after,affected):
  require(self.state==prior,'prior source state mismatch');self._inventory();records=dict(self.records);cache={};anchors=routes=0
  for p in sorted(affected):
   if not relevant(p,self.tag):continue
   if p[3] in DESC.values():anchors+=1
   else:routes+=1
   if self.body.gate.incidence.postings.get(p):records[p]=self._record(p,cache)
   else:records.pop(p,None)
  self.records=records;self.state=after;self._finish();self.current();return dict(affected_anchors=anchors,affected_routes=routes,decoded_pages=len(cache),before=prior,after=after,numeric_reuse=self.numeric_reuse)
 def update(self,ops):
  self.current();prior,after,ch,closure=mutation(self.body,ops);a,b,actual,n=self.cursor.advance();require(a==prior and b==after and actual=={p for p in closure if relevant(p,self.tag)},'independent source mutation closure mismatch');return self.refresh(a,b,actual)|dict(journal_ops=n)
 def follow(self):
  self.prior_sealed();a,b,actual,n=self.cursor.advance();return self.refresh(a,b,actual)|dict(journal_ops=n)
 def verify_route(self,k,cue):
  self.current();r=self.routes.get(k)
  if r is None:return None,'unobserved_product'
  if r.status!='qualified':return None,'unqualified_product'
  f=full(self.body.owner,r.key);rr=self.body.read(_probe(r.key).wire());require(f.evidence.status=='observed' and sha(f.paired.rows)==r.field_sha and Slot.from_facts(r.key,f).proof==r.slot_proof and rr.factual['pins']==f.evidence.pins and rr.geometry['status']=='recovered' and self.body.verify_read(rr,_probe(r.key).wire()),'actual current stock route proof mismatch')
  if cue is not None:
   d,c,n=distance(cue,f.paired,.5)
   if d is None or c<.5 or d>CONTENT:return None,'content_mismatch'
  return dict(key=r.key,pins=f.evidence.pins,slot_proof=r.slot_proof,field_sha=r.field_sha,target=f.evidence.identity,source_authority=False,execution_permitted=False),'candidate_only'
 def footprint(self):
  return dict(anchor_int8_B=sum(x.nbytes for x in self.dims),factor_pair_object_float_B=self.A.nbytes+self.O.nbytes,manifest_B=len(self.manifest),cursor_metadata_B=self.cursor.bytes(),active_index_B=len(encode(self.active)),full_complement_matrix_B=int(np.prod(self.shape))*self.m.width*8,active_only_matrix_B=len(self.active)*self.m.width*8)
