"""Explicit actual sole compact/persistent authority integration, no raw M."""
from types import MappingProxyType
from dataclasses import dataclass
from collections import Counter,defaultdict
from experiments.knowledge_core_unification.hkb.contract import Observation,encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.compact_batch import factor_decode
from experiments.knowledge_core_unification.purple_hkb_complete_issuance_jan01.complete import _same_field
from experiments.knowledge_core_unification.purple_hkb_delta_issuance_jan01.directory import lookup,descriptor,seal
from experiments.knowledge_core_unification.purple_compact_sole_jan01.carrier import CodecPolicy,page_valid
from experiments.knowledge_core_unification.purple_compact_sole_jan01.gate import CompactGate,CompactIssued
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from experiments.knowledge_core_unification.purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from snapshot_graph import GraphSnapshot,JournalCursor,FrozenProof,relevant,fullkey,SNAP,h,MAX_SNAP,size,reference,reconstruct
from terminal_delta import Provenance,CachePin,issue_cache_pin,can_reuse
from lineage import full
from factor import sha
from panel import PRED,ROLES,TERM,TR

class SoleSurface:
 def __init__(self,gate):
  require(type(gate) in (CompactGate,PersistentCompactGate),'explicit sole authority type');self.gate=gate;self.owner=gate.owner;self.type='persistent' if type(gate)is PersistentCompactGate else 'stock';self.policy=gate.policy
 def _source_ready(self):require(type(self.gate) in (CompactGate,PersistentCompactGate) and self.type==('persistent' if type(self.gate)is PersistentCompactGate else 'stock') and self.gate.owner is self.owner and self.gate.policy==self.policy and self.gate.guard.current(),'sole source unavailable')
 def _state(self):self._source_ready();return self.gate._state()
 def _namespace(self):return self.owner._owner.namespace
 def write(self,ops):return self.gate.write(ops)
 def resume(self,**kwargs):return self.gate.resume(**kwargs)
 def read(self,packet):return self.gate.read(packet)
 def verify_read(self,prior,packet):return self.gate.verify_read(prior,packet)

def make_surface(owner,seed,mode):
 require(mode in ('flat','compact','persistent'),'sole carrier mode');policy=CodecPolicy((TERM,),seed,representation='flat' if mode=='flat' else 'compact',locality='direct' if mode=='flat' else 'context',layout_budget=1<<24,column_cache_budget=1<<20,decision_cache_budget=1<<19)
 if mode=='persistent':PersistentAtlas.attach(owner);gate=PersistentCompactGate(owner,policy,50_000_000)
 else:gate=CompactGate(owner,policy,50_000_000)
 return SoleSurface(gate)

def event_ids(body,e):
 vals=body.gate.incidence.sources.get(e,())
 if body.type=='persistent':
  require(all(body.owner._active[p.source_id][0] is p and body.owner._atlas.current(body.owner._owner,p) for p in vals),'persistent event pin mismatch');return tuple(p.source_id for p in vals)
 require(type(body.gate)is CompactGate,'wrong stock source type');return tuple(vals)

def direct_roster(body,scope):
 body._source_ready();st=body._state();post=defaultdict(Counter);events=defaultdict(set)
 for pin,row in body.owner._active.values():
  require(body.owner._atlas.current(body.owner._owner,pin),'stale source receipt');e=_id(row.scope,row.event);events[e].add(row.source)
  if row.scope==scope and row.predicate in (*PRED,TERM):
   for p in body.owner._keys(row):post[p][e]+=1
 require(set(events)==set(body.gate.incidence.sources) and all(ids==set(event_ids(body,e)) for e,ids in events.items()),'incomplete independent event roster');actual={p:dict(v) for p,v in body.owner._postings.items() if v and p[0]==scope and p[3] in (*PRED,TERM)};require({p:dict(v) for p,v in post.items()}==actual,'incomplete direct source postings')
 if body.type=='stock':require(actual=={p:dict(v) for p,v in body.gate.incidence.postings.items() if v and p[0]==scope and p[3] in (*PRED,TERM)},'stock independent posting mismatch')
 require(body._state()==st,'source changed');return {p for p in post if relevant(p,scope)}

def raw_for(body,key):
 p=key[:-1];out=[]
 for e in body.owner._postings.get(p,{}):
  for sid in event_ids(body,e):
   pin,row=body.owner._active[sid];require(body.owner._atlas.current(body.owner._owner,pin),'stale raw event witness')
   if row.present and p in tuple(body.owner._keys(row)):out.append((row.right,_receipt(pin),row.event))
 return tuple(sorted(out))

def edge_record(body,key):
 f=full(body.owner,key);e=f.evidence;raw=raw_for(body,key);proof=dict(key=key,status=e.status,target=e.identity,pins=e.pins,events=e.events,groups=e.groups,raw=raw,paired_sha=sha(f.paired.rows));valid=e.status=='observed' and e.identity is not None and len(e.groups)>=2 and bool(e.pins)
 if valid and any(r[0]!=e.identity for r in raw):valid=False;proof['status']='unqualified_competitor'
 return e.identity if valid else None,FrozenProof(proof)

def terminal_full(body,key):
 f=full(body.owner,key);e=f.evidence;proof=dict(key=key,status=e.status,target=e.identity,pins=e.pins,events=e.events,groups=e.groups,paired_sha=sha(f.paired.rows));flat=f.paired if e.status=='observed' and f.paired.rows else None;geom=None;raw=raw_for(body,key)
 if flat is not None and any(r[0]!=e.identity for r in raw):proof['status']='unqualified_competitor';proof['raw']=raw;flat=None
 if flat is not None:
  read=body.read(_probe(key).wire());require(read.factual['pins']==e.pins and read.factual['status']==e.status and body.verify_read(read,_probe(key).wire()),'actual sole read proof mismatch');proof['geometry_status']=read.geometry['status'];proof['geometry_proof']=read.geometry['proof']
  if read.geometry['status']=='recovered':
   require(tuple(read.geometry['address'])==key,'current sole address');levels=dict(read.geometry['levels']);geom=Field(tuple((i,levels[i],tuple(w)) for i,w in read.geometry['relations']))
 return flat,geom,FrozenProof(proof)

def inventory(body):
 body._source_ready();st=body._state();g=body.gate;i=g.issued;require(type(i)is CompactIssued and i.current() and st==(i.epoch,i.generation,seal(i.root)),'stale/pending sole compact issue');slots={};pages={}
 for p in i.pages:
  pin=g._page_pins.get(id(p));require(pin is not None and pin[0] is p and pin[1]==p.seal and page_valid(p,g.owner,g.policy),'unqualified sole compact page');pages[id(p)]=(p,p.seal)
  for s in p.slots:require(s.key not in slots and lookup(i.root,s.key)==descriptor(s),'duplicate/stale sole slot');slots[s.key]=Provenance(p,p.seal,s)
 require(len(slots)==i.count and len(pages)==len(g._page_pins) and body._state()==st,'incomplete sole slot roster');return i,MappingProxyType(slots),MappingProxyType(pages)

class DecodeSession:
 def __init__(self,body,issue,slots):
  require(issue is body.gate.issued and issue.current(),'stale sole page decode');self.body=body;self.issue=issue;self.slots=slots;self.entries=MappingProxyType({});self._issued=(body,issue,slots,self.entries)
 def get(self,k):
  require(all(a is b for a,b in zip(self._issued,(self.body,self.issue,self.slots,self.entries))) and self.issue is self.body.gate.issued,'untrusted sole decode context');v=self.slots[k];pid=id(v.page)
  if pid not in self.entries:
   pin=self.body.gate._page_pins.get(pid);require(pin is not None and pin[0] is v.page and pin[1]==v.page_pin and page_valid(v.page,self.body.owner,self.body.policy),'unverified sole compact page');fields=factor_decode(v.page,None);require(fields is not None and set(fields)=={s.key for s in v.page.slots},'unrecoverable sole compact page');entries=dict(self.entries);entries[pid]=(v.page,v.page_pin,MappingProxyType(dict(fields)));self.entries=MappingProxyType(entries);self._issued=(self.body,self.issue,self.slots,self.entries)
  p,pin,fs=self.entries[pid];require(p is v.page and pin==v.page_pin,'foreign sole decoded page');return fs[k]

def terminal_batch(body,key,session):
 require(type(session)is DecodeSession and session.body is body and session.issue is body.gate.issued,'untrusted sole decode session');f=full(body.owner,key);e=f.evidence;proof=dict(key=key,status=e.status,target=e.identity,pins=e.pins,events=e.events,groups=e.groups,paired_sha=sha(f.paired.rows));flat=f.paired if e.status=='observed' and f.paired.rows else None;geom=None;raw=raw_for(body,key)
 if flat is not None and any(r[0]!=e.identity for r in raw):proof['status']='unqualified_competitor';proof['raw']=raw;flat=None
 if flat is not None:
  v=session.slots.get(key);require(v is not None and Slot.from_facts(key,f)==v.slot and lookup(session.issue.root,key)==descriptor(v.slot),'incomplete sole source slot');geom=session.get(key);require(_same_field(geom,flat),'sole decoded field mismatch');proof['geometry_status']='recovered';proof['geometry_proof']=v.slot.proof
 return flat,geom,FrozenProof(proof)

class SoleIndex:
 """Independent exact no-cache-ish full current direct source roster per phase."""
 def __init__(self,body,scope):self.body=body;self.owner=body.owner;self.scope=scope;self.state=body._state();require(self.state[1] is not None,'pending sole source memory');self.roster=direct_roster(body,scope);self.edges={};self.terminals={};self.current()
 def current(self):require(self.body._state()==self.state,'stale sole source graph')
 def edge(self,ctx,node,pred):
  self.current();k=(self.scope,ctx,7,pred,ROLES[0],node,ROLES[1]);
  if k not in self.edges:self.edges[k]=edge_record(self.body,k)
  return self.edges[k]
 def terminal(self,ctx,node):
  self.current();k=(self.scope,ctx,7,TERM,TR[0],node,TR[1]);
  if k not in self.terminals:self.terminals[k]=terminal_full(self.body,k)
  return self.terminals[k]

class SoleSnapshot(GraphSnapshot):
 def __init__(self,body,scope,delta=True,group_full=False):
  self.body=body;self.owner=body.owner;self.scope=scope;body._source_ready();self.state=body._state();require(self.state[1] is not None,'pending sole source memory');self.delta=delta;self.group_full=group_full;self.roster=direct_roster(body,scope);self.edges={};self.terminals={};self.absent=MappingProxyType({});self._issued_absent=self.absent;self.reads=0;self.terminal_reads=0;self._session=False;self.cursor=JournalCursor(body,scope);self._atlas_pin=self.atlas_pin();self._set_inventory(inventory(body));session=DecodeSession(body,self._slot_issue[0],self.slot_index)
  for p in sorted(self.roster):
   k=fullkey(p)
   if p[3]==TERM:self.terminals[k]=terminal_batch(body,k,session) if delta or group_full else terminal_full(body,k);self.terminal_reads+=1
   else:self.edges[k]=edge_record(body,k);self.reads+=1
  self.bootstrap_decoded_pages=len(session.entries);self._seal();self._pin_cache();self.current()
 def atlas_pin(self):
  if self.body.type=='persistent':a=self.owner._atlas._state;return (id(a),a.seal,a.epoch,len(self.owner._journal))
  return None
 def _set_inventory(self,inv):
  i,slots,pages=inv;self.slot_index=slots;self.page_index=pages;self._slot_issue=(i,slots,pages)
 def _pin_cache(self):self.cache_pins=MappingProxyType({k:p for k,v in self.terminals.items() if (p:=issue_cache_pin(k,v,self.slot_index.get(k))) is not None});self._issued_cache=self.cache_pins
 def _seal(self):
  # Explicit separate carrier authority type and policy generation wire pins.
  self.roster=frozenset(self.roster);self.edges=MappingProxyType(dict(self.edges));self.terminals=MappingProxyType(dict(self.terminals));self._issued=(self.roster,self.edges,self.terminals,self.state);proofs=[(k,v[-1]) for k,v in sorted({**self.edges,**self.terminals}.items())];self.proofs=tuple(v for k,v in proofs);self.refs=MappingProxyType({k:i for i,(k,v) in enumerate(proofs)});self.proof_snapshot=encode(dict(version=SNAP,owner=self.body._namespace(),state=self.state,scope=self.scope,carrier_authority=self.body.type+'-sole-'+self.body.policy.representation,carrier_policy_sha=sha(self.body.policy.wire()),proofs=self.proofs,source_authority=False,execution_permitted=False));require(len(self.proof_snapshot)<=MAX_SNAP,'sole source snapshot budget');self.snapshot_sha=h(self.proof_snapshot);self._issued_proofs=(self.proofs,self.refs,self.proof_snapshot,self.snapshot_sha)
 def current(self):
  super().current();require(self._slot_issue[0] is self.body.gate.issued and self.slot_index is self._slot_issue[1] and self.page_index is self._slot_issue[2] and self.cache_pins is self._issued_cache and self.atlas_pin()==self._atlas_pin,'stale sole issued provenance')
 def edge(self,ctx,node,pred):
  if not self._session:self.current()
  k=(self.scope,ctx,7,pred,ROLES[0],node,ROLES[1]);x=self.edges.get(k)
  if x is None:
   require(k[:-1] not in self.roster,'omitted active sole edge')
   if k not in self.absent:a=dict(self.absent);a[k]=edge_record(self.body,k);self.absent=MappingProxyType(a);self._issued_absent=self.absent;self.reads+=1
   x=self.absent[k]
  return x
 def terminal(self,ctx,node):
  if not self._session:self.current()
  k=(self.scope,ctx,7,TERM,TR[0],node,TR[1]);x=self.terminals.get(k)
  if x is None:
   require(k[:-1] not in self.roster,'omitted active sole terminal')
   if k not in self.absent:a=dict(self.absent);a[k]=terminal_full(self.body,k);self.absent=MappingProxyType(a);self._issued_absent=self.absent;self.terminal_reads+=1
   x=self.absent[k]
  return x
 def _next_inventory(self,before,after):
  g=self.body.gate;i=g.issued;require(i.current() and after==(i.epoch,i.generation,seal(i.root)),'stale sole issuance')
  if before[1:]==after[1:] and len(i.pages)==len(self.page_index)==len(g._page_pins) and i.count==len(self.slot_index):
   ok=True;seen=set()
   for p in i.pages:
    old=self.page_index.get(id(p));actual=g._page_pins.get(id(p));ok &= id(p) not in seen and old is not None and actual is not None and old[0] is p and actual[0] is p and old[1]==actual[1]==p.seal;seen.add(id(p))
   if ok:return (i,self.slot_index,self.page_index),True
  return inventory(self.body),False
 def _advance(self):
  require(not self._session and self.state==self._issued[3] and self.roster is self._issued[0] and self.edges is self._issued[1] and self.terminals is self._issued[2] and self.proofs is self._issued_proofs[0] and self.refs is self._issued_proofs[1] and self.proof_snapshot is self._issued_proofs[2] and self.snapshot_sha==self._issued_proofs[3] and self.absent is self._issued_absent and self.cache_pins is self._issued_cache and self.slot_index is self._slot_issue[1],'untrusted previous sole snapshot');state=self.body._state();require(state[1] is not None,'source committed memory pending');old_atlas=self._atlas_pin
  if self.body.type=='persistent':
   t=self.body.gate.transition;require(t is not None and t.current() and (t.prior_state_id,t.prior_root,t.prior_epoch,t.prior_journal_len)==old_atlas,'missing sequential actual persistent transition');events=set();active=self.cursor.sources
   for op,raw in self.owner._journal[self.cursor.cursor:]:
    if op=='write':row=Observation.parse(raw,self.owner.parameters);events.add(_id(row.scope,row.event));sid=row.source
    else:sid=raw[0]
    if sid in active:events.add(active[sid][0])
   require(events<=set(t.events),'persistent transition event closure missing')
  before,after,affected,n=self.cursor.advance();require(before==self.state and after==state,'stale sole cursor');touched={p for p in self.body.gate.guard.tracker.touched['postings'] if relevant(p,self.scope)};require(touched<=affected,'committed direct closure missing');out=self._refresh(before,after,affected);return out|dict(journal_ops=n,authority=self.body.type)
 def _refresh(self,before,after,affected):
  inv,fast=self._next_inventory(before,after);issue,slots,pages=inv;roster=set(self.roster);edges=dict(self.edges);terms=dict(self.terminals);absent=dict(self.absent);pins=dict(self.cache_pins);geom=before[1:]!=after[1:];rebind=geom or not fast;refresh_e=refresh_t=reuse=0;session=DecodeSession(self.body,issue,slots)
  def current_terminal(k):return terminal_batch(self.body,k,session) if self.delta or self.group_full else terminal_full(self.body,k)
  for p in sorted(affected):
   k=fullkey(p);absent.pop(k,None)
   if self.owner._postings.get(p):
    roster.add(p)
    if p[3]==TERM:
     if not rebind:
      terms[k]=current_terminal(k);refresh_t+=1;pnew=issue_cache_pin(k,terms[k],slots.get(k));pins.pop(k,None)
      if pnew is not None:pins[k]=pnew
    else:edges[k]=edge_record(self.body,k);refresh_e+=1
   else:roster.discard(p);edges.pop(k,None);terms.pop(k,None);pins.pop(k,None)
  if rebind:
   updated={};newpins={}
   for p in sorted(roster):
    if p[3]!=TERM:continue
    k=fullkey(p);prior=terms.get(k)
    if self.delta and can_reuse(k,prior,self.slot_index.get(k),slots.get(k),affected,self.cache_pins.get(k)):updated[k]=prior;newpins[k]=self.cache_pins[k];reuse+=1
    else:
     updated[k]=current_terminal(k);refresh_t+=1;pnew=issue_cache_pin(k,updated[k],slots.get(k))
     if pnew is not None:newpins[k]=pnew
   terms=updated;pins=newpins
   for k in list(absent):
    if k[3]==TERM:del absent[k]
  reused_pages=sum(pid in self.page_index and self.page_index[pid][0] is p and self.page_index[pid][1]==pin for pid,(p,pin) in pages.items());self.reads+=refresh_e;self.terminal_reads+=refresh_t;self.roster=roster;self.edges=edges;self.terminals=terms;self.absent=MappingProxyType(absent);self._issued_absent=self.absent;self.state=after;self._atlas_pin=self.atlas_pin();self._set_inventory(inv);self._seal();self.cache_pins=MappingProxyType(pins);self._issued_cache=self.cache_pins;self.current();return dict(before=before,after=after,affected=len(affected),refresh_edges=refresh_e,refresh_terminals=refresh_t,reused_terminals=reuse,geometry_changed=geom,decoded_pages=len(session.entries),page_count=len(pages),reused_pages=reused_pages,fast_same_inventory=fast)
 def update(self,ops):
  self.current();change=self.body.write(ops)
  if change.status=='source_committed_memory_pending':return dict(status=change.status,reason=change.reason,source_epoch=change.source_epoch)
  require(change.status=='source_and_memory_current','source issue failed');return self._advance()|dict(status=change.status,source_operations=change.operations)
 def follow_current(self):return self._advance()
 def resume(self,budget):
  change=self.body.resume(budget=budget);require(change.status=='source_and_memory_current','sole reissue failed');return self._advance()|dict(status=change.status,source_operations=change.operations)
 def memory(self):return super().memory()|dict(allocated=self.body.gate.allocation(),slot_provenance_entries=len(self.slot_index),cache_pin_entries=len(self.cache_pins),bootstrap_decoded_pages=self.bootstrap_decoded_pages,provenance_python_estimate_bytes=size((tuple((k,id(p.page),p.page_pin,p.slot.key,p.slot.mask,p.slot.proof) for k,p in self.slot_index.items()),tuple((i,pin) for i,(p,pin) in self.page_index.items()),self.cache_pins)),carrier=self.body.type+'-sole-'+self.body.policy.representation)
