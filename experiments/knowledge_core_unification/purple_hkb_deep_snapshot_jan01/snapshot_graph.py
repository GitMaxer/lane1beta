"""Current local verified graph proof snapshot and exact DP reference transport."""
from types import MappingProxyType
from hashlib import sha256
from collections import Counter,defaultdict
from collections.abc import Mapping
from dataclasses import is_dataclass
import sys
from experiments.knowledge_core_unification.hkb.contract import Observation,encode,decode,require
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.lattice import Field
from lineage import full,mutation
from deep import Index,graph,dp,wire,MAX_WIRE
from panel import PRED,ROLES,TERM,TR
from factor import sha
SNAP='purple.deep-source-snapshot.v1';REF='purple.deep-path-ref.v1';MAX_SNAP=8<<20;MAX_REF=2<<20

class FrozenProof(dict):
 def _deny(self,*a,**k):raise TypeError('immutable issued source proof')
 __setitem__=__delitem__=clear=pop=popitem=setdefault=update=__ior__=_deny

def h(raw):return sha256(raw).hexdigest()

def size(o,seen=None):
 if seen is None:seen=set()
 if id(o) in seen:return 0
 seen.add(id(o));n=sys.getsizeof(o)
 if isinstance(o,Mapping):return n+(sys.getsizeof(dict(o)) if isinstance(o,MappingProxyType) else 0)+sum(size(k,seen)+size(v,seen) for k,v in o.items())
 if isinstance(o,(tuple,list,set,frozenset)):return n+sum(size(v,seen) for v in o)
 if is_dataclass(o):return n+size(vars(o),seen)
 return n
def relevant(p,scope):return p[0]==scope and p[3] in (*PRED,TERM) and p[4]==(TR[0] if p[3]==TERM else ROLES[0])
def fullkey(p):return p+(TR[1] if p[3]==TERM else ROLES[1],)

def raw_for(body,key):
 p=key[:-1];g=body.gate;out=[]
 for e in g.incidence.postings.get(p,{}):
  for sid in g.incidence.sources.get(e,()):
   pin,row=body.owner._active[sid];require(body.owner._atlas.current(body.owner._owner,pin),'stale event witness')
   if row.present and p in tuple(body.owner._keys(row)):out.append((row.right,_receipt(pin),row.event))
 return tuple(sorted(out))

def edge_record(body,key):
 f=full(body.owner,key);e=f.evidence;raw=raw_for(body,key);proof=dict(key=key,status=e.status,target=e.identity,pins=e.pins,events=e.events,groups=e.groups,raw=raw,paired_sha=sha(f.paired.rows));valid=e.status=='observed' and e.identity is not None and len(e.groups)>=2 and bool(e.pins)
 if valid and any(r[0]!=e.identity for r in raw):valid=False;proof['status']='unqualified_competitor'
 return e.identity if valid else None,FrozenProof(proof)

def terminal_record(body,key):
 f=full(body.owner,key);e=f.evidence;proof=dict(key=key,status=e.status,target=e.identity,pins=e.pins,events=e.events,groups=e.groups,paired_sha=sha(f.paired.rows));flat=f.paired if e.status=='observed' and f.paired.rows else None;geom=None;raw=raw_for(body,key)
 if flat is not None and any(r[0]!=e.identity for r in raw):proof['status']='unqualified_competitor';proof['raw']=raw;flat=None
 if flat is not None:
  read=body.read(_probe(key).wire());require(read.factual['pins']==e.pins and read.factual['status']==e.status and body.verify_read(read,_probe(key).wire()),'terminal source proof mismatch');proof['geometry_status']=read.geometry['status'];proof['geometry_proof']=read.geometry['proof']
  if read.geometry['status']=='recovered':
   require(tuple(read.geometry['address'])==key,'terminal geometry address');levels=dict(read.geometry['levels']);geom=Field(tuple((i,levels[i],tuple(w)) for i,w in read.geometry['relations']))
 return flat,geom,FrozenProof(proof)

def direct_roster(body,scope):
 post=defaultdict(Counter)
 for pin,row in body.owner._active.values():
  require(body.owner._atlas.current(body.owner._owner,pin),'stale active source receipt')
  if row.scope!=scope or row.predicate not in (*PRED,TERM):continue
  for p in body.owner._keys(row):post[p][_id(row.scope,row.event)]+=1
 expected={p:dict(v) for p,v in body.gate.incidence.postings.items() if v and p[0]==scope and p[3] in (*PRED,TERM)};require({p:dict(v) for p,v in post.items()}==expected,'incomplete direct active roster');return {p for p in post if relevant(p,scope)}

def meta(row,owner,scope):
 return (_id(row.scope,row.event),tuple(p for p in owner._keys(row) if relevant(p,scope)),row.revision)

class JournalCursor:
 """Minimal source/event incidence metadata, no raw source field copies.
 Follows committed trusted Gate journal suffix independently of sender delta.
 """
 def __init__(self,body,scope):
  body._source_ready();self.body=body;self.scope=scope;self.state=body._state();self.cursor=len(body.owner._journal);self.sources={sid:meta(row,body.owner,scope) for sid,(pin,row) in body.owner._active.items()};self.events=defaultdict(Counter)
  for e,ps,rev in self.sources.values():self.events[e].update(ps)
  self._seal()
 def _seal(self):
  self.sources=MappingProxyType(dict(self.sources));self.events=MappingProxyType({e:v if isinstance(v,MappingProxyType) else MappingProxyType(dict(v)) for e,v in self.events.items() if v});self._issued=(self.sources,self.events,self.state,self.cursor)
 def advance(self):
  require(self.sources is self._issued[0] and self.events is self._issued[1] and self.state==self._issued[2] and self.cursor==self._issued[3],'changed journal cursor');b=self.body;b._source_ready();after=b._state();suffix=b.owner._journal[self.cursor:];require(after[0]-self.state[0]==len(suffix) and len(b.owner._journal)==b.gate.guard.journal_len,'noncontiguous journal epoch');sources=dict(self.sources);events=dict(self.events);staged={};affected=set();touched=set()
  def touch(e):
   if e not in staged:staged[e]=Counter(events.get(e,{}))
   affected.update(staged[e]);return staged[e]
  def remove(sid):
   e,ps,rev=sources[sid];c=touch(e)
   for p in ps:c[p]-=1;require(c[p]>=0,'journal incidence underflow');
   for p in list(c):
    if c[p]==0:del c[p]
   affected.update(ps);del sources[sid]
  for op,raw in suffix:
   if op=='write':
    row=Observation.parse(raw,b.owner.parameters);sid=row.source;touched.add(sid)
    if sid in sources:remove(sid)
    m=meta(row,b.owner,self.scope);sources[sid]=m;e,ps,rev=m;c=touch(e);c.update(ps);affected.update(c)
   elif op=='revoke':
    sid=raw[0];touched.add(sid);require(sid in sources and sources[sid][2]==raw[1],'stale journal revoke');remove(sid)
   else:raise ValueError('unknown journal op')
  for e,c in staged.items():
   affected.update(c)
   if c:events[e]=MappingProxyType(dict(c))
   else:events.pop(e,None)
  require(len(sources)==len(b.owner._active),'journal active source count mismatch')
  for sid in touched:
   current=b.owner._active.get(sid);require((current is None)==(sid not in sources),'journal active source mismatch')
   if current is not None:require(sources[sid]==meta(current[1],b.owner,self.scope) and b.owner._atlas.current(b.owner._owner,current[0]),'journal source metadata mismatch')
  require(b._state()==after,'source changed during journal advance');before=self.state;self.sources=sources;self.events=events;self.state=after;self.cursor+=len(suffix);self._seal();return before,after,affected,len(suffix)

class GraphSnapshot:
 def __init__(self,body,scope):
  self.body=body;self.owner=body.owner;self.scope=scope;body._source_ready();self.state=body._state();require(self.state[1] is not None,'source memory pending');self.roster=direct_roster(body,scope);self.edges={};self.terminals={};self.absent=MappingProxyType({});self._issued_absent=self.absent;self.reads=0;self.terminal_reads=0;self._session=False;self.cursor=JournalCursor(body,scope)
  for p in sorted(self.roster):
   k=fullkey(p)
   if p[3]==TERM:self.terminals[k]=terminal_record(body,k);self.terminal_reads+=1
   else:self.edges[k]=edge_record(body,k);self.reads+=1
  self._seal();self.current()
 def _seal(self):
  self.roster=frozenset(self.roster);self.edges=MappingProxyType(dict(self.edges));self.terminals=MappingProxyType(dict(self.terminals));self._issued=(self.roster,self.edges,self.terminals,self.state);proofs=[(k,v[-1]) for k,v in sorted({**self.edges,**self.terminals}.items())];self.proofs=tuple(v for k,v in proofs);self.refs=MappingProxyType({k:i for i,(k,v) in enumerate(proofs)});self.proof_snapshot=encode(dict(version=SNAP,owner=self.body._namespace(),state=self.state,scope=self.scope,proofs=self.proofs,source_authority=False,execution_permitted=False));require(len(self.proof_snapshot)<=MAX_SNAP,'source snapshot budget');self.snapshot_sha=h(self.proof_snapshot);self._issued_proofs=(self.proofs,self.refs,self.proof_snapshot,self.snapshot_sha)
 def current(self):
  self.body._source_ready();require(self.cursor.state==self.state and self.cursor.cursor==len(self.owner._journal),'source journal cursor stale');require(self.body._state()==self.state==self._issued[3] and self.roster is self._issued[0] and self.edges is self._issued[1] and self.terminals is self._issued[2] and self.proofs is self._issued_proofs[0] and self.refs is self._issued_proofs[1] and self.proof_snapshot is self._issued_proofs[2] and self.snapshot_sha==self._issued_proofs[3] and self.absent is self._issued_absent,'stale or changed proof snapshot')
 def edge(self,ctx,node,pred):
  if not self._session:self.current()
  require(pred in PRED and self.owner.roles[pred]==ROLES,'unknown typed role');k=(self.scope,ctx,7,pred,ROLES[0],node,ROLES[1]);x=self.edges.get(k)
  if x is None:
   require(k[:-1] not in self.roster,'omitted active edge')
   if k not in self.absent:
    a=dict(self.absent);a[k]=edge_record(self.body,k);self.absent=MappingProxyType(a);self._issued_absent=self.absent;self.reads+=1
   x=self.absent[k]
  return x
 def terminal(self,ctx,node):
  if not self._session:self.current()
  k=(self.scope,ctx,7,TERM,TR[0],node,TR[1]);x=self.terminals.get(k)
  if x is None:
   require(k[:-1] not in self.roster,'omitted active terminal')
   if k not in self.absent:
    a=dict(self.absent);a[k]=terminal_record(self.body,k);self.absent=MappingProxyType(a);self._issued_absent=self.absent;self.terminal_reads+=1
   x=self.absent[k]
  return x
 def query_graph(self,q):
  self.current();require(not self._session,'nested read');self._session=True
  try:return graph(self,q)
  finally:self._session=False;self.current()
 def _refresh(self,before,after,affected):
  require(before==self.state,'stale source');roster=set(self.roster);edges=dict(self.edges);terms=dict(self.terminals);geom_changed=before[1:]!=after[1:];refresh_edges=0;refresh_terms=0;absent=dict(self.absent)
  for p in sorted(affected):
   k=fullkey(p);absent.pop(k,None)
   if self.body.gate.incidence.postings.get(p):
    roster.add(p)
    if p[3]==TERM:
     if not geom_changed:terms[k]=terminal_record(self.body,k);refresh_terms+=1
    else:edges[k]=edge_record(self.body,k);refresh_edges+=1
   else:
    roster.discard(p);edges.pop(k,None);terms.pop(k,None)
  if geom_changed:
   terms={fullkey(p):terminal_record(self.body,fullkey(p)) for p in sorted(roster) if p[3]==TERM};refresh_terms=len(terms)
   for k in list(absent):
    if k[3]==TERM:del absent[k]
  self.reads+=refresh_edges;self.terminal_reads+=refresh_terms;self.roster=roster;self.edges=edges;self.terminals=terms;self.absent=MappingProxyType(absent);self._issued_absent=self.absent;self.state=after;self._seal();self.current();return dict(before=before,after=after,affected=len(affected),refresh_edges=refresh_edges,refresh_terminals=refresh_terms,geometry_changed=geom_changed)
 def update(self,ops):
  self.current();require(not self._session,'source mutation during read');before,after,change,closure=mutation(self.body,ops);observed_before,observed_after,actual,ops_count=self.cursor.advance();affected={p for p in closure if relevant(p,self.scope)};require(before==observed_before and after==observed_after and affected==actual,'independent committed journal closure mismatch');out=self._refresh(before,after,affected);return out|dict(closure_count=len(closure),source_change=change.operations,journal_ops=ops_count)
 def follow_current(self):
  # Explicit independent receiver advance over actual trusted owner journal, not
  # caller-provided mutation claims. Old proof current() deliberately cannot pass.
  require(not self._session and self.roster is self._issued[0] and self.edges is self._issued[1] and self.terminals is self._issued[2] and self.state==self._issued[3] and self.proofs is self._issued_proofs[0] and self.refs is self._issued_proofs[1] and self.proof_snapshot is self._issued_proofs[2] and self.snapshot_sha==self._issued_proofs[3] and self.absent is self._issued_absent,'untrusted previous snapshot');before,after,affected,n=self.cursor.advance();require(after[1] is not None,'source memory pending');return self._refresh(before,after,affected)|dict(journal_ops=n)
 def memory(self):return dict(active_edges=len(self.edges),active_terminals=len(self.terminals),absence_cache=len(self.absent),snapshot_bytes=len(self.proof_snapshot),proof_records=len(self.proofs),journal_source_records=len(self.cursor.sources),journal_event_records=len(self.cursor.events),retained_python_bytes=size((self.edges,self.terminals,self.absent,self.roster,self.refs,self.proofs,self.proof_snapshot,self.cursor.sources,self.cursor.events)))

def history_check(body,scope):
 # Strong independent append-only source replay + direct current inventory. It
 # verifies exact active Observation after revisions/revokes and epoch length;
 # historical ABA cannot be represented by only final active source digest.
 body._source_ready();st=body._state();active={};hist=sha256();ops=0
 for op,raw in body.owner._journal:
  payload=raw if type(raw)is bytes else encode(raw);hist.update(op.encode()+len(payload).to_bytes(8,'big')+payload);ops+=1
  if op=='write':row=Observation.parse(raw,body.owner.parameters);active[row.source]=row
  elif op=='revoke':require(raw[0] in active and raw[1]==active[raw[0]].revision,'invalid journal revoke');del active[raw[0]]
  else:raise ValueError('unknown source journal op')
 require(set(active)==set(body.owner._active) and all(row==body.owner._active[sid][1] for sid,row in active.items()),'append-only active source mismatch');require(ops==body.gate.guard.journal_len and body._state()==st,'source history changed');roster=direct_roster(body,scope);return dict(journal_sha=hist.hexdigest(),operations=ops,roster_count=len(roster),state=st)

def payload(index,q,g,result,counts,proofs):
 # Same canonical Wave20 wire structure, but caller chooses proof table form.
 states=[s for layer in g['layers'] for s in layer];sid={s:i for i,s in enumerate(states)};edges=[]
 for s in states:
  if s in g['trans']:edges.append((sid[s],[(i,sid[dst]) for i,dst in g['trans'][s]]))
 return dict(version='purple.deep-path-dp.v1',owner=index.body._namespace(),state=index.state,request_sha=sha((q['depth'],q['contexts'],q['start'],q['schedule'],q['cue'].rows)),roots=[sid[s] for s in g['roots']],states=states,edges=edges,terminals=[(sid[s],v) for s,v in sorted(g['terminals'].items())],proofs=proofs,counts=[counts[s] for s in states],unresolved=[(sid[s],p,i,status) for s,p,i,status in g['unresolved']],cycles=[(sid[s],i,sid[dst],j) for s,i,dst,j in g['cycles']],result=result,path_count_meaning='eligible_walks_not_simple_paths' if g['cycles'] else 'distinct_qualified_edge_paths',source_authority=False,execution_permitted=False)

def reference(index,q,g,r,c):
 index.current();refs=[]
 for i in sorted(g['sources']):
  proof=g['sources'][i];k=tuple(proof['key']);ref=index.refs.get(k)
  if ref is not None:require(index.proofs[ref]==proof,'snapshot proof mismatch');refs.append(dict(ref=ref))
  else:require(k[:-1] not in index.roster,'omitted active proof reference');refs.append(dict(inline=proof))
 frame=payload(index,q,g,r,c,refs);raw=encode(dict(version=REF,snapshot_sha=index.snapshot_sha,frame=frame,source_authority=False,execution_permitted=False));require(len(raw)<=MAX_REF,'ref budget');index.current();return raw

def reconstruct(snapshot_raw,ref_raw):
 require(type(snapshot_raw)is bytes and 0<len(snapshot_raw)<=MAX_SNAP and type(ref_raw)is bytes and 0<len(ref_raw)<=MAX_REF,'wire budget');s=decode(snapshot_raw,limit=MAX_SNAP);x=decode(ref_raw,limit=MAX_REF);require(encode(s)==snapshot_raw and encode(x)==ref_raw and s['version']==SNAP and x['version']==REF and x['snapshot_sha']==h(snapshot_raw) and s['source_authority'] is False and x['source_authority'] is False and s['execution_permitted'] is False and x['execution_permitted'] is False,'unqualified wire');f=x['frame'];require(f['owner']==s['owner'] and f['state']==s['state'],'stale source ref');out=[]
 for p in f['proofs']:
  if set(p)=={'ref'}:i=p['ref'];require(type(i)is int and 0<=i<len(s['proofs']),'invalid proof ref');out.append(s['proofs'][i])
  else:require(set(p)=={'inline'},'proof record schema');out.append(p['inline'])
 f['proofs']=out;raw=encode(f);require(len(raw)<=MAX_WIRE,'full proof budget');return raw

class Receiver:
 def __init__(self,body,scope,raw):
  self.index=GraphSnapshot(body,scope);require(self.index.proof_snapshot==raw,'unverified current source snapshot');self.accepted_sha=self.index.snapshot_sha
 def advance(self,raw):
  out=self.index.follow_current();require(self.index.proof_snapshot==raw,'unverified current incremental source snapshot');self.accepted_sha=self.index.snapshot_sha;return out
 def verify(self,q,raw):
  self.index.current();require(self.accepted_sha==self.index.snapshot_sha,'source snapshot not acknowledged');g=self.index.query_graph(q);r,c,_=dp(g);require(reference(self.index,q,g,r,c)==raw,'exact reference source/query mismatch');self.index.current();return r
