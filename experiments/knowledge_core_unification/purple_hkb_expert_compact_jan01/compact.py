"""Compact digest capability and exact current query roster. No raw fields retained."""
from hashlib import sha256
from dataclasses import dataclass,fields,is_dataclass
import numpy as np
import sys
from types import MappingProxyType
from collections.abc import Mapping
from factor import sha,vector,Policy,FACTORS
from world import FACETS,descriptor_key,IROLES
from lineage import full,keys,fingerprint,factor,mutation,descriptor_roster
from experiments.knowledge_core_unification.hkb.contract import encode,require
from safe import verify_policy,refuse,EXPECTED_POLICY

def kd(p):return sha256(encode(p)).digest()
def deep_size(o,seen=None):
 if seen is None:seen=set()
 if id(o) in seen:return 0
 seen.add(id(o));n=sys.getsizeof(o)
 if isinstance(o,Mapping):return n+(sys.getsizeof(dict(o)) if isinstance(o,MappingProxyType) else 0)+sum(deep_size(k,seen)+deep_size(v,seen) for k,v in o.items())
 if isinstance(o,(tuple,list,set,frozenset)):return n+sum(deep_size(v,seen) for v in o)
 if is_dataclass(o):return n+deep_size(vars(o),seen)
 return n

class CompactCapability:
 def __init__(self,train,cal,locked):
  self.policy=verify_policy(train,cal,locked);self.pin=locked['sha256'];self.items=tuple((f'{split}-{w["seed"]}',w['interface'],w['registry']) for split,ws in [('train',train),('cal',cal)] for w in ws);self.states={};self.index={};self.valid={f:True for f in FACTORS};self.reads=0;self.change_count=0;self.change_sha='0'*64
  for name,body,reg in self.items:
   require(name not in self.states,'duplicate owner');body._source_ready();st=body._state();require(st[1] is not None,'pending source');table={}
   for p in keys(body,reg):
    k=kd(p);require(k not in table,'key digest collision');h=fingerprint(body,p);require(h is not None,'unqualified dependency');table[k]=bytes.fromhex(h);self.reads+=1
   require(body._state()==st,'source changed');self.states[name]=(body,st,reg);self.index[name]=table
  self._seal()
 def _seal(self):
  self.states=MappingProxyType(dict(self.states));self.index=MappingProxyType({n:t if isinstance(t,MappingProxyType) else MappingProxyType(dict(t)) for n,t in self.index.items()});self.valid=MappingProxyType(dict(self.valid));self._issued=(self.states,self.index,self.valid)
 def current(self):
  require(sha(self.policy)==self.pin==EXPECTED_POLICY and all(a is b for a,b in zip(self._issued,(self.states,self.index,self.valid))),'policy or dependency capability changed')
  for body,st,reg in self.states.values():body._source_ready();require(body._state()==st,'outside managed source mutation')
 def validity(self):self.current();return dict(self.valid)
 def update(self,name,ops):
  self.current();body,st,reg=self.states[name];before,after,change,closure=mutation(body,ops);require(before==st,'stale source');table=dict(self.index[name]);valid=dict(self.valid);changed=[]
  for p in sorted(k for k in closure if factor(k,reg)):
   key=kd(p);h=fingerprint(body,p);self.reads+=int(h is not None);new=None if h is None else bytes.fromhex(h);old=table.get(key)
   if old!=new or before[0]!=after[0]:
    f=factor(p,reg);valid[f]=False;changed.append((f,key.hex(),None if old is None else old.hex(),None if new is None else new.hex()))
    if new is None:table.pop(key,None)
    else:table[key]=new
  states=dict(self.states);states[name]=(body,after,reg);index=dict(self.index);index[name]=table;self.states=states;self.index=index;self.valid=valid;self._seal();self.change_count+=len(changed);self.change_sha=sha((self.change_sha,name,before,after,changed));self.current();return dict(before=before,after=after,closure_count=len(closure),changes=changed,valid=dict(self.valid),source_change=change.operations)
 def footprint(self):return dict(raw_key_proof_bytes=sum(64*len(t) for t in self.index.values()),python_index_bytes=deep_size(self.index),entries=sum(map(len,self.index.values())),change_count=self.change_count,change_sha=self.change_sha)

@dataclass(frozen=True)
class Entry:
 identity:str
 vector_bytes:bytes
 mask_bytes:bytes
 proof:tuple
 qualified:bool

def entry(body,reg,f,ident):
 a=full(body.owner,descriptor_key(reg,f,ident));is_valid=a.evidence.status=='observed' and a.paired.mask==sum(1<<j for j in FACETS) and not a.conflict_mask and not a.insufficient_mask;proof=(ident,a.evidence.status,a.evidence.pins,sha(a.paired.rows))
 if not is_valid:return Entry(ident,b'',b'',proof,False)
 x,k=vector(a.paired);return Entry(ident,x.tobytes(),k.tobytes(),proof,True)

def direct_roster(body,reg,scope,clock,preds,f):
 roles={r for p in preds for r in body.owner.roles[p]};context=set();desc=set()
 for pin,row in body.owner._active.values():
  require(body.owner._atlas.current(body.owner._owner,pin),'stale live source')
  for p in body.owner._keys(row):
   if p[0]==scope and p[2]==clock and p[3] in preds:context.add(p[1])
   if p[:4]==(*reg,f+'-descriptor') and p[4]=='descriptor-id':desc.add(p[5])
 return (roles if f=='role' else context)|desc

class QueryDirectory:
 def __init__(self,body,reg,scope,clock,preds):
  self.body=body;self.reg=reg;self.scope=scope;self.clock=clock;self.preds=tuple(preds);body._source_ready();self.state=body._state();require(self.state[1] is not None,'pending query owner');self.rows={};self.reads=0
  for f in FACTORS:
   ids=descriptor_roster(body,reg,scope,clock,self.preds,f);require(ids==direct_roster(body,reg,scope,clock,self.preds,f),'incomplete descriptor roster');self.rows[f]={ident:entry(body,reg,f,ident) for ident in sorted(ids)};self.reads+=len(ids)
  self._seal();self.current()
 def _seal(self):
  self.rows=MappingProxyType({f:MappingProxyType(dict(rows)) for f,rows in self.rows.items()});self._issued_rows=self.rows;self._issued_state=self.state;self.roster_sha=sha([(f,[(ident,e.proof,sha256(e.vector_bytes+e.mask_bytes).hexdigest(),e.qualified) for ident,e in sorted(rows.items())]) for f,rows in sorted(self.rows.items())])
 def current(self):self.body._source_ready();require(self.body._state()==self.state==self._issued_state and self.rows is self._issued_rows,'outside query roster mutation or omitted entries')
 def update(self,ops):
  self.current();before,after,change,closure=mutation(self.body,ops);require(before==self.state,'stale query state');changed={};updated={}
  for f in FACTORS:
   # Recompute actual roster after mutation (one scan per transaction, not query).
   ids=descriptor_roster(self.body,self.reg,self.scope,self.clock,self.preds,f);current=dict(self.rows[f]);touched={p[5] for p in closure if p[:4]==(*self.reg,f+'-descriptor') and p[4]=='descriptor-id'};added=ids-set(current);removed=set(current)-ids
   for ident in removed:del current[ident]
   for ident in sorted((added|touched)&ids):current[ident]=entry(self.body,self.reg,f,ident);self.reads+=1
   require(set(current)==ids,'incomplete updated roster');updated[f]=current;changed[f]=dict(added=sorted(added),removed=sorted(removed),refreshed=sorted((added|touched)&ids))
  self.state=after;self.rows=updated;self._seal();self.current();return dict(before=before,after=after,changes=changed,source_change=change.operations)
 def footprint(self):return dict(vector_mask_bytes=sum(len(e.vector_bytes)+len(e.mask_bytes) for b in self.rows.values() for e in b.values()),entry_count=sum(map(len,self.rows.values())),proof_bytes=sum(len(encode(e.proof)) for b in self.rows.values() for e in b.values()),python_roster_bytes=deep_size(self.rows))
 def query(self,row,policy,valid):
  self.current();f=row['factor'];require(f in FACTORS,'marker factor');out=dict(version='purple.expert-lineage.v1',owner=self.body._namespace(),state=self.state,factor=f,policy_sha=sha(policy),marker_pins=row['pins'],source_authority=False,execution_permitted=False)
  def stop(s):return out|dict(status=s,winner=None)
  if not valid[f]:return stop('support_invalidated')
  if self.state[1] is None:return stop('memory_pending')
  k=row['key'];require(k[:3]==self.reg and k[3:5]==(f+'-input',IROLES[0]) and k[6]==IROLES[1],'marker type');marker=full(self.body.owner,k)
  if marker.evidence.status!='observed' or marker.evidence.pins!=row['pins'] or marker.paired.rows!=row['field'].rows:return stop('unqualified_marker')
  proof=[];rows=[];mx,mk=vector(marker.paired)
  for ident,e in sorted(self.rows[f].items()):
   proof.append(e.proof)
   if not e.qualified:return stop('unbounded_descriptor_competitor')|dict(descriptor_proof=tuple(proof))
   x=np.frombuffer(e.vector_bytes,dtype=np.float64).reshape((8,3));ks=np.frombuffer(e.mask_bytes,dtype=np.bool_);d=np.sum((mx-x)**2,axis=1);rows.append((ident,d,mk&ks))
  spec=policy['modes']['dual'][f];p=Policy(**spec['policy']);wins=[]
  for weights in spec['weights']:
   w=np.asarray(weights);rank=[]
   for ident,d,m in rows:
    coverage=1. if m.all() else float(w[m].sum())
    if coverage>0 and coverage>=p.min_coverage:rank.append((ident,float((d[m]*w[m]).sum()/coverage),coverage))
   rank.sort(key=lambda r:(r[1],r[0]));win=None
   if rank:
    a=rank[0];gap=rank[1][1]-a[1] if len(rank)>1 else 1.
    if p.enabled and a[1]<=p.max_distance and gap>=p.min_margin and gap>1e-8:win=a[0]
   wins.append(win)
  ids={r for r in wins if r is not None};winner=next(iter(ids)) if len(ids)==1 else None;self.current();return out|dict(status='candidate_only' if winner else 'expert_disagreement' if len(ids)>1 else 'no_qualified_expert',winner=winner,roster=tuple(sorted(self.rows[f])),descriptor_proof=tuple(proof),expert_winners=tuple(wins))

def safe_query(cap,directory,row):
 try:
  valid=cap.validity();out=directory.query(row,cap.policy,valid);cap.current();return out
 except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError):return refuse('unqualified_policy_or_source')

def safe_issue(train,cal,locked):
 try:return CompactCapability(train,cal,locked),None
 except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError):return None,refuse('unqualified_policy_or_source')
