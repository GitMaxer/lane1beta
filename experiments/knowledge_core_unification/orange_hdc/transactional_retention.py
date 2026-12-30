"""Bounded detached actual native SBC retention transaction reference."""
from collections import Counter
from contextlib import contextmanager
import asyncio,copy,hashlib,json,math,os,threading,weakref
from native_dht_window import require,canonical
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from hmce_retention_qualification import CurrentHMCEGroups,RetentionReceipt

FIELDS={'n_shards','n_blocks','block_len','shard_capacity','n_lsh_buckets','role_codes','shard_buckets','shard_counts','episodes_vsa','episode_slot_codes','next_ep_id','gamma_tick_counter','theta_bindings_completed','ppr_adj','_ppr_incoming','concept_to_episodes','episode_to_concepts','concept_adj','_last_stored_ep_id'}
def exec_id():
 try:t=asyncio.current_task()
 except RuntimeError:t=None
 return os.getpid(),threading.get_ident(),t

def canonical_value(x):
 if x is None:return ['none']
 if type(x)is int:return ['int',str(x)]
 if type(x)is float:require(math.isfinite(x),'finite native float');return ['float',x.hex()]
 if type(x)is str:return ['str',x]
 if type(x)is tuple:return ['tuple',[canonical_value(y)for y in x]]
 if type(x)is list:return ['list',[canonical_value(y)for y in x]]
 if type(x)is dict:return ['dict',[[canonical_value(k),canonical_value(v)]for k,v in x.items()]] # preserve observable iteration order
 if type(x)is set:return ['set',sorted((canonical_value(y)for y in x),key=repr)]
 raise ValueError('unsupported native state field')

def full_pin(h):
 require(type(h)is SBCVSAShardedHippocampus and set(vars(h))==FIELDS and 1<=h.shard_capacity<=512,'bounded exact detached native fields');return hashlib.sha256(json.dumps(canonical_value(vars(h)),separators=(',',':'),ensure_ascii=True).encode()).hexdigest()

def validate(h,fingerprint=full_pin):
 pin,rows,_=canonical(h);ids=set(h.episodes_vsa);require(len(ids)<=h.shard_capacity and h.shard_counts==[len(ids)]*h.n_shards,'exact resident shard counts');
 for i,sh in enumerate(h.shard_buckets):
  expected={}
  for eid in ids:
   slot=h.episode_slot_codes[eid];c=slot[i%len(slot)];b=h._lsh_bucket(c);b2=(c[4]*131+c[5]*37+c[6]*7+c[7])%h.n_lsh_buckets;sal=h.episodes_vsa[eid][1]
   for bucket in {b,b2}:expected.setdefault(bucket,set()).add((eid,c,sal))
  require(set(sh)==set(expected)and all(type(v)is list and len(v)==len(set(v))and set(v)==expected[k]for k,v in sh.items()),'exact current dual bucket membership')
 require(set(h.ppr_adj)==ids and all(type(v)is dict and all(t in ids and t!=i and type(w)is float and math.isfinite(w)and w>0 for t,w in v.items())for i,v in h.ppr_adj.items()),'exact live PPR graph');incoming={}
 for i,vs in h.ppr_adj.items():
  for t in vs:incoming.setdefault(t,set()).add(i)
 if h._ppr_incoming is not None:require(all(k in ids and v==incoming.get(k,set())for k,v in h._ppr_incoming.items())and all(h._ppr_incoming.get(k,set())==v for k,v in incoming.items()),'exact inverse PPR graph')
 expected={}
 for eid,cs in h.episode_to_concepts.items():
  require(eid in ids and type(cs)is list and len(cs)==len(set(cs)),'exact resident concept list')
  for c in cs:expected.setdefault(c,set()).add(eid)
 require(set(expected)==set(h.concept_to_episodes)and all(len(v)==len(set(v))and set(v)==expected[k]for k,v in h.concept_to_episodes.items()),'exact concepts inverse');require(h._last_stored_ep_id is None or h._last_stored_ep_id in ids,'exact last resident source');return fingerprint(h),pin

class TransactionalRetention:
 def __init__(self,h,qualifier,recent=16,unqualified_cap=8):
  require(type(h)is SBCVSAShardedHippocampus and type(qualifier)is CurrentHMCEGroups and not h.episodes_vsa and type(recent)is int and type(unqualified_cap)is int and 0<recent<h.shard_capacity<=512 and 0<unqualified_cap<h.shard_capacity,'fresh detached exact owner and qualifier');qualifier._check();self.owner=h;self.qualifier=qualifier;self.seal=qualifier.seal;self.execution=exec_id();self._owner_ref=weakref.ref(h);self._qualifier_ref=weakref.ref(qualifier);self._binding=qualifier.binding;self._roster=qualifier.roster;self.recent=recent;self.cap=unqualified_cap;self.groups={};self.receipts={};self.counters=dict(demoted_total=0,demoted_evicted=0,evictions=0,refusals=0,pressure=0);self.epoch=0;self.pin=self._validate(h)[0];self.closed=False;self.busy=False;self.broken=False
 def _fingerprint(self,h):return full_pin(h)
 def _validate(self,h):return validate(h,self._fingerprint)
 def _scope_identity(self):
  require(self.execution==exec_id()and self.owner is self._owner_ref()and self.qualifier is self._qualifier_ref()and self.qualifier.binding is self._binding and self.qualifier.roster==self._roster and self.qualifier.seal is self.seal,'exact original exclusive owner and source registry');self.qualifier._check()
 def _check(self):
  require(not self.closed and not self.broken and not self.busy,'expired or active source retention owner');self._scope_identity()
  try:require(self._fingerprint(self.owner)==self.pin and set(self.groups)==set(self.owner.episodes_vsa)and set(self.receipts)=={i for i,g in self.groups.items()if g>=0},'stale or foreign native owner state')
  except BaseException:self.broken=True;raise
 @contextmanager
 def _scope(self):
  self._check();self.busy=True
  try:yield
  finally:self.busy=False
 def _demote(self,g,r,c):
  lost=[]
  for i,q in tuple(r.items()):
   require(type(q)is RetentionReceipt and q.observation.adapter is self.seal,'foreign resident source proof')
   if not self.qualifier.current(q):g[i]=-2;del r[i];c['demoted_total']+=1;lost.append(i)
  return tuple(sorted(lost))
 def _all_current(self,receipts):return all(self.qualifier.current(q)for q in receipts.values())
 def _stage(self,h,codes,group,evict):return copy.deepcopy(h),lambda:None
 def _supports_native_metadata(self):return type(self)is TransactionalRetention
 def _stage_explicit(self,h,codes,evict,concepts):return self._stage(h,codes,None,evict)
 def _check_native_metadata(self,h,concepts):
  require(concepts is None or(type(concepts)in(tuple,list)and len(concepts)<=16 and len(set(concepts))==len(concepts)and all(type(x)is str and 0<len(x.encode('utf-8'))<=256 for x in concepts)),'bounded explicit native concepts')
  cs=set(concepts or ());existing=set(h.concept_adj)|set(h.concept_to_episodes);edges=sum(len(v)for v in h.concept_adj.values())
  require(len(existing|cs)<=2*h.shard_capacity and edges<=16*h.shard_capacity,'bounded historical native concept graph')
  added={(x,y)for a,b in zip(concepts or (), (concepts or ())[1:]) for x,y in ((a,b),(b,a)) if y not in h.concept_adj.get(x,{})}
  require(edges+len(added)<=16*h.shard_capacity,'bounded native concept edges')
 def refresh(self):
  with self._scope():
   g=dict(self.groups);r=dict(self.receipts);c=dict(self.counters);lost=self._demote(g,r,c);self._scope_identity();require(self._all_current(r)and self._fingerprint(self.owner)==self.pin,'refresh current receipts cannot mutate native history');self.groups,self.receipts,self.counters=g,r,c;self.epoch+=bool(lost);return lost
 def store(self,codes,salience,receipt,inject=None,*,native_metadata=None):
  require(inject in(None,'after_evict','mid_store','after_insert','before_commit','after_owner_swap'),'fixed research failure point')
  with self._scope():
   h=self.owner;require(type(receipt)is RetentionReceipt or receipt is None,'explicit source permit or explicit unqualified');
   if receipt is not None:require(receipt.observation.adapter is self.seal and self.qualifier.current(receipt),'stale/foreign supplied source receipt')
   require(type(codes)in(list,tuple)and 1<=len(codes)<=16 and type(salience)in(int,float),'bounded native write');require(native_metadata is None or(self._supports_native_metadata() and type(native_metadata)is tuple and len(native_metadata)==2),'native metadata supported only on strict deep stage');input_mismatch,input_concepts=(.1,None)if native_metadata is None else native_metadata;normalized,sa,mismatch=h._validate_episode_write(codes,float(salience),input_mismatch,input_concepts);
   if native_metadata is not None:self._check_native_metadata(h,input_concepts)
   before_dict=h.__dict__;before_pin=self.pin;before_meta=(self.groups,self.receipts,self.counters,self.epoch,self.pin);g=dict(self.groups);r=dict(self.receipts);c=dict(self.counters);lost=self._demote(g,r,c);ok=receipt is not None;group=receipt.group_id if ok else -1;stale=sorted(i for i,v in g.items()if v==-2);unknown=sorted(i for i,v in g.items()if v==-1);known=sorted(i for i,v in g.items()if v>=0);old=known[:-self.recent]if len(known)>self.recent else [];evict=None
   if not ok and len(unknown)>=self.cap:evict=unknown[0]
   elif len(g)==h.shard_capacity:
    if stale:evict=stale[0]
    elif ok and unknown:evict=unknown[0]
    else:
     count=Counter(g.values());count[group]+=1;redundant=[i for i in old if count[g[i]]>1]
     if redundant:evict=min(redundant,key=lambda i:(-count[g[i]],h.episodes_vsa[i][1],i))
     elif not ok:
      if unknown:evict=unknown[0]
      else:
       c['refusals']+=1;self._scope_identity();require(self._all_current(r)and self._fingerprint(h)==before_pin,'exact refused store state');self.groups,self.receipts,self.counters=g,r,c;self.epoch+=bool(lost);return None
     else:c['pressure']+=1;evict=min(old or known,key=lambda i:(h.episodes_vsa[i][1],i))
   stage,finalize=self._stage(h,normalized,group if ok else None,evict)if native_metadata is None else self._stage_explicit(h,normalized,evict,input_concepts)
   if evict is not None:
    stage._evict_episode(evict);c['evictions']+=1;c['demoted_evicted']+=g[evict]==-2;del g[evict];r.pop(evict,None)
   require(inject!='after_evict','injected after native staged eviction')
   if inject=='mid_store':
    orig=stage.bind;calls=[0]
    def fail(*a):
     calls[0]+=1
     if calls[0]==2:raise ValueError('injected during actual native bucket write')
     return orig(*a)
    stage.bind=fail
   eid=stage.store_composite_episode(normalized,salience=sa,ca1_mismatch=mismatch,concepts=([f'qualified-group:{group}']if ok else None)if native_metadata is None else input_concepts);g[eid]=group
   if ok:r[eid]=receipt
   require(inject!='after_insert','injected after actual native staged store');finalize();newpin,_=self._validate(stage);require(set(stage.episodes_vsa)==set(g)and set(r)=={i for i,k in g.items()if k>=0}and sum(v==-1 for v in g.values())<=self.cap and stage.gamma_tick_counter==h.gamma_tick_counter and stage.theta_bindings_completed==h.theta_bindings_completed,'exact staged native+sidecar and replay clock');self._scope_identity();require((receipt is None or self.qualifier.current(receipt))and self._all_current(r)and self._fingerprint(h)==before_pin and h.__dict__ is before_dict,'unchanged current source and owner before publication');require(inject!='before_commit','injected prepublish')
   try:
    h.__dict__=stage.__dict__;require(inject!='after_owner_swap','injected after staged native dict swap');self.groups,self.receipts,self.counters,self.epoch,self.pin=g,r,c,self.epoch+1,newpin;require(self._fingerprint(h)==newpin,'exact detached committed owner')
   except BaseException:
    h.__dict__=before_dict;self.groups,self.receipts,self.counters,self.epoch,self.pin=before_meta;require(self._fingerprint(h)==before_pin and h.__dict__ is before_dict,'exact publication rollback');raise
   return eid
 def verify(self):
  with self._scope():
   p,s=self._validate(self.owner);require(p==self.pin,'exact owned native graph');return dict(residents=len(self.groups),protected=len(self.receipts),stale_historical=sum(g==-2 for g in self.groups.values()),epoch=self.epoch,pin=p,history_pin=s,**self.counters)
 def close(self):require(self.execution==exec_id()and not self.busy,'foreign or active close');self.closed=True
