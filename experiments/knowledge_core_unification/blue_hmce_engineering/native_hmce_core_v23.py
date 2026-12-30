"""Opt-in, owner-scoped HMCE source carrier, native CA3/Mesh/SLL integration.

This component packages the independently qualified G11 finite literal source
carrier and the prospective V20 factorized chart without a teacher or response
API. It creates no organism and changes no default runtime. V21 property-map
lifecycle is deliberately separate until actual property-source/physical
qualification; neither synthetic bridges nor read-only marker results are
allowed to generate an output, choose a token, or override a native row.
"""
from __future__ import annotations
import asyncio,contextlib,hashlib,importlib.util,json,os,pickle,random,sys,threading,uuid,weakref
import numpy as np
from dataclasses import dataclass,asdict
from pathlib import Path
from types import MappingProxyType,SimpleNamespace
from source_chart_v20 import Chart,MODES,source_chart_keys
from run_source_chart_v20 import scoped as chart_scope
HERE=Path(__file__).resolve().parent;DONOR=HERE.parent/'blue_g11'
DONOR_PINS={'run_g11.py':'29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde','source_hidden.py':'a766cb28869478bf6dc849d36bc8f3301e3955830614351fc8eeab4dd6f5f070'}
V20_PINS={'source_chart_v20.py':'646af13dadc76bce18f15fcb38d10d4d71d8c156e24141983f4bb84caf2b1bdc','run_source_chart_v20.py':'a145f574bcf8b41bcfd05edd0fa5fa3e59437b0228c3d68f9ae7bca7baeeba95'}
EXPERIMENTAL=('common_cue_sham',*MODES)
ALL_MODES=('stock','source_cue',*EXPERIMENTAL)
_LOCK=threading.Lock()
_LEASE_LOCK=threading.Lock()
_CORE_LEASES={}  # strong owner reference while explicit candidate alive
_POISONED_CORES={}  # identity quarantine survives kernel close; no implicit rebind

def need(ok,msg):
 if not ok:raise RuntimeError(msg)

def canon(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def quarantined(core):
 # Caller holds _LEASE_LOCK, and weakrefs avoid pinning normal native owners.
 entry=_POISONED_CORES.get(id(core));return entry is not None and (entry() if isinstance(entry,weakref.ReferenceType) else entry)is core

def quarantine(core):
 ident=id(core)
 def clear(ref):
  with _LEASE_LOCK:
   if _POISONED_CORES.get(ident)is ref:_POISONED_CORES.pop(ident,None)
 with _LEASE_LOCK:
  try:_POISONED_CORES[ident]=weakref.ref(core,clear)
  except TypeError:_POISONED_CORES[ident]=core  # conservative non-weakrefable fixture

def task():
 try:return asyncio.current_task()
 except RuntimeError:return None

def load_private(name):
 p=DONOR/name;need(sha(p.read_bytes())==DONOR_PINS[name],'exact independent donor file '+name)
 # Each candidate has an independent process-local Python module namespace.
 # No global run_g11/source_hidden module or native core source is overwritten.
 name='_blue_v23_'+p.stem+'_'+uuid.uuid4().hex;spec=importlib.util.spec_from_file_location(name,p);need(spec is not None and spec.loader is not None,'load pinned source adapter')
 m=importlib.util.module_from_spec(spec);sys.modules[name]=m
 try:spec.loader.exec_module(m);return m
 except BaseException:sys.modules.pop(name,None);raise

@dataclass(frozen=True)
class Policy:
 enabled:bool=False
 source_mode:str='source_cue'
 experimental:bool=False
 capacity:int=32
 max_sources:int=2048
 max_records:int=100000
 def __post_init__(self):
  need(type(self.enabled)is bool and type(self.experimental)is bool and self.source_mode in ALL_MODES,'explicit fixed HMCE source policy')
  need(self.source_mode not in EXPERIMENTAL or self.experimental,'experimental chart or sham requires explicit research opt-in')
  need(type(self.capacity)is int and 1<=self.capacity<=128 and type(self.max_sources)is int and 1<=self.max_sources<=4096 and type(self.max_records)is int and 1<=self.max_records<=100000,'bounded owner memory and ledger')
 @property
 def digest(self):return sha(canon(asdict(self)))

class PinnedNative:
 """Only load exact runtime and donor code. Never instantiate an organism."""
 def __init__(self,repo,assets):
  need(all(sha((HERE/n).read_bytes())==v for n,v in V20_PINS.items()),'exact frozen V20 chart and native scope')
  self._kernel_lease=None;self._closed=False
  try:
   self.g11=load_private('run_g11.py');self.source=load_private('source_hidden.py');self.g11.verify_pins();vals=self.g11.rn.ar.source(Path(repo).resolve(),Path(assets).resolve())
   for k,v in zip(('torch','Flat','Pair','GenerationCase','score_raw','nr','observe'),vals):setattr(self,k,v)
   self.source.install(self.g11);self.runtime_sha=self.g11.rn.ar.RUNTIME
  except BaseException:
   self.close();raise
 def close(self):
  # Donor module has no shared writer patch outside explicit Gate.scope.
  with _LEASE_LOCK:
   need(self._kernel_lease is None,'cannot close runtime with active kernel');self._closed=True
  for k in ('g11','source'):
   m=getattr(self,k,None)
   if m is not None:sys.modules.pop(m.__name__,None)

class SourceInventory:
 """Immutable raw literal source roster; no teacher, response id or phase API."""
 def __init__(self,sources,runtime,policy):
  sources=tuple(sources);S=runtime.g11.Source;sh=runtime.source
  need(len(sources)>0 and len(sources)<=policy.max_sources,'bounded literal roster')
  need(all(type(s)is S and type(s.source_id)is str and 0<len(s.source_id)<=256 and type(s.revision)is int and s.revision==0 and type(s.raw)is bytes and 0<len(s.raw)<=8192 and s.split in ('train','heldout','negative') for s in sources),'exact source records')
  need(len({s.source_id for s in sources})==len({s.raw for s in sources})==len(sources),'no duplicate or aliased literal source')
  keys={};
  for s in sources:
   f=sh.parse(s.raw);need(f is not None and f.template==s.template,'exact supplied source-only grammar/template');keys[s.source_id]=f.key
  train=frozenset(keys[s.source_id]for s in sources if s.split=='train');known=frozenset(k[2]for k in train)
  need(train and len(train)<=policy.capacity,'train literal keys bounded by native row capacity')
  for s in sources:
   k=keys[s.source_id]
   if s.split=='heldout':need(k in train,'held known role/ref; no invented authority')
   if s.split=='negative':need(k[2]not in known,'unknown control must be genuinely unseen requested ref')
  if policy.source_mode in MODES:source_chart_keys(sources,sh.source_key)
  self.sources=sources;self.by_id=MappingProxyType({s.source_id:s for s in sources});self.keys=MappingProxyType(keys);self.train=train;self.known=known
  self.digest=sha(canon(dict(sources=[dict(id=s.source_id,revision=s.revision,raw_sha=s.digest,split=s.split,template=s.template,key=keys[s.source_id])for s in sources])))

@dataclass(frozen=True)
class Stamp:
 owner:str;W:str;clock:int;bank:str;chart:str|None;rng:str

class Kernel:
 """One actual owner, one thread/task, immutable roster, explicit scopes.

 Native CA3 rows remain in the native object; Gate supplies exact source
 eligibility and uses actual ReadoutMath/ReadoutBanks. The only signal added
 by source_cue/chart is native 64D q transport. Cortex/Mesh/SLL forward,
 native teacher/writer and decoder remain stock. Failed training poisons
 the research scope; do not keep using an unverified partial owner.
 """
 def __init__(self,runtime,core,sources,policy=Policy(),*,emit):
  need(type(runtime)is PinnedNative and type(policy)is Policy and policy.enabled and callable(emit),'explicit pinned enabled candidate and receipt sink')
  need(type(core)is runtime.Flat and getattr(core.spiking_language_loop.w_projector,'device',None).type=='cpu','actual pinned disposable CPU owner')
  self.runtime=runtime;self.core=core;self.policy=policy;self.inventory=SourceInventory(sources,runtime,policy);self.sink=emit
  self._binding=(runtime,core,policy,self.inventory,self.inventory.sources,self.inventory.by_id,self.inventory.keys,policy.digest,self.inventory.digest,runtime.g11,runtime.source,runtime.nr)
  with _LEASE_LOCK:
   need(not quarantined(core),'poisoned native owner cannot be rebound; dispose it')
   need(not runtime._closed and runtime._kernel_lease is None and id(core)not in _CORE_LEASES,'one live kernel lease per runtime and per native core')
   runtime._kernel_lease=self;_CORE_LEASES[id(core)]=(core,self)
  self._thread=(os.getpid(),threading.get_ident(),task());self._active=False;self._closed=False;self._poisoned=False;self._charts={};self._chart_cm=None;self._seen=[];self._expect=None;self._training=None;self._count=0;self._head='0'*64
  touched=False
  try:
   need(len(core.dendritic_plateau_readout.w_ca3_attractors)==0 and getattr(core,'ca3_contrast_memory',None)is None,'fresh native bank; no foreign or preexisting sidecar authority')
   # Verify actual public input BPE and prewarm before freezing owner stamp.
   ids=[]
   for s in self.inventory.sources:
    touched=True;q,w=runtime.source.source_bpe(core,s);need(q and w['key']==list(self.inventory.keys[s.source_id])and w['raw_sha']==s.digest,'exact actual source witness');ids.append(tuple(q))
   need(len(set(ids))==len(ids),'no actual BPE alias')
   self.gate=runtime.g11.Gate(core,self.inventory.sources,'stock'if policy.source_mode=='stock'else'keyed',self._emit,capacity=policy.capacity,key_fn=runtime.source.source_key,parse_fn=runtime.source.literal);self._gate_ref=self.gate
   if policy.source_mode in MODES:
    # Reuse frozen V20 exact first-of-preparation chart program; private donor
    # module and persistent context keep its state over current owner waves.
    adapter=SimpleNamespace(g11=runtime.g11,ARMS=runtime.g11.ARMS)
    self._chart_cm=chart_scope(adapter,runtime.source,None);self._charts=self._chart_cm.__enter__()
    # Construct chart before pristine stamp, including in first read-only scope.
    self._charts[policy.source_mode]=Chart(source_chart_keys(self.inventory.sources,runtime.source.source_key),policy.source_mode)
   self._scope_ref=runtime.g11.source_scope;self._cleanup_ref=runtime.g11.qualified_cleanup;self._charts_ref=self._charts;self._chart_ref=self._charts.get(policy.source_mode)
   self._last=self._stamp();self._emit(dict(stage='v23_begin',policy=asdict(policy),policy_sha=policy.digest,source_inventory_sha=self.inventory.digest,stamp=asdict(self._last),native_output_override=False,property_bridge_applied=False))
  except BaseException:
   if touched:quarantine(core)
   try:
    if self._chart_cm is not None:self._chart_cm.__exit__(None,None,None)
   finally:self._closed=True;self._release_lease()
   raise
 def _release_lease(self):
  runtime,core=self._binding[:2]
  with _LEASE_LOCK:
   lease=_CORE_LEASES.get(id(core));need(runtime._kernel_lease is self and lease is not None and lease[0]is core and lease[1]is self,'exact kernel/core lease release');runtime._kernel_lease=None;del _CORE_LEASES[id(core)]
 def _own(self):
  need(not self._closed and not self._poisoned and self._thread==(os.getpid(),threading.get_ident(),task()),'exact live kernel owner thread/task, no quarantined owner')
  runtime,core,policy,inventory,sources,by_id,keys,pin,inv,g11,source,nr=self._binding
  need(self.runtime is runtime and self.core is core and self.policy is policy and self.inventory is inventory and self.gate is self._gate_ref and self.gate.core is core and inventory.sources is sources and inventory.by_id is by_id and inventory.keys is keys and policy.digest==pin and inventory.digest==inv,'immutable native owner/policy/source binding')
  need(self._charts is self._charts_ref and self._charts.get(policy.source_mode)is self._chart_ref,'exact persistent chart mapping/object identity')
  need(runtime.g11 is g11 and runtime.source is source and runtime.nr is nr and g11.source_scope is self._scope_ref and g11.qualified_cleanup is self._cleanup_ref and g11.source_key is source.source_key and g11.literal is source.literal and g11.source_bpe is source.source_bpe,'exact private native and source-only hook identities')
  with _LEASE_LOCK:
   lease=_CORE_LEASES.get(id(core));need(runtime._kernel_lease is self and lease is not None and lease[0]is core and lease[1]is self,'exact live exclusive owner lease')
 def _stamp(self):
  nr=self.runtime.nr;chart=self._charts.get(self.policy.source_mode)
  # Process RNG is external to many native runtime snapshots. Do not silently
  # reset it to make parity pass: record and require exact read-only return.
  rng=sha(pickle.dumps((random.getstate(),np.random.get_state()),protocol=5)+self.runtime.torch.get_rng_state().numpy().tobytes())
  return Stamp(nr.digest(self.core),nr.data_sha256(self.core.spiking_language_loop.w_projector),int(self.core.chemistry.tick),self.gate.row_digest(),None if chart is None else chart.digest(),rng)
 def _emit(self,r):
  need(type(r)is dict and type(r.get('stage'))is str and self._count<self.policy.max_records,'bounded exact kernel receipts')
  if r['stage']=='hmce_begin':
   need(self._active and self._expect is not None and r['train'] is self._training and len(self._seen)<len(self._expect)and r['source']==self._expect[len(self._seen)],'exact scoped source occurrence; no extra or held teacher')
   self._seen.append(r['source'])
  body=canon(dict(index=self._count,previous=self._head,receipt=r));self._head=sha(body);self._count+=1
  # Stream original donor receipt plus a separate tamper-evident index.
  self.sink(dict(stage='v23_receipt',index=self._count-1,chain_sha=self._head,receipt=r))
 @contextlib.contextmanager
 def _scope(self,expected,training):
  self._own();need(not self._active and _LOCK.acquire(blocking=False),'no competing native hook or reentrant scope in process')
  try:
   need(self._stamp()==self._last,'native owner changed outside this kernel; no stale source authority')
   expected=tuple(expected);need(expected and len(expected)<=self.policy.max_records and all(s in self.inventory.by_id for s in expected),'registered exact sources')
   need(not training or all(self.inventory.by_id[s].split=='train'for s in expected),'held/unknown training forbidden')
   if not training:need(len(expected)==1,'one actual read occurrence')
   before=self._last;self._active=True;self._expect=expected;self._training=training;self._seen=[]
   try:
    with contextlib.ExitStack()as stack:
     if not training:
      cache=stack.enter_context(self.runtime.nr.ExternalEvaluationBackupCache());stack.enter_context(self.core.evaluation_context(external_backup_cache=cache))
     stack.enter_context(self.gate.scope(expected if training else None));stack.enter_context(self.runtime.g11.source_scope(self.core,self.gate,self.inventory.sources,self.policy.source_mode,self._emit,training));yield self.core
    need(tuple(self._seen)==expected,'exact scoped actual source occurrences')
    after=self._stamp()
    if not training:need(after==before,'read-only exact native owner/W/clock/bank/chart restore')
    self._last=after;self._emit(dict(stage='v23_scope_complete',training=training,sources=list(expected),before=asdict(before),after=asdict(after),native_output_override=False))
   except BaseException:
    self._poisoned=True;quarantine(self._binding[1]);raise
   finally:self._active=False;self._expect=None;self._training=None
  finally:_LOCK.release()
 def read(self,source_id):return self._scope((source_id,),False)
 def train(self,source_ids):return self._scope(tuple(source_ids),True)
 def state(self):
  self._own();need(not self._active and self._stamp()==self._last,'state only outside native scope, exact current stamp')
  return dict(policy=self.policy.digest,inventory=self.inventory.digest,stamp=asdict(self._last),records=self._count,head=self._head,property_native_applied=False,release_permitted=False)
 def close(self):
  need(self._thread==(os.getpid(),threading.get_ident(),task())and not self._active,'close only exact idle owner thread')
  if self._closed:return
  try:
   if self._chart_cm is not None:self._chart_cm.__exit__(None,None,None)
  finally:
   if self._poisoned:quarantine(self._binding[1])
   self._closed=True;self._release_lease()
 def __enter__(self):self._own();return self
 def __exit__(self,*args):self.close()
