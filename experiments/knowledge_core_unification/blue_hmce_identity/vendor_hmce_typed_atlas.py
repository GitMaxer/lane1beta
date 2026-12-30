"""HMCE detached typed hybrid knowledge atlas, source evidence not truth.

Opaque identity anchors are immutable; categorical B, typed parameter A,
event/edge claims and optional numerical coordinate blocks are independent.
No native hooks, target inference, external authorization or persistence claim.
Local owner handles/immutable receipts are a process-local research contract.
"""
from __future__ import annotations
import asyncio, hashlib, json, math, os, threading
from dataclasses import dataclass
from typing import Literal
import numpy as np


def require(c,msg):
 if not c:raise ValueError(msg)

def valid_name(x):
 return type(x)is str and 0<len(x.encode('utf-8'))<=256 and '\x00' not in x

def names(*xs):return all(valid_name(x)for x in xs)

def sha(x):return hashlib.sha256(x).hexdigest()

def task():
 try:return asyncio.current_task()
 except RuntimeError:return None

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')

@dataclass(frozen=True,eq=False)
class Owner:
 namespace:str
 def __post_init__(self):require(valid_name(self.namespace),'owner namespace')

@dataclass(frozen=True,eq=False)
class Anchor:
 namespace:str
 opaque_id:str
 digest:str

@dataclass(frozen=True)
class CategorySpec:
 axis:str
 exclusive:bool=False
 def __post_init__(self):require(valid_name(self.axis)and type(self.exclusive)is bool,'categorical axis')

@dataclass(frozen=True)
class ParameterSpec:
 axis:str
 dtype:Literal['int64','float64']
 unit:str
 minimum:int|float
 maximum:int|float
 def __post_init__(self):
  require(names(self.axis,self.unit)and self.dtype in ('int64','float64')and self.accepts(self.minimum,check_bounds=False)and self.accepts(self.maximum,check_bounds=False)and self.minimum<=self.maximum,'typed parameter schema')
 def accepts(self,v,check_bounds=True):
  if self.dtype=='int64':ok=type(v)is int and -(1<<63)<=v<(1<<63)
  else:ok=type(v)is float and math.isfinite(v)
  return ok and (not check_bounds or self.minimum<=v<=self.maximum)

@dataclass(frozen=True)
class EventSpec:
 predicate:str
 roles:tuple[str,...]
 context_axes:tuple[str,...]=()
 def __post_init__(self):require(valid_name(self.predicate)and type(self.roles)is tuple and 2<=len(self.roles)<=8 and names(*self.roles)and len(set(self.roles))==len(self.roles)and type(self.context_axes)is tuple and len(self.context_axes)<=8 and names(*self.context_axes) and len(set(self.context_axes))==len(self.context_axes),'ordered event/context schema')

@dataclass(frozen=True)
class Limits:
 identities:int=4096
 sources:int=4096
 revisions:int=8192
 source_bytes:int=8*1024*1024
 evidence_per_source:int=64
 active_evidence:int=32768
 index_keys:int=65536
 index_refs:int=131072
 blocks:int=8192
 block_keys:int=16384
 coordinates:int=262144
 block_width:int=256
 def __post_init__(self):
  hard=(65536,65536,131072,128*1024*1024,256,262144,524288,1048576,65536,131072,4194304,256)
  require(all(type(v)is int and 1<=v<=m for v,m in zip(vars(self).values(),hard)),'bounded atlas allocation limits')

@dataclass(frozen=True)
class Span:
 start:int
 end:int
 literal:bytes
 def is_exact(self,raw):
  return type(self.start)is int and type(self.end)is int and type(self.literal)is bytes and 0<=self.start<self.end<=len(raw) and self.literal==raw[self.start:self.end] and bool(self.literal)

@dataclass(frozen=True)
class IdentityWitness:
 anchor:Anchor
 span:Span

@dataclass(frozen=True)
class Category:
 anchor:Anchor
 axis:str
 label:str
 present:bool
 witness:Span

@dataclass(frozen=True)
class Parameter:
 anchor:Anchor
 axis:str
 unit:str
 low:int|float
 high:int|float
 witness:Span

@dataclass(frozen=True)
class Role:
 role:str
 anchor:Anchor
 span:Span

@dataclass(frozen=True)
class Context:
 axis:str
 label:str
 span:Span

@dataclass(frozen=True)
class Event:
 event_id:str
 predicate:str
 roles:tuple[Role,...]
 present:bool
 witness:Span
 contexts:tuple[Context,...]=()

@dataclass(frozen=True)
class Source:
 source_id:str
 revision:int
 group:str
 raw:bytes
 identities:tuple[IdentityWitness,...]
 observations:tuple[Category|Parameter|Event,...]
 medium:Literal['utf8','bytes']='utf8'

@dataclass(frozen=True,eq=False)
class Pin:
 owner:Owner
 source_id:str
 revision:int
 group:str
 raw_sha:str
 claim_sha:str

@dataclass(frozen=True)
class Entry:
 pin:Pin
 record:Source

@dataclass(frozen=True)
class Evidence:
 pin:Pin
 observation:IdentityWitness|Category|Parameter|Event

@dataclass(frozen=True)
class LabelState:
 label:str
 status:str
 present_groups:tuple[str,...]
 absent_groups:tuple[str,...]
 evidence:tuple[Evidence,...]

@dataclass(frozen=True)
class CategoryView:
 status:str
 labels:tuple[LabelState,...]
 def label(self,name):
  require(valid_name(name),'categorical label')
  return next((r for r in self.labels if r.label==name),LabelState(name,'unknown',(),(),()))

@dataclass(frozen=True)
class ParameterView:
 status:str
 unit:str|None
 dtype:str|None
 compatible_interval:tuple[int|float,int|float]|None
 evidence:tuple[Evidence,...]
 independent_groups:tuple[str,...]

@dataclass(frozen=True)
class EventVariant:
 predicate:str
 roles:tuple[tuple[str,Anchor],...]
 contexts:tuple[tuple[str,str],...]
 present:bool
 groups:tuple[str,...]
 evidence:tuple[Evidence,...]

@dataclass(frozen=True)
class EventView:
 status:str
 variants:tuple[EventVariant,...]

@dataclass(frozen=True)
class EdgeCandidate:
 event_id:str
 predicate:str
 from_role:str
 to_role:str
 target:Anchor
 contexts:tuple[tuple[str,str],...]
 status:str
 groups:tuple[str,...]
 evidence:tuple[Evidence,...]

@dataclass(frozen=True)
class EdgeView:
 status:str
 candidates:tuple[EdgeCandidate,...]

@dataclass(frozen=True)
class Block:
 anchor:Anchor
 kind:str
 axis:str
 version:int
 pin:Pin
 width:int
 values:bytes
 digest:str
 def vector(self):return np.frombuffer(self.values,dtype='<f4')

@dataclass(frozen=True)
class BlockView:
 status:str
 block:Block|None
 version:int|None=None

class Atlas:
 """Sparse current-evidence index and immutable history. One explicit owner.
 All mutations stage bounded structures before commit. No implicit aliasing.
 Same-group repeated sources are not independent. Queries never infer absence.
 """
 def __init__(self,owner,*,categories=(),parameters=(),events=(),limits=None):
  require(type(owner)is Owner,'exact owner handle');limits=Limits()if limits is None else limits;require(type(limits)is Limits,'typed limits')
  for seq,cls,key in ((categories,CategorySpec,'axis'),(parameters,ParameterSpec,'axis'),(events,EventSpec,'predicate')):
   require(type(seq)is tuple and len(seq)<=256 and all(type(x)is cls for x in seq)and len({getattr(x,key)for x in seq})==len(seq),'bounded unique immutable schema')
  self._owner=owner;self._execution=(os.getpid(),threading.get_ident(),task());self._limits=limits;self._active=True
  self._cat={x.axis:x for x in categories};self._param={x.axis:x for x in parameters};self._events={x.predicate:x for x in events};require(all(a in self._cat for x in events for a in x.context_axes),'event context must name registered categorical axis')
  self._anchors={};self._heads={};self._sources={};self._history=();self._index={};self._blocks={};self._block_versions={};self._raw_bytes=0;self.epoch=0
 def _check(self,owner):require(self._active and owner is self._owner and self._execution==(os.getpid(),threading.get_ident(),task()),'foreign/closed atlas owner')
 def close(self,owner):self._check(owner);self._active=False
 def _anchor(self,a):require(type(a)is Anchor and self._anchors.get(a.opaque_id)is a,'unknown/foreign identity anchor')
 def mint(self,owner,opaque_id):
  self._check(owner);require(valid_name(opaque_id),'opaque identity id')
  if opaque_id in self._anchors:return self._anchors[opaque_id]
  require(len(self._anchors)<self._limits.identities,'identity allocation cap')
  a=Anchor(owner.namespace,opaque_id,sha(canonical(['HMCE.identity.v1',owner.namespace,opaque_id])));self._anchors={**self._anchors,opaque_id:a};self.epoch+=1;return a
 def _span(self,s,raw,medium):
  require(type(s)is Span and s.is_exact(raw),'exact source literal byte span')
  if medium=='utf8':s.literal.decode('utf-8','strict')
 def _validate_source(self,r):
  require(type(r)is Source and names(r.source_id,r.group)and type(r.revision)is int and 0<=r.revision<(1<<31)and type(r.medium)is str and r.medium in ('utf8','bytes')and type(r.raw)is bytes and 0<len(r.raw)<=65536 and type(r.identities)is tuple and type(r.observations)is tuple and 0<len(r.identities)<=self._limits.evidence_per_source and len(r.identities)+len(r.observations)<=self._limits.evidence_per_source,'bounded typed source record')
  if r.medium=='utf8':r.raw.decode('utf-8','strict')
  witnesses=set()
  for i in r.identities:
   require(type(i)is IdentityWitness,'typed identity occurrence');self._anchor(i.anchor);self._span(i.span,r.raw,r.medium)
   key=(i.anchor,i.span);require(key not in witnesses and all(i.span.end<=s.start or s.end<=i.span.start for _,s in witnesses),'duplicate/overlapping identity occurrence');witnesses.add(key)
  known={a for a,_ in witnesses};seen=set()
  for o in r.observations:
   require(type(o) in (Category,Parameter,Event),'typed source evidence');self._span(o.witness,r.raw,r.medium)
   if type(o)is Category:
    self._anchor(o.anchor);require(o.anchor in known and valid_name(o.axis)and o.axis in self._cat and valid_name(o.label)and type(o.present)is bool,'observed categorical identity/axis/label')
   elif type(o)is Parameter:
    self._anchor(o.anchor);require(names(o.axis,o.unit),'typed parameter axis/unit');spec=self._param.get(o.axis);require(o.anchor in known and spec is not None and o.unit==spec.unit and spec.accepts(o.low)and spec.accepts(o.high)and o.low<=o.high,'typed observed parameter identity/unit/range')
   else:
    require(names(o.event_id,o.predicate),'typed event id/predicate');spec=self._events.get(o.predicate);require(valid_name(o.event_id)and spec is not None and type(o.present)is bool and type(o.roles)is tuple and len(o.roles)==len(spec.roles)and all(type(x)is Role for x in o.roles)and tuple(x.role for x in o.roles)==spec.roles,'ordered observed event roles')
    require(len({x.span for x in o.roles})==len(o.roles),'ambiguous repeated role occurrence')
    for x in o.roles:self._anchor(x.anchor);self._span(x.span,r.raw,r.medium);require((x.anchor,x.span)in witnesses,'role requires independently supplied exact identity occurrence')
    require(type(o.contexts)is tuple and all(type(x)is Context for x in o.contexts)and tuple(x.axis for x in o.contexts)==spec.context_axes and all(valid_name(x.label)for x in o.contexts),'ordered observed event context')
    for x in o.contexts:self._span(x.span,r.raw,r.medium)
   require(o not in seen,'duplicate observation in source revision');seen.add(o)
 def _claim_digest(self,r):
  def span(s):return [s.start,s.end,s.literal.hex()]
  def obs(o):
   if type(o)is Category:return ['B',o.anchor.digest,o.axis,o.label,o.present,span(o.witness)]
   if type(o)is Parameter:return ['A',o.anchor.digest,o.axis,o.unit,type(o.low).__name__,o.low.hex() if type(o.low)is float else o.low,o.high.hex() if type(o.high)is float else o.high,span(o.witness)]
   return ['event',o.event_id,o.predicate,[[x.role,x.anchor.digest,span(x.span)]for x in o.roles],[[x.axis,x.label,span(x.span)]for x in o.contexts],o.present,span(o.witness)]
  return sha(canonical(['HMCE.source.claim.v1',self._owner.namespace,r.source_id,r.revision,r.group,r.medium,sha(r.raw),[[x.anchor.digest,span(x.span)]for x in r.identities],[obs(x)for x in r.observations]]))
 def _keys(self,o):
  if type(o)is IdentityWitness:return (('identity',o.anchor),)
  if type(o)is Category:return (('category',o.anchor,o.axis),)
  if type(o)is Parameter:return (('parameter',o.anchor,o.axis),)
  return (('event',o.event_id),)+tuple(('edge',o.predicate,r.role,r.anchor)for r in o.roles)
 def _stage_index(self,old,new):
  staged=dict(self._index)
  if old is not None:
   for o in old.record.identities+old.record.observations:
    for k in self._keys(o):
     kept=tuple(e for e in staged.get(k,())if e.pin is not old.pin)
     if kept:staged[k]=kept
     else:staged.pop(k,None)
  if new is not None:
   for o in new.record.identities+new.record.observations:
    e=Evidence(new.pin,o)
    for k in self._keys(o):staged[k]=staged.get(k,())+(e,)
  require(len(staged)<=self._limits.index_keys and sum(map(len,staged.values()))<=self._limits.index_refs,'sparse evidence index allocation cap')
  return staged
 def register(self,owner,r,*,expected_prior=None):
  self._check(owner);self._validate_source(r);prior=self._heads.get(r.source_id);old=self._sources.get(r.source_id)
  if prior is not None and old is not None and type(expected_prior)is int and expected_prior==prior.pin.revision and r==old.record:return old.pin # exact current replay, no mutation
  if prior is None:require(expected_prior is None and r.revision==0 and len(self._heads)<self._limits.sources,'new source must begin at revision0')
  else:require(type(expected_prior)is int and expected_prior==prior.pin.revision and r.revision==prior.pin.revision+1 and r.group==prior.pin.group,'stale/conflicting source revision or independence group')
  require(len(self._history)<self._limits.revisions and self._raw_bytes+len(r.raw)<=self._limits.source_bytes,'source history allocation cap')
  pin=Pin(owner,r.source_id,r.revision,r.group,sha(r.raw),self._claim_digest(r));new=Entry(pin,r)
  sources={**self._sources,r.source_id:new};require(sum(len(e.record.identities)+len(e.record.observations)for e in sources.values())<=self._limits.active_evidence,'active evidence allocation cap')
  index=self._stage_index(old,new);heads={**self._heads,r.source_id:new};history=self._history+(new,)
  self._index=index;self._sources=sources;self._heads=heads;self._history=history;self._raw_bytes+=len(r.raw);self.epoch+=1;return pin
 def current(self,owner,pin):
  self._check(owner);return type(pin)is Pin and pin.owner is owner and pin.source_id in self._sources and self._sources[pin.source_id].pin is pin
 def revoke(self,owner,pin):
  self._check(owner);require(self.current(owner,pin),'stale/foreign source revocation');old=self._sources[pin.source_id];index=self._stage_index(old,None);sources=dict(self._sources);del sources[pin.source_id];self._sources=sources;self._index=index;self.epoch+=1
 def source_history(self,owner,source_id):self._check(owner);require(valid_name(source_id),'source id');return tuple((e,self.current(owner,e.pin))for e in self._history if e.pin.source_id==source_id)
 def identity_evidence(self,owner,a):self._check(owner);self._anchor(a);return self._index.get(('identity',a),())
 def category(self,owner,a,axis):
  self._check(owner);self._anchor(a);require(valid_name(axis),'axis');spec=self._cat.get(axis)
  if spec is None:return CategoryView('unknown_schema',())
  rows=self._index.get(('category',a,axis),());labels={}
  for e in rows:labels.setdefault(e.observation.label,[]).append(e)
  out=[]
  for name,ev in sorted(labels.items()):
   pos=tuple(sorted({e.pin.group for e in ev if e.observation.present}));neg=tuple(sorted({e.pin.group for e in ev if not e.observation.present}));status='conflict'if pos and neg else 'observed'if pos else'explicit_absence';out.append(LabelState(name,status,pos,neg,tuple(ev)))
  exclusive_conflict=spec.exclusive and sum(bool(r.present_groups)for r in out)>1
  if exclusive_conflict:out=[LabelState(r.label,'conflict'if r.present_groups else r.status,r.present_groups,r.absent_groups,r.evidence)for r in out]
  conflict=any(r.status=='conflict'for r in out)or exclusive_conflict
  return CategoryView('conflict'if conflict else'observed'if any(r.present_groups for r in out)else'explicit_absence'if out else'unknown',tuple(out))
 def parameter(self,owner,a,axis):
  self._check(owner);self._anchor(a);require(valid_name(axis),'axis');spec=self._param.get(axis)
  if spec is None:return ParameterView('unknown_schema',None,None,None,(),())
  rows=self._index.get(('parameter',a,axis),())
  if not rows:return ParameterView('unknown',spec.unit,spec.dtype,None,(),())
  lo=max(e.observation.low for e in rows);hi=min(e.observation.high for e in rows);groups=tuple(sorted({e.pin.group for e in rows}));return ParameterView('conflict'if lo>hi else'observed',spec.unit,spec.dtype,None if lo>hi else(lo,hi),rows,groups)
 def event(self,owner,event_id):
  self._check(owner);require(valid_name(event_id),'event id');rows=self._index.get(('event',event_id),());variants={}
  for e in rows:
   o=e.observation;key=(o.predicate,tuple((r.role,r.anchor)for r in o.roles),tuple((c.axis,c.label)for c in o.contexts),o.present);variants.setdefault(key,[]).append(e)
  out=tuple(EventVariant(p,roles,contexts,present,tuple(sorted({e.pin.group for e in es})),tuple(es))for(p,roles,contexts,present),es in variants.items());return EventView('unknown'if not out else'conflict'if len(out)>1 else'observed'if out[0].present else'explicit_absence',out)
 def edge(self,owner,predicate,from_role,a,to_role,*,contexts=None):
  self._check(owner);self._anchor(a);require(names(predicate,from_role,to_role)and from_role!=to_role,'typed edge roles');spec=self._events.get(predicate)
  if spec is None or from_role not in spec.roles or to_role not in spec.roles:return EdgeView('unknown_schema',())
  if contexts is not None:require(type(contexts)is tuple and all(type(x)is tuple and len(x)==2 and names(*x)for x in contexts)and tuple(x[0]for x in contexts)==spec.context_axes,'explicit ordered context filter')
  rows=self._index.get(('edge',predicate,from_role,a),());event_ids=tuple(dict.fromkeys(e.observation.event_id for e in rows));out=[]
  for eid in event_ids:
   ev=self.event(owner,eid)
   for v in ev.variants:
    if v.predicate!=predicate or contexts is not None and v.contexts!=contexts:continue
    roles=dict(v.roles)
    if roles.get(from_role)is not a:continue
    out.append(EdgeCandidate(eid,predicate,from_role,to_role,roles[to_role],v.contexts,'conflict'if ev.status=='conflict'else'observed'if v.present else'explicit_absence',v.groups,v.evidence))
  status='unknown'if not out else'conflict'if any(r.status=='conflict'for r in out)else'observed'if any(r.status=='observed'for r in out)else'explicit_absence'
  return EdgeView(status,tuple(out))
 def _block_source(self,owner,a,kind,axis,pin):
  self._anchor(a);require(kind in ('category','parameter','event')and valid_name(axis)and self.current(owner,pin),'current coordinate source receipt');r=self._sources[pin.source_id].record
  def matching(o):
   if kind=='category':return type(o)is Category and o.anchor is a and o.axis==axis and o.present
   if kind=='parameter':return type(o)is Parameter and o.anchor is a and o.axis==axis
   return type(o)is Event and o.event_id==axis and o.present and any(x.anchor is a for x in o.roles)
  require(any(matching(o)for o in r.observations),'coordinate source must witness its specific typed block')
 def _block_update(self,a,kind,axis,pin,version,x):
  key=(a,kind,axis,pin.source_id);width=len(x);values=x.astype('<f4',copy=False).tobytes();digest=sha(canonical(['HMCE.block.v1',a.digest,kind,axis,version,pin.source_id,pin.revision,pin.raw_sha,pin.claim_sha,width])+values)
  block=Block(a,kind,axis,version,pin,width,values,digest);staged={**self._blocks,key:block};versions={**self._block_versions,key:version};require(len(staged)<=self._limits.blocks and len(versions)<=self._limits.block_keys and sum(b.width for b in staged.values())<=self._limits.coordinates,'variable coordinate allocation cap');self._blocks=staged;self._block_versions=versions;self.epoch+=1;return block
 def set_block(self,owner,a,kind,axis,pin,x,*,expected_version=None):
  self._check(owner);self._block_source(owner,a,kind,axis,pin);last=self._block_versions.get((a,kind,axis,pin.source_id));require((last is None and expected_version is None)or(last is not None and type(expected_version)is int and expected_version==last),'stale coordinate block version')
  require(type(x)is np.ndarray and x.dtype==np.float32 and x.ndim==1 and 1<=len(x)<=self._limits.block_width and np.isfinite(x).all()and np.max(np.abs(x))<=1e6,'bounded finite float32 coordinate block');return self._block_update(a,kind,axis,pin,0 if last is None else last+1,x.copy())
 def block(self,owner,a,kind,axis,*,source_id=None):
  self._check(owner);self._anchor(a);require(kind in ('category','parameter','event')and valid_name(axis)and(source_id is None or valid_name(source_id)),'typed block key')
  if source_id is not None:
   key=(a,kind,axis,source_id);b=self._blocks.get(key);last=self._block_versions.get(key);return (BlockView('reclaimed',None,last)if last is not None else BlockView('unknown',None))if b is None else BlockView('observed',b,b.version)if self.current(owner,b.pin)else BlockView('stale',None,b.version)
  rows=[b for k,b in self._blocks.items()if k[:3]==(a,kind,axis)];current=[b for b in rows if self.current(owner,b.pin)]
  prior=[v for k,v in self._block_versions.items()if k[:3]==(a,kind,axis)]
  return BlockView('observed',current[0],current[0].version)if len(current)==1 else BlockView('ambiguous',None)if current else BlockView('stale',None,rows[0].version if len(rows)==1 else None)if rows else BlockView('reclaimed',None,prior[0]if len(prior)==1 else None)if prior else BlockView('unknown',None)
 def transform(self,owner,a,kind,axis,matrix,*,expected_version,source_id=None):
  self._check(owner);v=self.block(owner,a,kind,axis,source_id=source_id);require(v.status=='observed'and type(expected_version)is int and expected_version==v.block.version,'unknown/stale block/transform version');b=v.block;self._block_source(owner,a,kind,axis,b.pin)
  require(type(matrix)is np.ndarray and matrix.dtype==np.float64 and matrix.shape==(b.width,b.width)and np.isfinite(matrix).all()and np.max(np.abs(matrix))<=1.000001,'bounded local orthogonal transform');require(np.allclose(matrix.T@matrix,np.eye(b.width),rtol=0.,atol=1e-10),'nonorthogonal local transform')
  x=b.vector().astype(np.float64);y=(matrix@x).astype(np.float32);require(np.isfinite(y).all()and abs(float(np.linalg.norm(y.astype(np.float64))-np.linalg.norm(x)))<=2e-7*max(1.,float(np.linalg.norm(x)))and np.max(np.abs(y))<=1e6,'represented transform norm/range');return self._block_update(a,kind,axis,b.pin,b.version+1,y)
 def reclaim_stale_block(self,owner,a,kind,axis,source_id,*,expected_version):
  # Explicit stale-only capacity reclamation; evidence/history remain intact.
  self._check(owner);self._anchor(a);require(kind in ('category','parameter','event')and names(axis,source_id),'typed coordinate key');key=(a,kind,axis,source_id);b=self._blocks.get(key)
  require(b is not None and type(expected_version)is int and expected_version==b.version and not self.current(owner,b.pin),'cannot reclaim current/unknown/version-mismatched block')
  staged=dict(self._blocks);del staged[key];self._blocks=staged;self.epoch+=1;return b.width
 def allocation(self,owner):
  self._check(owner);return dict(identities=len(self._anchors),active_sources=len(self._sources),source_heads=len(self._heads),revisions=len(self._history),source_bytes=self._raw_bytes,index_keys=len(self._index),index_refs=sum(map(len,self._index.values())),blocks=len(self._blocks),block_keys=len(self._block_versions),block_tombstones=len(self._block_versions)-len(self._blocks),coordinates=sum(b.width for b in self._blocks.values()),stale_blocks=sum(not self.current(owner,b.pin)for b in self._blocks.values()),epoch=self.epoch)
