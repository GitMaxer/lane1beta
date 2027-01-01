"""Explicit prepared immutable buffers for repeated detached score reads."""
from typing import NamedTuple
import hashlib, warnings, weakref
import torch
from native_flat_scope import require,t_sha
from transition_base_scores import private_scores
from layered_projector import Layer,Private,merge
class _Snapshot(NamedTuple):
    base_sha:str;shared_sha:str;private_sha:str;generation:int
    owner:object;key:str;digest:str
    base_blob:bytes;cols_blob:bytes;values_blob:bytes;n:int
class Prepared:
    __slots__=('__weakref__',)
    @property
    def logical_bytes(self):
        p=_REGISTRY.get(self);require(p is not None,'registered prepared handle')
        return len(p.base_blob)+len(p.cols_blob)+len(p.values_blob)
_REGISTRY=weakref.WeakKeyDictionary()
def blob(t):
    return t.detach().contiguous().numpy().tobytes()
class PreparedBase:
    __slots__=('__weakref__',)
_BASE_REGISTRY=weakref.WeakKeyDictionary()
def prepare_base(base):
    require(base.shape==(256,50257)and base.dtype==torch.float32 and base.device.type=='cpu'and base.is_contiguous(),'fixed exact compact source')
    bs=t_sha(base);b0=blob(base)
    require(t_sha(base)==bs and blob(base)==b0,'exact detached captured base')
    h=PreparedBase();_BASE_REGISTRY[h]=(bs,b0);return h
def prepare_shared(base_handle,shared,private,owner,key,digest):
    require(type(base_handle)is PreparedBase and base_handle in _BASE_REGISTRY,'registered immutable common base')
    bs,b0=_BASE_REGISTRY[base_handle];shared.check(bs);private.check(owner,key,digest,shared)
    c,v=merge(shared.columns,shared.values,private.columns,private.values)
    cb,vb=blob(c),blob(v)
    shared.check(bs);private.check(owner,key,digest,shared)
    handle=Prepared();_REGISTRY[handle]=_Snapshot(bs,shared.sha,private.sha,shared.generation,owner,key,digest,b0,cb,vb,len(c));return handle
def prepare(base,shared,private,owner,key,digest):
    return prepare_shared(prepare_base(base),shared,private,owner,key,digest)
def unique_logical_bytes(handles):
    seen={};require(all(type(h)is Prepared and h in _REGISTRY for h in handles),'registered immutable handles')
    for h in handles:
        p=_REGISTRY[h]
        for a in (p.base_blob,p.cols_blob,p.values_blob):seen[id(a)]=len(a)
    return sum(seen.values())
def same(p,receipt):
    return (type(receipt)is tuple and len(receipt)==5 and receipt[0]is p.owner and receipt[1:]==(p.key,p.digest,p.generation,p.shared_sha))
def score(handle,read,supplier):
    require(type(handle)is Prepared and handle in _REGISTRY,'registered immutable prepared handle')
    p=_REGISTRY[handle]
    require(type(p)is _Snapshot and type(p.base_blob)is bytes and type(p.cols_blob)is bytes and type(p.values_blob)is bytes and type(p.n)is int and 0<=p.n<=4096 and len(p.base_blob)==256*50257*4 and len(p.cols_blob)==p.n*8 and len(p.values_blob)==516*p.n*4,'canonical immutable prepared snapshot')
    require(same(p,supplier()),'current external source receipt before detached scoring')
    # No alias escapes; no external callbacks occur while the scoped views exist.
    # Torch exposes writable aliases of Python bytes; this audited path only reads.
    with warnings.catch_warnings():
      warnings.filterwarnings('ignore',message='The given buffer is not writable')
      v=torch.frombuffer(p.base_blob,dtype=torch.float32).reshape(256,50257)
      cols=torch.frombuffer(p.cols_blob,dtype=torch.int64) if p.n else torch.empty(0,dtype=torch.int64)
      vals=torch.frombuffer(p.values_blob,dtype=torch.float32).reshape(516,p.n) if p.n else torch.empty((516,0),dtype=torch.float32)
      z=private_scores(read,v,cols,vals,16)
    del v,cols,vals
    require(_REGISTRY.get(handle)is p and same(p,supplier()),'current external source receipt after detached scoring')
    return z
