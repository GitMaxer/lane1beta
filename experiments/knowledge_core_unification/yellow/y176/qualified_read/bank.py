"""Portable packed-only storage; caller must prove native authority."""
from dataclasses import dataclass
from types import MappingProxyType
import asyncio,threading,hashlib,math
import numpy as np
from .codec import Binding,PackedDelta,pack,valid_sha,D
def req(v,m):
 if not v:raise ValueError(m)
def task():
 try:return asyncio.current_task()
 except RuntimeError:return None
def sha(x):return hashlib.sha256(x).hexdigest()
ZERO=bytes(4*D);ZERO_SHA=sha(ZERO)
@dataclass(frozen=True,slots=True)
class Record:
 binding:Binding
 packed:PackedDelta|None
 zero_mask:bytes|None
 original_sha:str
 exact:bool
 seal:str
 def decode(self):
  self.binding.validate()
  req(valid_sha(self.original_sha)and type(self.exact)is bool,"original digest")
  d=self.packed
  if d is None:
   req(self.exact,"zero correction proof")
   mask=self.zero_mask
   if mask is None:v=np.frombuffer(ZERO,np.float32);identity="zero"
   else:
    req(type(mask)is bytes and len(mask)==(D+7)//8 and (mask[-1]&((1<<(8-D%8))-1))==0,"bounded signed-zero mask")
    bits=np.unpackbits(np.frombuffer(mask,np.uint8))[:D];v=(bits.astype(np.uint32)<<31).view(np.float32);v.setflags(write=False);identity="signed-zero:"+sha(mask)
   err=0.
  else:
   req(self.zero_mask is None and type(d)is PackedDelta and d.binding==self.binding,"typed packed correction");v=d.decode();err=d.error_bound;identity=d.digest
  req(self.seal==seal(self.binding,identity,self.original_sha,self.exact),"packed-only identity digest")
  req((sha(v.tobytes())==self.original_sha)==self.exact,"exactness metadata differs")
  return v,err,self.exact
def seal(b,identity,original,exact):
 import json
 return sha(json.dumps([b.row,b.source,b.source_digest,b.fact_digest,identity,original,exact],ensure_ascii=True,separators=(",",":")).encode())
def build_record(binding,original,mode):
 original=np.asarray(original,dtype=np.float32);req(original.shape==(D,)and np.isfinite(original).all(),"actual finite source correction")
 h=sha(original.tobytes())
 # Preserve IEEE signed zero exactly using one bit per coordinate.
 mask=None
 if not np.count_nonzero(original):
  d=None
  if np.signbit(original).any():mask=np.packbits(np.signbit(original)).tobytes()
  identity="zero"if mask is None else "signed-zero:"+sha(mask)
 else:
  d=pack(binding,original,mode);identity=d.digest
 exact=d is None or sha(d.decode().tobytes())==h
 r=Record(binding,d,mask,h,exact,seal(binding,identity,h,exact));r.decode();return r
class Bank:
 def __init__(self,owner,revision,epochs,rows,*,max_records=32768,max_bytes=64<<20):
  req(owner is not None and valid_sha(revision)and type(epochs)is tuple and 0<len(epochs)<=32 and all(type(e)is int and e>=0 for e in epochs),"bounded owner seal")
  req(type(max_records)is int and 0<max_records<=32768 and type(max_bytes)is int and 0<max_bytes<=64<<20,"bounded capacity")
  entries={};total=0
  for r in rows:
   req(type(r)is Record and r.binding.row not in entries and len(entries)<max_records,"duplicate or capacity");r.decode()
   total+=(len(r.zero_mask)if r.zero_mask is not None else 0)if r.packed is None else r.packed.body_bytes()
   req(total<=max_bytes,"packed payload capacity")
   entries[r.binding.row]=r
  self._entries=MappingProxyType(entries);self._owner=owner;self._revision=revision;self._epochs=epochs;self._thread=threading.current_thread();self._task=task();self._closed=False;self._payload=total
 @property
 def payload_bytes(self):return self._payload
 def _local(self):return not self._closed and threading.current_thread()is self._thread and task()is self._task
 def lookup(self,owner,revision,epochs,binding):
  if not self._local() or owner is not self._owner or revision!=self._revision or epochs!=self._epochs or type(binding)is not Binding:return None
  r=self._entries.get(binding.row)
  if r is None or r.binding!=binding:return None
  return r.decode()
 def close(self):
  req(self._local(),"foreign or expired bank");self._closed=True;self._entries=MappingProxyType({});self._owner=None;self._payload=0

# Explicit snapshot export of immutable metadata/bytes only.
def export_records(bank,owner,revision,epochs):
 req(type(bank)is Bank and bank._local() and bank._owner is owner and bank._revision==revision and bank._epochs==epochs,"stale or foreign snapshot owner")
 return tuple(bank._entries[k]for k in sorted(bank._entries))
