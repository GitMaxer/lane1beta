"""Bounded reusable source view, never caches HKB result/fact authority."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_source_ingress_hkb_p276.ingress import Receipt,verified_view
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import input_pin
@dataclass(frozen=True,slots=True)
class Entry:
 receipt:Receipt
 ids:tuple[int,...]
 shape:tuple[int,int]
 raw:bytes
 sha:str
class SourceCache:
 def __init__(self,owner,capacity=256):
  if type(owner) is not str or not owner or type(capacity) is not int or not 1<=capacity<=4096:raise ValueError('bounded owner cache')
  self.owner=owner;self.capacity=capacity;self._entries=OrderedDict()
 def _check(self,r,text,ids,owner,kw):
  if type(r) is not Receipt or owner!=self.owner or sha256(text.encode()).hexdigest()!=r.source_sha or kw['source_pin']!=r.source_sha or kw['tokenizer_pin']!=r.tokenizer_pin or kw['operator_pin']!=r.operator_pin or kw['expected_view']!=r.view_sha:raise ValueError('foreign or stale ingress')
  ids=tuple(ids)
  if any(type(i) is not int or i<0 for i in ids):raise ValueError('invalid observed ids')
  return ids
 def get(self,r,text,ids,*,owner,**kw):
  ids=self._check(r,text,ids,owner,kw);e=self._entries.get(r)
  if e is None:return None
  if e.receipt!=r or e.ids!=ids or len(e.shape)!=2 or e.shape!=(len(ids),64) or len(e.raw)!=len(ids)*64*4 or sha256(e.raw).hexdigest()!=e.sha:raise ValueError('altered source cache')
  v=np.frombuffer(e.raw,dtype='<f4').reshape(e.shape)
  if input_pin(v,r.spans)!=r.view_sha:raise ValueError('altered source view')
  self._entries.move_to_end(r);return v,r.spans
 def read(self,r,text,ids,*,owner,**kw):
  ids=self._check(r,text,ids,owner,kw);hit=self.get(r,text,ids,owner=owner,**kw)
  if hit is not None:return hit,True
  v,s=verified_view(r,text,ids,**kw);raw=v.astype('<f4',copy=False).tobytes();e=Entry(r,ids,v.shape,raw,sha256(raw).hexdigest());self._entries[r]=e;self._entries.move_to_end(r)
  while len(self._entries)>self.capacity:self._entries.popitem(last=False)
  return (np.frombuffer(raw,dtype='<f4').reshape(v.shape),s),False
 def clear(self):self._entries.clear()
