"""Bounded exact memoization of comparison geometry, never physical ticks.
Key is exact input bytes/dtype/shape plus immutable map identities, held by
cache values. No shared mutable memory, cross-owner state, or replay skip.
"""
from collections import OrderedDict
from contextlib import contextmanager
from time import perf_counter_ns
import numpy as np

def _key(x):
 a=np.ascontiguousarray(x);return (a.dtype.str,a.shape,a.tobytes())

def _frozen(x):
 if isinstance(x,np.ndarray):
  y=x.copy();y.flags.writeable=False;return y
 if isinstance(x,dict):return {k:_frozen(v) for k,v in x.items()}
 if isinstance(x,tuple):return tuple(_frozen(v) for v in x)
 return x

class PackCache:
 def __init__(self,fn,max_entries=8):
  if not 1<=max_entries<=32:raise ValueError('bounded cache')
  self.fn=fn;self.max_entries=max_entries;self.cache=OrderedDict();self.hits=self.misses=self.math_ns=self.total_ns=0
 def __call__(self,g,alpha,branch,ff,contacts,weights,maps):
  t=perf_counter_ns();k=(tuple((name,id(m)) for name,m in maps.items()),tuple(_key(x) for x in (g,alpha,branch,ff,contacts,weights)))
  if k in self.cache:
   self.hits+=1;self.cache.move_to_end(k);v=self.cache[k][1]
  else:
   self.misses+=1;s=perf_counter_ns();v=_frozen(self.fn(g,alpha,branch,ff,contacts,weights,maps));self.math_ns+=perf_counter_ns()-s
   self.cache[k]=(tuple(maps.values()),v)
   while len(self.cache)>self.max_entries:self.cache.popitem(last=False)
  self.total_ns+=perf_counter_ns()-t
  return v
 def stats(self):return dict(hits=self.hits,misses=self.misses,math_ns=self.math_ns,total_ns=self.total_ns,entries=len(self.cache),key_bytes=sum(sum(len(x[2]) for x in k[1]) for k in self.cache))

@contextmanager
def scoped_pack_cache(max_entries=8):
 import receiver_adapter
 old=receiver_adapter.receiver_pack;cache=PackCache(old,max_entries);receiver_adapter.receiver_pack=cache
 try:yield cache
 finally:receiver_adapter.receiver_pack=old;cache.cache.clear()
