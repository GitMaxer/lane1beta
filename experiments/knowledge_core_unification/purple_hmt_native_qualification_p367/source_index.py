"""P371: authoritative sparse source CSR, independent of harmonic geometry.
Exact binary address overlap, not knowledge truth or semantic nearest-neighbor.
Reference immutable owner-local index. Candidate ranking uses token ID on ties.
"""
from dataclasses import dataclass,field
import numpy as np
from operator import index
from ziwago.core import harmonic_microzones as h

@dataclass(frozen=True)
class SourceIndex:
 ids:np.ndarray
 bins:np.ndarray
 offsets:np.ndarray
 rows:np.ndarray
 _issued:tuple|None=field(default=None,init=False,repr=False,compare=False)
 def current(self):
  return self._issued is not None and all(a is b for a,b in zip(self._issued,(self.ids,self.bins,self.offsets,self.rows),strict=True))
 def _verify(self):
  if not self.current():raise ValueError('unissued source index')
 @classmethod
 def build(cls,table):
  if type(table) is not h.NativeMicrozoneTable:raise ValueError('native source table required')
  raw=[]
  for item in table.token_ids:
   if isinstance(item,(bool,np.bool_)):raise ValueError('exact token identity')
   try:i=index(item)
   except TypeError as exc:raise ValueError('exact token identity') from exc
   if not 0<=i<=np.iinfo(np.int64).max:raise ValueError('exact token identity')
   raw.append(i)
  ids=np.asarray(raw,dtype=np.int64);b=np.array(h._canonical_bins(table.bins),dtype=np.uint8,copy=True)
  if b.ndim!=3 or len(ids)!=len(b) or len(np.unique(ids))!=len(ids) or ids.ndim!=1:raise ValueError('unique exact token addresses')
  n=len(ids);keys=(b.astype(np.int32)+np.arange(8,dtype=np.int32)[None,:,None]*256).ravel();rows=np.repeat(np.arange(n,dtype=np.int32),40)
  order=np.argsort(keys,kind='stable');counts=np.bincount(keys,minlength=2048);offsets=np.concatenate(([0],np.cumsum(counts))).astype(np.int64);rows=rows[order]
  # Immutable bytes backing: ndarray.setflags(write=True) cannot reopen it.
  def freeze(x):return np.frombuffer(x.tobytes(),dtype=x.dtype).reshape(x.shape)
  arrays=tuple(freeze(x) for x in (ids,b,offsets,rows))
  result=cls(*arrays);object.__setattr__(result,'_issued',arrays);return result
 def score(self,bins):
  self._verify()
  x=h._canonical_bins(bins)
  if x.shape!=(8,5):raise ValueError('one exact source row required')
  keys=(x.astype(np.int32)+np.arange(8,dtype=np.int32)[:,None]*256).ravel()
  parts=[self.rows[self.offsets[k]:self.offsets[k+1]] for k in keys]
  return np.bincount(np.concatenate(parts),minlength=len(self.ids)).astype(np.int16)
 def rank(self,scores,k):
  self._verify()
  scores=np.asarray(scores)
  if scores.shape!=(len(self.ids),) or scores.dtype.kind not in 'iuf' or not np.isfinite(scores).all() or type(k)is not int or not 1<=k<=len(self.ids):raise ValueError('complete score vector and valid k')
  order=~scores if scores.dtype.kind in 'iu' else -scores
  return np.lexsort((self.ids,order))[:k]
