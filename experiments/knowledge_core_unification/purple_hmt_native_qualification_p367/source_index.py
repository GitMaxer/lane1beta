"""P371: authoritative sparse source CSR, independent of harmonic geometry.
Exact binary address overlap, not knowledge truth or semantic nearest-neighbor.
Reference immutable owner-local index. Candidate ranking uses token ID on ties.
"""
from dataclasses import dataclass
import numpy as np
from ziwago.core import harmonic_microzones as h

@dataclass(frozen=True)
class SourceIndex:
 ids:np.ndarray
 bins:np.ndarray
 offsets:np.ndarray
 rows:np.ndarray
 @classmethod
 def build(cls,table):
  ids=np.asarray(table.token_ids,dtype=np.int64);b=np.array(h._canonical_bins(table.bins),dtype=np.uint8,copy=True)
  if len(ids)!=len(b) or len(np.unique(ids))!=len(ids) or ids.ndim!=1:raise ValueError('unique exact token addresses')
  n=len(ids);keys=(b.astype(np.int32)+np.arange(8,dtype=np.int32)[None,:,None]*256).ravel();rows=np.repeat(np.arange(n,dtype=np.int32),40)
  order=np.argsort(keys,kind='stable');counts=np.bincount(keys,minlength=2048);offsets=np.concatenate(([0],np.cumsum(counts))).astype(np.int64);rows=rows[order]
  # Immutable bytes backing: ndarray.setflags(write=True) cannot reopen it.
  def freeze(x):return np.frombuffer(x.tobytes(),dtype=x.dtype).reshape(x.shape)
  return cls(*(freeze(x) for x in (ids,b,offsets,rows)))
 def score(self,bins):
  x=h._canonical_bins(bins)
  if x.shape!=(8,5):raise ValueError('one exact source row required')
  keys=(x.astype(np.int32)+np.arange(8,dtype=np.int32)[:,None]*256).ravel()
  parts=[self.rows[self.offsets[k]:self.offsets[k+1]] for k in keys]
  return np.bincount(np.concatenate(parts),minlength=len(self.ids)).astype(np.int16)
 def rank(self,scores,k):
  if scores.shape!=(len(self.ids),) or not 1<=k<=len(self.ids):raise ValueError('complete score vector and valid k')
  return np.lexsort((self.ids,-scores))[:k]
