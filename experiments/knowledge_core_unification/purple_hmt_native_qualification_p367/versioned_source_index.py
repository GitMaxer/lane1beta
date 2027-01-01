"""P374: exact source index with epoch-bound append-only updates.
One immutable base, compact append chunks; no duplicate identity or hidden
replacement. If a previously registered address changes, rebuild explicitly.
This preserves knowledge-address lookup, not semantic claims or authorization.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .source_index import SourceIndex
from ziwago.core import harmonic_microzones as h

@dataclass(frozen=True)
class Snapshot:
 owner:str
 epoch:int
 generation:int
 parts:tuple
 _issued:tuple|None=field(default=None,init=False,repr=False,compare=False)
 @classmethod
 def _create(cls,owner,epoch,generation,parts):
  value=cls(owner,epoch,generation,parts)
  object.__setattr__(value,'_issued',(owner,epoch,generation,parts))
  return value
 def current(self):
  return (self._issued is not None and self.owner==self._issued[0] and self.epoch==self._issued[1]
    and self.generation==self._issued[2] and self.parts is self._issued[3] and all(type(p)is SourceIndex and p.current()for p in self.parts))
 def _verify(self):
  if not self.current():raise ValueError('unissued source snapshot')
 @property
 def count(self):return sum(len(p.ids)for p in self.parts)
 @property
 def pin(self):
  self._verify()
  d=sha256(b'P374 source epoch v1\0');d.update(self.owner.encode());d.update(self.epoch.to_bytes(8,'big'));d.update(self.generation.to_bytes(8,'big'))
  d.update(self.count.to_bytes(8,'big'))
  for p in self.parts:d.update(p.ids.astype('<i8',copy=False).tobytes())
  for p in self.parts:d.update(p.bins.tobytes())
  return d.hexdigest()
 def score(self,bins):
  self._verify()
  return np.concatenate([p.score(bins)for p in self.parts])
 def rank(self,bins,k):
  score=self.score(bins);ids=np.concatenate([p.ids for p in self.parts]);
  if type(k)is not int or not 1<=k<=len(ids):raise ValueError('invalid k')
  order=np.lexsort((ids,-score))[:k];return ids[order],score[order]
 def compact(self):
  self._verify()
  ids=tuple(int(i)for p in self.parts for i in p.ids);b=np.concatenate([p.bins for p in self.parts]);t=h.NativeMicrozoneTable(ids,b,np.empty((len(ids),0)))
  # Compact only representation; logical epoch and generation stay unchanged.
  return Snapshot._create(self.owner,self.epoch,self.generation,(SourceIndex.build(t),))

def create(owner,epoch,table):
 if type(owner)is not str or not owner or type(epoch)is not int or not 0<=epoch<2**64:raise ValueError('owner and explicit source epoch required')
 return Snapshot._create(owner,epoch,0,(SourceIndex.build(table),))
def append(s,table,*,owner,epoch,expected_generation):
 if type(s)is not Snapshot or not s.current() or type(owner)is not str or type(epoch)is not int or type(expected_generation)is not int or (s.owner,s.epoch,s.generation)!=(owner,epoch,expected_generation) or s.generation>=2**64-1:raise ValueError('stale or foreign source index generation/epoch')
 if len(table.token_ids)==0:raise ValueError('empty source transaction')
 new=SourceIndex.build(table);old=set(int(i)for p in s.parts for i in p.ids)
 if old.intersection(int(i)for i in new.ids):raise ValueError('registered source identity; explicit rebuild required')
 return Snapshot._create(s.owner,s.epoch,s.generation+1,s.parts+(new,))

def append_coalesced(s,table,*,owner,epoch,expected_generation,max_overlay_ratio=.125):
 """Coalesce small append chunks without copying/rebuilding the base.
 Keep at most base+overlay. Full compaction is explicit and deterministic
 when the overlay crosses the predeclared size ratio. Logical pin equals
 ordinary append, independent of physical chunking.
 """
 if type(max_overlay_ratio) not in (int,float) or not 0<max_overlay_ratio<=1:raise ValueError('invalid overlay ratio')
 expanded=append(s,table,owner=owner,epoch=epoch,expected_generation=expected_generation)
 base,*tail=expanded.parts
 if sum(len(p.ids)for p in tail)>max_overlay_ratio*len(base.ids):return expanded.compact()
 if len(tail)<=1:return expanded
 ids=tuple(int(i)for p in tail for i in p.ids);b=np.concatenate([p.bins for p in tail]);overlay=SourceIndex.build(h.NativeMicrozoneTable(ids,b,np.empty((len(ids),0))))
 return Snapshot._create(expanded.owner,expanded.epoch,expanded.generation,(base,overlay))

def fast_rank(ids,scores,k):
 """Exact order by decreasing score then increasing stable source ID.
 Single partition instead of sorting every source; include cutoff ties.
 """
 ids=np.asarray(ids);scores=np.asarray(scores)
 if ids.shape!=scores.shape or scores.ndim!=1 or ids.dtype.kind not in 'iu' or scores.dtype.kind not in 'iuf' or type(k)is not int or not 1<=k<=len(ids) or not np.isfinite(scores).all():raise ValueError('complete finite score vector and explicit k')
 cutoff=np.partition(scores,len(scores)-k)[len(scores)-k]
 higher=np.flatnonzero(scores>cutoff);ties=np.flatnonzero(scores==cutoff);need=k-len(higher)
 if need<len(ties):ties=ties[np.argpartition(ids[ties],need-1)[:need]]
 candidates=np.concatenate((higher,ties[:need]));selected=scores[candidates]
 order=~selected if selected.dtype.kind in 'iu' else -selected
 return candidates[np.lexsort((ids[candidates],order))]

class LifecycleIndex:
 """Owner-serialized update/read scheduling, calibrated read budget.
 Source epoch/generation and logical pin do not change on representation-only
 compaction; no budget-based eviction of content. Caller serializes access.
 """
 def __init__(self,snapshot,*,read_budget=768,max_overlay_ratio=.125):
  if type(read_budget)is not int or read_budget<1:raise ValueError('positive read budget')
  if type(snapshot)is not Snapshot or not snapshot.current():raise ValueError('unissued source snapshot')
  self._snapshot=snapshot;self.read_budget=read_budget;self.max_overlay_ratio=max_overlay_ratio;self.reads=0;self.interval_reads=0;self.compactions=0
 @property
 def snapshot(self):return self._snapshot
 def append(self,table,*,owner,epoch,expected_generation):
  before=self.snapshot
  next=append_coalesced(before,table,owner=owner,epoch=epoch,expected_generation=expected_generation,max_overlay_ratio=self.max_overlay_ratio)
  if len(next.parts)==1 and len(before.parts)>1:self.compactions+=1
  # Prior observed read pressure, never future query labels.
  if len(next.parts)>1 and self.interval_reads>=self.read_budget:
   pin0=next.pin;next=next.compact();assert next.pin==pin0;self.compactions+=1
  self._snapshot=next;self.reads=0;self.interval_reads=0
 def score(self,bins):
  if len(self.snapshot.parts)>1 and self.reads>=self.read_budget:
   pin0=self.snapshot.pin;new=self.snapshot.compact()
   if new.pin!=pin0:raise ValueError('compaction changed logical M')
   self._snapshot=new;self.compactions+=1;self.reads=0
  out=self.snapshot.score(bins);self.reads+=1;self.interval_reads+=1;return out
