"""Quiescent, single-thread native resident-source window, not execution authority.
The lease covers canonical resident pre-bind rows only, not graph/bucket state.
Before/after exact content checks cannot detect a concurrent ABA; no concurrent
mutations permitted. No raw owner hooks, storage writes, runtime replacement.
"""
from dataclasses import dataclass
import hashlib,math,struct,threading,weakref,time
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from tools.probes.deep_research.historical_exact_dht import HistoricalExactDHT,HistoricalRow,_codes,_query_sha,_result_sha
from bitmap_sbc import BitmapSBC

def require(v,msg):
 if not v:raise ValueError(msg)

def canonical(owner):
 require(type(owner)is SBCVSAShardedHippocampus,'exact native DHT owner required')
 s,b,w=owner.n_shards,owner.n_blocks,owner.block_len
 require(type(s)is int and 1<=s<=4 and type(b)is int and 8<=b<=64 and type(w)is int and 1<=w<=256,'bounded native geometry')
 roles=tuple(owner.role_codes);require(_codes(roles,s,b,w),'native role geometry')
 require(type(owner.episode_slot_codes)is dict and type(owner.episodes_vsa)is dict and owner.episode_slot_codes.keys()==owner.episodes_vsa.keys(),'native original source inventory')
 require(len(owner.episodes_vsa)<=min(9600,owner.shard_capacity)and type(owner.next_ep_id)is int and 0<=owner.next_ep_id<1<<63,'native inventory/allocator bound')
 h=hashlib.sha256(b'lane.orange.native_sbc_window.v1\0');h.update(struct.pack('>IIIQQ',s,b,w,owner.next_ep_id,len(owner.episodes_vsa)))
 for role in roles:h.update(bytes(role))
 rows=[]
 for eid,record in sorted(owner.episodes_vsa.items()):
  require(type(eid)is int and 0<=eid<owner.next_ep_id and type(record)is tuple and len(record)==2,'canonical native episode identity')
  bound,sal=record;original=owner.episode_slot_codes[eid]
  require(type(sal)is float and math.isfinite(sal) and type(original)is tuple and 1<=len(original)<=16 and _codes(original,len(original),b,w)and _codes(bound,s,b,w),'canonical native bound/original slots')
  resolved=tuple(original[i%len(original)]for i in range(s))
  require(tuple(owner.bind(resolved[i],roles[i])for i in range(s))==bound,'native role binding receipt mismatch')
  h.update(struct.pack('>QdI',eid,sal,len(original)))
  for code in original:h.update(bytes(code))
  for code in bound:h.update(bytes(code))
  rows.append(HistoricalRow(eid,resolved,sal))
 return h.hexdigest(),tuple(rows),(s,b,w)

@dataclass(frozen=True,slots=True)
class WindowResult:
 source_sha:str
 snapshot_sha:str
 rows:tuple
 receipts:tuple
 validation_seconds:float
 scoring_seconds:float
 execution_permitted:bool=False
 quiescent_diagnostic:bool=True

class NativeDHTWindow:
 def __init__(self,owner,build_bitmap=True,validator="scalar"):
  require(type(build_bitmap)is bool and validator in ("scalar","vectorized"),"bitmap/validator construction option")
  if validator=="vectorized":
   from canonical_vectorized import canonical_vectorized
   self._canonical=canonical_vectorized
  else:self._canonical=canonical
  self._owner=weakref.ref(owner);self._tid=threading.get_ident();self._closed=False;self._broken=False
  t=time.perf_counter();source,rows,g=self._canonical(owner);self.validation_s=time.perf_counter()-t
  self.source_sha=source;self.history=HistoricalExactDHT(rows,source_receipt_sha256=source,shards=g[0],blocks=g[1],block_len=g[2]);self.bitmap=BitmapSBC(self.history)if build_bitmap else None
 def _check(self,owner):
  require(not self._closed and not self._broken and self._owner()is owner and self._tid==threading.get_ident(),'expired/foreign/thread native source window')
  try:
   pin,rows,g=self._canonical(owner);require(pin==self.source_sha and rows==self.history._rows and g==self.history.geometry,'stale native resident-source window')
  except BaseException:
   self._broken=True;raise
 def query(self,owner,queries,top_k=5,mode='bitmap'):
  require((mode!='bitmap' or self.bitmap is not None)and type(queries)is tuple and 1<=len(queries)<=128 and type(top_k)is int and 1<=top_k<=64 and mode in('bitmap','scan'),'bounded native query window')
  s,b,w=self.history.geometry;require(all(_codes(q,s,b,w)for q in queries),'canonical query geometry')
  t=time.perf_counter();self._check(owner);validation=time.perf_counter()-t;t=time.perf_counter()
  results=tuple(self.bitmap.query(q,top_k)[0]if mode=='bitmap'else self.history._score(q,top_k)for q in queries)
  digests=tuple(_result_sha(self.history.snapshot_sha256,_query_sha(self.history.snapshot_sha256,q),top_k,hits)for q,hits in zip(queries,results))
  scoring=time.perf_counter()-t;t=time.perf_counter();self._check(owner);validation+=time.perf_counter()-t
  return WindowResult(self.source_sha,self.history.snapshot_sha256,results,digests,validation,scoring)
 def close(self):self._closed=True
