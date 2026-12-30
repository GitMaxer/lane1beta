"""Exact canonical source snapshot, vectorized modular bind verification only."""
import hashlib,math,struct
import numpy as np
from native_dht_window import require,canonical
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from tools.probes.deep_research.historical_exact_dht import HistoricalRow,_codes

def canonical_vectorized(owner):
 require(type(owner)is SBCVSAShardedHippocampus and getattr(owner.bind,'__func__',None)is SBCVSAShardedHippocampus.bind,'exact native DHT owner/bind required')
 s,b,w=owner.n_shards,owner.n_blocks,owner.block_len
 require(type(s)is int and 1<=s<=4 and type(b)is int and 8<=b<=64 and type(w)is int and 1<=w<=256,'bounded native geometry')
 roles=tuple(owner.role_codes);require(_codes(roles,s,b,w),'native role geometry')
 require(type(owner.episode_slot_codes)is dict and type(owner.episodes_vsa)is dict and owner.episode_slot_codes.keys()==owner.episodes_vsa.keys(),'native original source inventory')
 require(len(owner.episodes_vsa)<=min(9600,owner.shard_capacity)and type(owner.next_ep_id)is int and 0<=owner.next_ep_id<1<<63,'native inventory/allocator bound')
 h=hashlib.sha256(b'lane.orange.native_sbc_window.v1\0');h.update(struct.pack('>IIIQQ',s,b,w,owner.next_ep_id,len(owner.episodes_vsa)))
 for role in roles:h.update(bytes(role))
 rows=[];resolved_bytes=[];bound_bytes=[]
 for eid,record in sorted(owner.episodes_vsa.items()):
  require(type(eid)is int and 0<=eid<owner.next_ep_id and type(record)is tuple and len(record)==2,'canonical native episode identity')
  bound,sal=record;original=owner.episode_slot_codes[eid]
  require(type(sal)is float and math.isfinite(sal)and type(original)is tuple and 1<=len(original)<=16 and _codes(original,len(original),b,w)and _codes(bound,s,b,w),'canonical native bound/original slots')
  resolved=tuple(original[i%len(original)]for i in range(s));raw=tuple(bytes(c)for c in original);boundraw=b''.join(bytes(c)for c in bound)
  resolved_bytes.append(b''.join(raw[i%len(raw)]for i in range(s)));bound_bytes.append(boundraw)
  h.update(struct.pack('>QdI',eid,sal,len(original)));h.update(b''.join(raw));h.update(boundraw);rows.append(HistoricalRow(eid,resolved,sal))
 n=len(rows)
 if n:
  x=np.frombuffer(b''.join(resolved_bytes),dtype=np.uint8).reshape(n,s,b).astype(np.uint16);y=np.frombuffer(b''.join(bound_bytes),dtype=np.uint8).reshape(n,s,b);role=np.array(roles,dtype=np.uint16)
  require(np.array_equal((x+role[None,:,:])%w,y),'native role binding receipt mismatch')
 return h.hexdigest(),tuple(rows),(s,b,w)
