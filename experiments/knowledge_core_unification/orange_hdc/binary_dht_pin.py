"""Versioned binary full native SBC state fingerprint, detached scope only."""
import hashlib,struct,math
from transactional_retention import FIELDS,require
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

class Sink:
 def __init__(self):self.h=hashlib.sha256(b'lane.hdc.native-sbc-full.binary.v2\0');self.b=bytearray()
 def emit(self,b):
  self.b.extend(b)
  if len(self.b)>=65536:self.h.update(self.b);self.b.clear()
 def count(self,n):require(type(n)is int and 0<=n<2**32,'bounded count');self.emit(struct.pack('>I',n))
 def i(self,n):require(type(n)is int and 0<=n<2**63,'native nonnegative int');self.emit(struct.pack('>Q',n))
 def f(self,x):require(type(x)is float and math.isfinite(x),'native finite float');self.emit(struct.pack('>d',x))
 def s(self,x):require(type(x)is str and len(x)<=4096,'bounded native string');b=x.encode('utf-8');self.count(len(b));self.emit(b)
 def end(self):self.h.update(self.b);return self.h.hexdigest()

def binary_pin(h):
 require(type(h)is SBCVSAShardedHippocampus and set(vars(h))==FIELDS and type(h.shard_capacity)is int and 1<=h.shard_capacity<=9600,'bounded exact native field inventory');n,b,w=h.n_shards,h.n_blocks,h.block_len;require(type(n)is int and 1<=n<=4 and type(b)is int and 8<=b<=64 and type(w)is int and 1<=w<=256 and type(h.n_lsh_buckets)is int and 1<=h.n_lsh_buckets<=65536,'fixed bounded native geometry');o=Sink();o.count(len(vars(h)))
 for name in vars(h):o.s(name)
 for x in(n,b,w,h.shard_capacity,h.n_lsh_buckets,h.next_ep_id,h.gamma_tick_counter,h.theta_bindings_completed):o.i(x)
 last=h._last_stored_ep_id;o.emit(b'0'if last is None else b'1');
 if last is not None:o.i(last)
 seen={}
 def code(c):
  key=id(c);match=seen.get(key)
  if match is None:
   require(type(c)is tuple and len(c)==b and all(type(x)is int and 0<=x<w for x in c),'exact immutable code tuple');v=bytes(c);seen[key]=(c,v)
  else:require(match[0]is c,'same immutable code object');v=match[1]
  o.emit(v)
 require(type(h.role_codes)is list and len(h.role_codes)==n and type(h.shard_counts)is list and len(h.shard_counts)==n,'exact role/count extents')
 for c in h.role_codes:code(c)
 for x in h.shard_counts:o.i(x)
 require(type(h.episodes_vsa)is dict and type(h.episode_slot_codes)is dict and len(h.episodes_vsa)<=h.shard_capacity and len(h.episode_slot_codes)<=h.shard_capacity,'bounded exact source maps');o.count(len(h.episodes_vsa))
 for i,v in h.episodes_vsa.items():
  o.i(i);require(type(v)is tuple and len(v)==2 and type(v[0])is tuple and len(v[0])==n,'exact bound episode');
  for c in v[0]:code(c)
  o.f(v[1])
 o.count(len(h.episode_slot_codes))
 for i,cs in h.episode_slot_codes.items():
  o.i(i);require(type(cs)is tuple and 1<=len(cs)<=16,'bounded original slots');o.count(len(cs))
  for c in cs:code(c)
 require(type(h.shard_buckets)is list and len(h.shard_buckets)==n,'exact bucket extent')
 for shard in h.shard_buckets:
  require(type(shard)is dict and len(shard)<=h.n_lsh_buckets,'bounded buckets');o.count(len(shard))
  for k,entries in shard.items():
   o.i(k);require(type(entries)is list and len(entries)<=h.shard_capacity,'bounded bucket entries');o.count(len(entries))
   for e in entries:
    require(type(e)is tuple and len(e)==3,'exact bucket record');o.i(e[0]);code(e[1]);o.f(e[2])
 def weighted(map0,strings=False):
  require(type(map0)is dict and len(map0)<=2*h.shard_capacity,'bounded graph map');o.count(len(map0));write=o.s if strings else o.i
  for a,vs in map0.items():
   write(a);require(type(vs)is dict and len(vs)<=2*h.shard_capacity,'bounded adjacency');o.count(len(vs))
   for t,p in vs.items():write(t);o.f(p)
 weighted(h.ppr_adj);o.emit(b'0'if h._ppr_incoming is None else b'1')
 if h._ppr_incoming is not None:
  require(type(h._ppr_incoming)is dict and len(h._ppr_incoming)<=h.shard_capacity,'bounded inverse graph');o.count(len(h._ppr_incoming))
  for k,v in h._ppr_incoming.items():o.i(k);require(type(v)is set and len(v)<=h.shard_capacity and all(type(i)is int for i in v),'exact inverse set');o.count(len(v));[o.i(i)for i in sorted(v)]
 require(type(h.concept_to_episodes)is dict and type(h.episode_to_concepts)is dict and len(h.concept_to_episodes)<=2*h.shard_capacity and len(h.episode_to_concepts)<=h.shard_capacity,'bounded concept maps');o.count(len(h.concept_to_episodes))
 for k,vs in h.concept_to_episodes.items():o.s(k);require(type(vs)is list and len(vs)<=h.shard_capacity,'ordered concept episodes');o.count(len(vs));[o.i(i)for i in vs]
 o.count(len(h.episode_to_concepts))
 for k,vs in h.episode_to_concepts.items():o.i(k);require(type(vs)is list and len(vs)<=16,'bounded ordered episode concepts');o.count(len(vs));[o.s(i)for i in vs]
 weighted(h.concept_adj,True);return o.end()
