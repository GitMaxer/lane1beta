"""Equivalent binary-v2 native DHT fingerprint, batched framing only."""
import struct,math
from binary_dht_pin import Sink
from transactional_retention import FIELDS,require
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
U=struct.Struct('>Q');F=struct.Struct('>d');C=struct.Struct('>I');UF=struct.Struct('>Qd')

def integer(n):
    require(type(n)is int and 0<=n<2**63,'native nonnegative int')
    return n
def floating(x):
    require(type(x)is float and math.isfinite(x),'native finite float')
    return x
def string(x):
    require(type(x)is str and len(x)<=4096,'bounded native string')
    b=x.encode('utf-8');return C.pack(len(b))+b
def ints(xs):
    a=tuple(integer(x)for x in xs)
    return struct.pack('>'+str(len(a))+'Q',*a)

def batched_pin(h):
    require(type(h)is SBCVSAShardedHippocampus and set(vars(h))==FIELDS and type(h.shard_capacity)is int and 1<=h.shard_capacity<=9600,'bounded exact native field inventory')
    n,b,w=h.n_shards,h.n_blocks,h.block_len
    require(type(n)is int and 1<=n<=4 and type(b)is int and 8<=b<=64 and type(w)is int and 1<=w<=256 and type(h.n_lsh_buckets)is int and 1<=h.n_lsh_buckets<=65536,'fixed bounded native geometry')
    o=Sink();o.count(len(vars(h)));o.emit(b''.join(string(name)for name in vars(h)))
    o.emit(ints((n,b,w,h.shard_capacity,h.n_lsh_buckets,h.next_ep_id,h.gamma_tick_counter,h.theta_bindings_completed)))
    last=h._last_stored_ep_id;o.emit(b'0'if last is None else b'1'+U.pack(integer(last)))
    seen={}
    def code(c):
        k=id(c);match=seen.get(k)
        if match is None:
            require(type(c)is tuple and len(c)==b and all(type(x)is int and 0<=x<w for x in c),'exact immutable code tuple')
            v=bytes(c);seen[k]=(c,v)
        else:
            require(match[0]is c,'same immutable code object');v=match[1]
        return v
    require(type(h.role_codes)is list and len(h.role_codes)==n and type(h.shard_counts)is list and len(h.shard_counts)==n,'exact role/count extents')
    o.emit(b''.join(code(c)for c in h.role_codes));o.emit(ints(h.shard_counts))
    require(type(h.episodes_vsa)is dict and type(h.episode_slot_codes)is dict and len(h.episodes_vsa)<=h.shard_capacity and len(h.episode_slot_codes)<=h.shard_capacity,'bounded exact source maps')
    o.count(len(h.episodes_vsa))
    for i,v in h.episodes_vsa.items():
        require(type(v)is tuple and len(v)==2 and type(v[0])is tuple and len(v[0])==n,'exact bound episode')
        o.emit(U.pack(integer(i))+b''.join(code(c)for c in v[0])+F.pack(floating(v[1])))
    o.count(len(h.episode_slot_codes))
    for i,cs in h.episode_slot_codes.items():
        require(type(cs)is tuple and 1<=len(cs)<=16,'bounded original slots')
        o.emit(U.pack(integer(i))+C.pack(len(cs))+b''.join(code(c)for c in cs))
    require(type(h.shard_buckets)is list and len(h.shard_buckets)==n,'exact bucket extent')
    for shard in h.shard_buckets:
        require(type(shard)is dict and len(shard)<=h.n_lsh_buckets,'bounded buckets');o.count(len(shard))
        for k,entries in shard.items():
            require(type(entries)is list and len(entries)<=h.shard_capacity,'bounded bucket entries')
            buf=bytearray(U.pack(integer(k))+C.pack(len(entries)))
            for e in entries:
                require(type(e)is tuple and len(e)==3,'exact bucket record')
                buf.extend(U.pack(integer(e[0])));buf.extend(code(e[1]));buf.extend(F.pack(floating(e[2])))
            o.emit(buf)
    def weighted(map0,strings=False):
        require(type(map0)is dict and len(map0)<=2*h.shard_capacity,'bounded graph map');o.count(len(map0))
        for a,vs in map0.items():
            require(type(vs)is dict and len(vs)<=2*h.shard_capacity,'bounded adjacency')
            if strings:
                buf=bytearray(string(a)+C.pack(len(vs)))
                for t,p in vs.items():buf.extend(string(t));buf.extend(F.pack(floating(p)))
            else:
                buf=bytearray(U.pack(integer(a))+C.pack(len(vs)))
                for t,p in vs.items():buf.extend(UF.pack(integer(t),floating(p)))
            o.emit(buf)
    weighted(h.ppr_adj);o.emit(b'0'if h._ppr_incoming is None else b'1')
    if h._ppr_incoming is not None:
        require(type(h._ppr_incoming)is dict and len(h._ppr_incoming)<=h.shard_capacity,'bounded inverse graph');o.count(len(h._ppr_incoming))
        for k,v in h._ppr_incoming.items():
            require(type(v)is set and len(v)<=h.shard_capacity and all(type(i)is int for i in v),'exact inverse set')
            o.emit(U.pack(integer(k))+C.pack(len(v))+ints(sorted(v)))
    require(type(h.concept_to_episodes)is dict and type(h.episode_to_concepts)is dict and len(h.concept_to_episodes)<=2*h.shard_capacity and len(h.episode_to_concepts)<=h.shard_capacity,'bounded concept maps')
    o.count(len(h.concept_to_episodes))
    for k,vs in h.concept_to_episodes.items():
        require(type(vs)is list and len(vs)<=h.shard_capacity,'ordered concept episodes')
        o.emit(string(k)+C.pack(len(vs))+ints(vs))
    o.count(len(h.episode_to_concepts))
    for k,vs in h.episode_to_concepts.items():
        require(type(vs)is list and len(vs)<=16,'bounded ordered episode concepts')
        o.emit(U.pack(integer(k))+C.pack(len(vs))+b''.join(string(i)for i in vs))
    weighted(h.concept_adj,True)
    return o.end()
