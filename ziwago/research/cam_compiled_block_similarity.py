"""Experimental exact bit-field arithmetic for canonical native SBC codes."""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from collections import OrderedDict
from types import MappingProxyType
from unittest.mock import patch
import math
from .cam_dht_version import _bank_digest

_SCOPE=ContextVar("cam_compiled_block",default=None)

@dataclass(frozen=True)
class PackedBlockCode:
    packed:int
    active:int

def canonical(code,n,block_len):
    return type(code) is tuple and len(code)==n and all(type(v) is int and 0<=v<block_len for v in code)

def pack_block(code,n,block_len):
    if type(n) is not int or type(block_len) is not int or not 1<=n<=256 or not 1<=block_len<=65536 or not canonical(code,n,block_len):
        raise ValueError("Exact bounded canonical block code")
    k=max(1,(block_len-1).bit_length());p=0;a=0;z=int(round(.5*(block_len-1)))
    for i,v in enumerate(code):
        p|=v<<(i*k)
        if v!=(z+3*i)%block_len:a|=1<<i
    return PackedBlockCode(p,a)

def packed_similarity(a,b,n,block_len,*,sparse_activity=False):
    if sparse_activity:
        union=(a.active|b.active).bit_count()
        return (a.active&b.active).bit_count()/union if union else 0.
    k=max(1,(block_len-1).bit_length());d=a.packed^b.packed;spread=d
    for j in range(1,k):spread|=d>>j
    mask=((1<<(k*n))-1)//((1<<k)-1)
    neq=(spread&mask).bit_count()
    return (n-neq)/n

@dataclass(frozen=True,eq=False)
class CompiledBlocks:
    owner:object
    digest:str
    n:int
    block_len:int
    packed:object
    identities:object

def _digest(dht):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256([_bank_digest(dht),dht.n_blocks,dht.block_len,dht.role_codes])

def compile_blocks(dht,*,disposable=False):
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    if type(dht) is not SBCVSAShardedHippocampus or disposable is not True or not 1<=len(dht.episodes_vsa)<=9600:
        raise ValueError("Exact bounded native DHT block snapshot")
    n,bl=dht.n_blocks,dht.block_len;digest=_digest(dht);codes={};identities={}
    def add(code):
        if not canonical(code,n,bl):raise ValueError("Noncanonical native stored block")
        if code not in codes:codes[code]=pack_block(code,n,bl)
        identities[id(code)]=(code,codes[code])
    for slots in dht.episode_slot_codes.values():
        for code in slots:add(code)
    for shard in dht.shard_buckets:
        for bucket in shard.values():
            for _,code,_ in bucket:add(code)
    if len(codes)>65536 or len(identities)>262144 or _digest(dht)!=digest:raise RuntimeError("Bounded exact DHT compiled code source changed")
    return CompiledBlocks(dht,digest,n,bl,MappingProxyType(codes),MappingProxyType(identities))

@contextmanager
def compiled_block_trial(compiled,*,mode,disposable=False):
    if type(compiled) is not CompiledBlocks or disposable is not True or mode not in ("observe","compiled","compiled_identity") or _SCOPE.get() is not None:
        raise ValueError("Explicit actual compiled block trial")
    if _digest(compiled.owner)!=compiled.digest:raise ValueError("Stale actual native block snapshot")
    report=dict(mode=mode,calls=0,compiled_calls=0,snapshot_hits=0,query_hits=0,query_packs=0,unsupported_fallbacks=0,identity_hits=0,query_identity_hits=0)
    s=dict(index=compiled,mode=mode,report=report,cache=OrderedDict(),identities=OrderedDict());token=_SCOPE.set(s)
    # Scope-only method dispatch, so ordinary native calls outside the
    # disposable trial pay no experimental import/context lookup overhead.
    owner_type=type(compiled.owner);original=owner_type.block_similarity
    def scoped(owner,a,b,*,sparse_activity=False):
        result=compiled_similarity_if_scoped(owner,a,b,sparse_activity=sparse_activity)
        return original(owner,a,b,sparse_activity=sparse_activity) if result is None else result
    try:
        with patch.object(owner_type,"block_similarity",scoped):yield report
    finally:
        _SCOPE.reset(token)
        if _digest(compiled.owner)!=compiled.digest:raise RuntimeError("Native DHT changed during exact block trial")

def compiled_similarity_if_scoped(owner,a,b,*,sparse_activity):
    s=_SCOPE.get()
    if s is None or s["index"].owner is not owner:return None
    r=s["report"];r["calls"]+=1
    if s["mode"]=="observe":return None
    c=s["index"];n=c.n;bl=c.block_len
    if s["mode"]=="compiled_identity":
        def resolve_identity(x):
            found=c.identities.get(id(x))
            if found is not None and found[0] is x:r["identity_hits"]+=1;return found[1]
            cache=s["identities"];found=cache.get(id(x))
            if found is not None and found[0] is x:r["query_identity_hits"]+=1;cache.move_to_end(id(x));return found[1]
            if not canonical(x,n,bl):return None
            value=c.packed.get(x)
            if value is not None:r["snapshot_hits"]+=1
            else:
                value=pack_block(x,n,bl);r["query_packs"]+=1
            cache[id(x)]=(x,value)
            if len(cache)>128:cache.popitem(last=False)
            return value
        pa,pb=resolve_identity(a),resolve_identity(b)
        if pa is None or pb is None:r["unsupported_fallbacks"]+=1;return None
        r["compiled_calls"]+=1;return packed_similarity(pa,pb,n,bl,sparse_activity=sparse_activity)
    if not canonical(a,n,bl) or not canonical(b,n,bl):r["unsupported_fallbacks"]+=1;return None
    def resolve(x):
        if x in c.packed:r["snapshot_hits"]+=1;return c.packed[x]
        cache=s["cache"]
        if x in cache:r["query_hits"]+=1;cache.move_to_end(x);return cache[x]
        q=pack_block(x,n,bl);r["query_packs"]+=1;cache[x]=q
        if len(cache)>128:cache.popitem(last=False)
        return q
    v=packed_similarity(resolve(a),resolve(b),n,bl,sparse_activity=sparse_activity)
    r["compiled_calls"]+=1;return v
