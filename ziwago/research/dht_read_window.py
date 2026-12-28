"""Conservative identity-based current DHT read-window receipt.

Initial exact value validation is mandatory. During a single-threaded
window, immutable native tuples can be checked by identity rather than
re-fingerprinting every symbol. Bucket membership still fully scanned.
Equal-value replacement conservatively refuses; no live write lock.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from .vector_dht_scan import current as strict_current,compile_dht

@dataclass(frozen=True)
class ReadWindow:
    geometry:tuple
    owner:object
    roles:tuple
    entries:tuple
    receipt_sha256:str

def _immutable_codes(codes,n,s):
    return type(codes) is tuple and len(codes)==s and all(type(c) is tuple and len(c)==n and all(type(v) is int for v in c) for c in codes)

def _capture(dht,digest):
    n=dht.n_blocks;s=dht.n_shards;roles=tuple(dht.role_codes)
    if not _immutable_codes(roles,n,s):raise ValueError("immutable role receipt required")
    entries=[]
    for ep,live in sorted(dht.episodes_vsa.items()):
        source=dht.episode_slot_codes[ep]
        if (type(ep) is not int or type(live) is not tuple or len(live)!=2 or type(live[1]) is not float
            or not _immutable_codes(source,n,s) or not _immutable_codes(live[0],n,s)):
            raise ValueError("immutable canonical native receipt required")
        entries.append((ep,live,source))
    return ReadWindow((s,n,dht.block_len),dht,roles,tuple(entries),digest)

def prepare(dht,snapshot):
    if not strict_current(dht,snapshot):raise ValueError("snapshot not current")
    receipt=_capture(dht,snapshot.receipt_sha256)
    if not current(dht,receipt):raise ValueError("receipt changed")
    return receipt

def compile_window(dht):
    """Single exact value scan; pre/post identities conservatively bound it."""
    receipt=_capture(dht,"")
    snapshot=compile_dht(dht)
    receipt=replace(receipt,receipt_sha256=snapshot.receipt_sha256)
    if not current(dht,receipt):raise ValueError("receipt changed during compile")
    return snapshot,receipt

def current(dht,receipt):
    if (type(receipt) is not ReadWindow or dht is not receipt.owner or type(dht) is not SBCVSAShardedHippocampus
        or getattr(dht.block_similarity,"__func__",None) is not SBCVSAShardedHippocampus.block_similarity
        or (dht.n_shards,dht.n_blocks,dht.block_len)!=receipt.geometry
        or len(dht.role_codes)!=len(receipt.roles)
        or any(a is not b for a,b in zip(dht.role_codes,receipt.roles))
        or len(dht.episodes_vsa)!=len(receipt.entries) or len(dht.episode_slot_codes)!=len(receipt.entries)
        or any(type(ep) is not int for ep in dht.episodes_vsa) or any(type(ep) is not int for ep in dht.episode_slot_codes)
        or len(dht.shard_buckets)!=dht.n_shards):
        return False
    for ep,live,source in receipt.entries:
        if dht.episodes_vsa.get(ep) is not live or dht.episode_slot_codes.get(ep) is not source:return False
    expected={ep for ep,_,_ in receipt.entries}
    for s,shard in enumerate(dht.shard_buckets):
        seen=set()
        for rows in shard.values():
            for ep,code,sal in rows:
                if dht._current_bucket_entry(s,ep,code,sal):seen.add(ep)
        if seen!=expected:return False
    return True
