"""Experimental one-shot exact immutable native DHT SBC tuple interning.

Only canonical tuple identities change, not stored values, episode ownership,
graph, scores or native write behavior. No persistent lookup bank.
"""
import sys
from .cam_dht_version import _bank_digest

def measure(dht):
    counts={};unique={}
    def add(code):
        if type(code) is not tuple or len(code)!=dht.n_blocks or any(type(v) is not int or not 0<=v<dht.block_len for v in code):
            raise ValueError("Exact canonical native code required")
        counts[code]=counts.get(code,0)+1;unique[id(code)]=code
    for slots in dht.episode_slot_codes.values():
        for code in slots:add(code)
    for slots,_ in dht.episodes_vsa.values():
        for code in slots:add(code)
    for shard in dht.shard_buckets:
        for entries in shard.values():
            for _,code,_ in entries:add(code)
    return dict(references=sum(counts.values()),unique_values=len(counts),unique_tuple_owners=len(unique),tuple_shallow_bytes=sum(sys.getsizeof(x) for x in unique.values()))

def intern_native_dht_codes(dht,*,expected_sha256,disposable=False):
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_compiled_block_similarity import _SCOPE as blocks
    from .cam_dht_version import _SCOPE as version
    if (type(dht) is not SBCVSAShardedHippocampus or disposable is not True or blocks.get() is not None or version.get() is not None
        or not 1<=len(dht.episodes_vsa)<=9600 or _bank_digest(dht)!=expected_sha256):
        raise ValueError("Exact disposable native DHT code interning")
    initial=measure(dht);cache={}
    def intern(code):
        prior=cache.get(code)
        if prior is not None:return prior
        cache[code]=code
        return code
    # Stage only replacement containers, no mutation until exact digest
    # comparison on canonical logical source structures.
    a={i:tuple(intern(c) for c in slots) for i,slots in dht.episode_slot_codes.items()}
    b={i:(tuple(intern(c) for c in slots),sal) for i,(slots,sal) in dht.episodes_vsa.items()}
    c=[{k:[(i,intern(code),sal) for i,code,sal in entries] for k,entries in shard.items()} for shard in dht.shard_buckets]
    if data_sha256([b,a,c,dht.ppr_adj,dht.concept_adj,dht.concept_to_episodes,dht.episode_to_concepts])!=expected_sha256:
        raise RuntimeError("Interned logical native DHT snapshot differs")
    dht.episode_slot_codes=a;dht.episodes_vsa=b;dht.shard_buckets=c
    del cache
    after=measure(dht)
    if _bank_digest(dht)!=expected_sha256 or after["references"]!=initial["references"] or after["unique_values"]!=initial["unique_values"] or after["unique_tuple_owners"]!=after["unique_values"]:
        raise RuntimeError("Exact native DHT tuple compaction invariant")
    return dict(before=initial,after=after,logical_sha256=expected_sha256)
