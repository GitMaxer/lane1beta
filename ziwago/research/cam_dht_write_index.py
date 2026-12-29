"""Exact bounded closed DHT write batch using existing reverse postings.

No live or concurrent writer admission. The source remains untouched, and a
private disposable copy is returned only after all operations, exact reciprocal
posting validation and source rechecks. Ordinary native paths remain intact.
"""
from __future__ import annotations

from collections import Counter
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
import math
import hashlib
import json
from time import perf_counter

_SCOPE=ContextVar("cam_dht_closed_write",default=None)
MAX_OWNER=9600
MAX_BATCH=512


@dataclass(frozen=True)
class Write:
    slots:tuple[tuple[int,...],...]
    salience:float
    mismatch:float
    concepts:tuple[str,...]=()

    def __post_init__(self):
        if (type(self.slots) is not tuple or not 1<=len(self.slots)<=16
                or any(type(c) is not tuple or not 8<=len(c)<=256
                       or any(type(v) is not int or v<0 or v>65535 for v in c) for c in self.slots)
                or type(self.salience) not in (int,float) or not math.isfinite(self.salience)
                or type(self.mismatch) not in (int,float) or not math.isfinite(self.mismatch)
                or type(self.concepts) is not tuple or len(self.concepts)>32
                or any(type(c) is not str or len(c)>512 for c in self.concepts)):
            raise ValueError("Bounded immutable DHT write required")


def _freeze(value):
    """Data-only ordered owner fingerprint, including ephemeral reverse graph."""
    t=type(value)
    if value is None or t in (int,float,bool,str):return value
    if t is tuple:return ("tuple",tuple(_freeze(x) for x in value))
    if t is list:return ("list",tuple(_freeze(x) for x in value))
    if t is dict:return ("dict",tuple((_freeze(k),_freeze(v)) for k,v in value.items()))
    if t is set and all(type(x) is int for x in value):return ("set",tuple(sorted(value)))
    raise ValueError("Unexpected native DHT owner data")


FINGERPRINT_SCHEMES=("framed_v1","canonical_json_v2")


def canonical_owner_bytes(dht):
    """Versioned finite, typed, ordered data-only encoding, no object memo IDs.

    _freeze tags every container including tuple/list/dict/set; JSON primitive
    syntax distinguishes int/float/bool/str/null. Finite binary64 floats use
    Python's round-trip decimal representation, including signed zero.
    Nonfinite state or invalid Unicode is rejected in this explicit scheme.
    """
    return json.dumps(_freeze(vars(dht)),ensure_ascii=False,allow_nan=False,
        separators=(",",":")).encode("utf-8","strict")


def owner_sha(dht,*,scheme="framed_v1",implementation="buffered"):
    if scheme=="canonical_json_v2":
        if implementation=="buffered":
            return hashlib.sha256(b"ziwago.cam.dht-owner.canonical-json.v2\0"+canonical_owner_bytes(dht)).hexdigest()
        if implementation in ("streamed","streamed_grouped"):
            if implementation=="streamed":
                from .cam_dht_stream_fingerprint import iter_canonical_owner_chunks as chunks
            else:
                from .cam_dht_grouped_fingerprint import iter_grouped_owner_chunks as chunks
            h=hashlib.sha256(b"ziwago.cam.dht-owner.canonical-json.v2\0")
            for part in chunks(dht):h.update(part)
            return h.hexdigest()
        raise ValueError("Unknown canonical JSON fingerprint implementation")
    if scheme!="framed_v1" or implementation!="buffered":raise ValueError("Unknown exact DHT fingerprint scheme")
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256(_freeze(vars(dht)))


def validate_postings(dht):
    """Exact multiset reciprocity, including repeated concept tokens."""
    owners=dht.episodes_vsa
    forward=dht.episode_to_concepts
    reverse=dht.concept_to_episodes
    if type(owners) is not dict or type(forward) is not dict or type(reverse) is not dict:
        raise ValueError("Require native posting containers")
    expected=Counter()
    for eid,names in forward.items():
        if type(eid) is not int or eid not in owners or type(names) is not list or not names or any(type(c) is not str for c in names):
            raise ValueError("Invalid owned concept posting")
        expected.update((eid,c) for c in names)
    actual=Counter()
    for c,post in reverse.items():
        if type(c) is not str or type(post) is not list or not post or any(type(i) is not int or i not in owners for i in post):
            raise ValueError("Invalid reverse concept posting")
        actual.update((i,c) for i in post)
    if expected!=actual:raise ValueError("Nonreciprocal native concept postings")
    return sum(actual.values())


def allocator_if_scoped(dht):
    s=_SCOPE.get()
    if s is None or s["owner"] is not dht:return False
    s["allocator_checks"]+=1
    if s["mode"]=="native":
        s["allocator_global_entries"]+=len(dht.episodes_vsa)
        return False
    nxt=dht.next_ep_id
    if (type(nxt) is not int or nxt!=s["expected_next"] or nxt<0
            or nxt in dht.episodes_vsa
            or (dht._last_stored_ep_id is not None and nxt<=dht._last_stored_ep_id)):
        raise ValueError("Closed native allocator identity changed")
    return True


def evict_postings_if_scoped(dht,ep_id):
    s=_SCOPE.get()
    if s is None or s["owner"] is not dht:return False
    s["evictions"]+=1
    if s["mode"]=="native":
        s["concept_keys_reviewed"]+=len(dht.concept_to_episodes)
        return False
    names=dht.episode_to_concepts.pop(ep_id,())
    counts=Counter(names)
    s["concept_keys_reviewed"]+=len(counts)
    for name,count in counts.items():
        posting=dht.concept_to_episodes.get(name)
        if type(posting) is not list:raise RuntimeError("Missing witnessed reciprocal posting")
        remaining=[i for i in posting if i!=ep_id]
        if len(posting)-len(remaining)!=count:
            raise RuntimeError("Reciprocal posting changed inside closed batch")
        if remaining:dht.concept_to_episodes[name]=remaining
        else:del dht.concept_to_episodes[name]
    return True


def closed_write_batch(dht,operations,*,mode,owner_sha256,source_sha256,disposable=False,fingerprint_scheme="framed_v1",fingerprint_implementation="buffered",copy_implementation="deepcopy"):
    """A closed sequential copy; no callback, live write or concurrent guarantee."""
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    from .cam_dht_chronology import _SCOPE as chronology
    from .cam_dht_version import _SCOPE as version
    from .cam_compiled_block_similarity import _SCOPE as block
    start=perf_counter()
    if (type(dht) is not SBCVSAShardedHippocampus or disposable is not True
            or mode not in ("native","indexed") or fingerprint_scheme not in FINGERPRINT_SCHEMES
            or fingerprint_implementation not in ("buffered","streamed","streamed_grouped")
            or copy_implementation not in ("deepcopy","data_only")
            or (fingerprint_implementation in ("streamed","streamed_grouped") and fingerprint_scheme!="canonical_json_v2") or _SCOPE.get() is not None
            or any(scope.get() is not None for scope in (chronology,version,block))
            or not 0<=len(dht.episodes_vsa)<=MAX_OWNER
            or not 1<=dht.shard_capacity<=MAX_OWNER
            or type(operations) is not tuple or not 1<=len(operations)<=MAX_BATCH
            or any(type(op) is not Write for op in operations)):
        raise ValueError("Exact bounded closed native DHT copy required")
    if runtime_source_sha256()!=source_sha256 or owner_sha(dht,scheme=fingerprint_scheme,implementation=fingerprint_implementation)!=owner_sha256:
        raise ValueError("Native DHT closure source or owner pin mismatch")
    initial_links=validate_postings(dht)
    dht._validate_next_episode_id()
    if any(any(len(c)!=dht.n_blocks or any(v>=dht.block_len for v in c)
               for c in op.slots) for op in operations):
        raise ValueError("Operation geometry differs from native owner")
    copy_start=perf_counter()
    if copy_implementation=="data_only":
        from .cam_dht_data_clone import clone_native_dht
        owner=clone_native_dht(dht)
    else:
        owner=deepcopy(dht)
    copy_ms=(perf_counter()-copy_start)*1000
    state=dict(owner=owner,mode=mode,expected_next=owner.next_ep_id,
               allocator_checks=0,allocator_global_entries=0,evictions=0,concept_keys_reviewed=0)
    t=_SCOPE.set(state)
    ids=[];kernel=perf_counter()
    try:
        for op in operations:
            expected=state["expected_next"]
            eid=owner.store_composite_episode(op.slots,op.salience,op.mismatch,op.concepts)
            if eid!=expected or owner.next_ep_id!=expected+1 or eid not in owner.episodes_vsa:
                raise RuntimeError("Native closed write sequence differs")
            ids.append(eid);state["expected_next"]+=1
    finally:
        _SCOPE.reset(t)
    kernel_ms=(perf_counter()-kernel)*1000
    links=validate_postings(owner);owner._validate_next_episode_id()
    if state["allocator_checks"]!=len(operations) or runtime_source_sha256()!=source_sha256 or owner_sha(dht,scheme=fingerprint_scheme,implementation=fingerprint_implementation)!=owner_sha256:
        raise RuntimeError("Incomplete closed DHT batch or source mutation")
    final=owner_sha(owner,scheme=fingerprint_scheme,implementation=fingerprint_implementation)
    result={k:state[k] for k in ("allocator_checks","allocator_global_entries","evictions","concept_keys_reviewed")}
    result.update(mode=mode,fingerprint_scheme=fingerprint_scheme,fingerprint_implementation=fingerprint_implementation,copy_implementation=copy_implementation,copy_ms=copy_ms,initial_sha256=owner_sha256,final_sha256=final,
        native_write_ids=ids,initial_links=initial_links,final_links=links,
        kernel_ms=kernel_ms,total_ms=(perf_counter()-start)*1000)
    return owner,result
