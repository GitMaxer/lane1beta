"""Exact native per-snapshot normalized episode adjacency for repeated PPR.

No score approximation, no persistent graph mutation. Compiled native float
neighbor order and ratios only; PageRank recurrence remains original.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from .cam_dht_version import _bank_digest,_SCOPE as version_scope

_SCOPE=ContextVar("cam_compiled_ppr",default=None)

@dataclass(frozen=True,eq=False)
class CompiledNativeAdjacency:
    owner:object
    digest:str
    allowed:tuple|None
    neighbors:tuple
    concept_neighbors:tuple
    accounted_bytes:int

def compile_native_adjacency(dht,*,allowed=None,disposable=False):
    import sys
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    if (type(dht) is not SBCVSAShardedHippocampus or disposable is not True or not 1<=len(dht.episodes_vsa)<=256
        or (allowed is not None and (type(allowed) is not tuple or len(set(allowed))!=len(allowed) or any(type(i) is not int for i in allowed)
                                     or not set(allowed)<=set(dht.episodes_vsa)))):
        raise ValueError("Exact bounded native PPR adjacency snapshot")
    digest=_bank_digest(dht);ids=sorted(dht.episodes_vsa if allowed is None else allowed);permit=set(ids)
    rows=[]
    for u in ids:
        ordered=sorted((v,w) for v,w in dht.ppr_adj.get(u,{}).items() if v in permit)
        ratios=tuple(dht._ppr_normalized_neighbors(ordered))
        rows.append((u,ratios))
    rows=tuple(rows);concept_rows=()
    if allowed is None:
        # The unversioned native PPR also propagates through concept edges.
        # Metadata-filtered calls suppress this entire stage.
        concepts=set(dht.concept_adj)
        for neighbors in dht.concept_adj.values():concepts.update(neighbors)
        for owned in dht.episode_to_concepts.values():concepts.update(owned)
        if len(concepts)>4096:raise ValueError("Bounded native concept adjacency snapshot")
        concept_rows=tuple((u,tuple(dht._ppr_normalized_neighbors(sorted(dht.concept_adj.get(u,{}).items())))) for u in sorted(concepts))
    if _bank_digest(dht)!=digest:raise RuntimeError("Graph changed during exact compilation")
    def account(items):
        return sys.getsizeof(items)+sum(sys.getsizeof(x)+sys.getsizeof(x[1])+sum(sys.getsizeof(p)+sys.getsizeof(p[1]) for p in x[1]) for x in items)
    return CompiledNativeAdjacency(dht,digest,tuple(ids) if allowed is not None else None,rows,concept_rows,account(rows)+account(concept_rows))

@contextmanager
def compiled_ppr_trial(index,*,mode,disposable=False):
    if (type(index) is not CompiledNativeAdjacency or mode not in ("observe","compiled") or disposable is not True or _SCOPE.get() is not None
        or _bank_digest(index.owner)!=index.digest):
        raise ValueError("Exact disposable native compiled PPR scope")
    verified=compile_native_adjacency(index.owner,allowed=index.allowed,disposable=True)
    if verified.neighbors!=index.neighbors or verified.concept_neighbors!=index.concept_neighbors or verified.digest!=index.digest:raise ValueError("Altered compiled native adjacency")
    rows=[];token=_SCOPE.set(dict(index=index,mode=mode,rows=rows))
    try:yield rows
    finally:
        _SCOPE.reset(token)
        if _bank_digest(index.owner)!=index.digest:raise RuntimeError("Native PPR scope changed graph")

def compiled_neighbors_if_scoped(dht,allowed,temporal):
    s=_SCOPE.get()
    if s is None or s["index"].owner is not dht:return None
    i=s["index"];v=version_scope.get();actual=None if allowed is None else tuple(sorted(allowed))
    if actual!=i.allowed or temporal is not None:raise ValueError("Compiled PPR source scope differs from native graph policy")
    # Existing version admission has just verified the exact same digest at
    # native PPR entry; for unscoped calls verify independently.
    if v is not None:
        if v["dht"] is not dht or v["digest"]!=i.digest:raise ValueError("Stale native policy source")
    elif _bank_digest(dht)!=i.digest:raise ValueError("Stale native compiled adjacency")
    s["rows"].append(dict(mode=s["mode"],prebuilt_nodes=len(i.neighbors),prebuilt_edges=sum(len(v) for _,v in i.neighbors),prebuilt_concepts=len(i.concept_neighbors)))
    return dict(i.neighbors) if s["mode"]=="compiled" else None


def compiled_concept_neighbors_if_scoped(dht):
    s=_SCOPE.get()
    if s is None or s["index"].owner is not dht:return None
    if s["index"].allowed is not None:raise ValueError("Concept PPR is suppressed in exact metadata scope")
    # Same actual PPR call already admitted its snapshot at episode entry.
    return dict(s["index"].concept_neighbors) if s["mode"]=="compiled" else None
