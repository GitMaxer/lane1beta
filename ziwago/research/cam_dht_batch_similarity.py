"""Exact vector scoring of actual native DHT candidates in a closed read batch.

Only the pure similarity computation is shared/vectorized. Native bucket
selection, live membership, candidate order, threshold, scalar accumulation,
top-k and PPR remain authoritative. No target, source injection or extra vote.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import math
import sys
from time import perf_counter
import numpy as np

_SCOPE=ContextVar("cam_dht_batch_similarity",default=None)
MODES=("native","query_local","compiled")
PPR_MODES=("ppr_cache","compiled_both")
CSR_MODES=("csr","csr_both","csr_verify","csr_scatter_both","csr_scatter_verify","csr_mixed_both","csr_mixed_verify")
_ALL_MODES=MODES+PPR_MODES+CSR_MODES
_VECTOR_MODES=("query_local","compiled","compiled_both","csr_both","csr_verify","csr_scatter_both","csr_scatter_verify","csr_mixed_both","csr_mixed_verify")
MIN_BATCH=32


@dataclass(frozen=True)
class Query:
    slots:tuple[tuple[int,...],...]
    mismatch:float=.25
    top_k:int=3

    def __post_init__(self):
        if (type(self.slots) is not tuple or not 1<=len(self.slots)<=16
                or any(type(c) is not tuple or not 8<=len(c)<=256 or any(type(v) is not int or not 0<=v<=65535 for v in c) for c in self.slots)
                or type(self.mismatch) not in (int,float) or not math.isfinite(self.mismatch)
                or type(self.top_k) is not int or not 1<=self.top_k<=32):
            raise ValueError("Bounded native scalar query required")


def _canonical(code,n,bl):
    return type(code) is tuple and len(code)==n and all(type(v) is int and 0<=v<bl for v in code)


def _compile(dht):
    n,bl=dht.n_blocks,dht.block_len;entries=0;values={};ids={}
    for shard in dht.shard_buckets:
        for bucket in shard.values():
            for _,code,_ in bucket:
                entries+=1
                if entries>100_000:raise ValueError("Bounded compiled native DHT bucket records")
                if not _canonical(code,n,bl):continue
                row=values.get(code)
                if row is None:row=len(values);values[code]=row
                ids[id(code)]=(code,row)
    matrix=np.asarray(list(values),dtype=np.uint16).reshape((-1,n))
    matrix.flags.writeable=False
    return matrix,ids


def defer_shard_if_scoped(dht,similarity_fn):
    s=_SCOPE.get()
    if s is None or s["owner"] is not dht or s["mode"] not in _VECTOR_MODES:return False
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    return getattr(similarity_fn,"__func__",None) is SBCVSAShardedHippocampus.block_similarity


def _vector_scores(query,matrix,n,bl,*,sparse):
    q=np.asarray(query,dtype=np.uint16)
    if sparse:
        inactive=np.asarray([(int(round(.5*(bl-1)))+3*j)%bl for j in range(n)],dtype=np.uint16)
        a=q!=inactive;b=matrix!=inactive
        intersections=np.count_nonzero(b&a,axis=1);unions=np.count_nonzero(b|a,axis=1)
        return [float(i)/float(u) if u else 0. for i,u in zip(intersections.tolist(),unions.tolist(),strict=True)]
    return [float(v)/float(n) for v in np.count_nonzero(matrix==q,axis=1).tolist()]


def score_actual_candidates(dht,query,entries,*,sparse_activity,similarity_fn):
    s=_SCOPE.get()
    if s is None or s["owner"] is not dht or s["mode"] not in _VECTOR_MODES:
        raise RuntimeError("No exact scoped actual candidate batch")
    codes=[v[1] for v in entries];n,bl=dht.n_blocks,dht.block_len
    s["candidate_rows"]+=len(codes);s["shard_batches"]+=1
    # Pure native scalar path for small or noncanonical groups. No coercion
    # of malformed legacy values by vectorization.
    def scalar():
        s["scalar_fallback_rows"]+=len(codes)
        return [similarity_fn(query,c,sparse_activity=sparse_activity) for c in codes]
    if len(codes)<MIN_BATCH or not _canonical(query,n,bl):return scalar()
    if s["mode"] in ("compiled","compiled_both","csr_both","csr_verify","csr_scatter_both","csr_scatter_verify","csr_mixed_both","csr_mixed_verify"):
        matrix,ids=s["compiled"];indices=[]
        for code in codes:
            found=ids.get(id(code))
            if found is None or found[0] is not code:return scalar()
            indices.append(found[1])
        unique=list(dict.fromkeys(indices));pos={i:j for j,i in enumerate(unique)}
        selected=matrix[unique]
        scores=_vector_scores(query,selected,n,bl,sparse=sparse_activity)
        result=[scores[pos[i]] for i in indices]
    else:
        if not all(_canonical(c,n,bl) for c in codes):return scalar()
        unique=list(dict.fromkeys(codes));pos={c:j for j,c in enumerate(unique)}
        selected=np.asarray(unique,dtype=np.uint16).reshape((-1,n))
        scores=_vector_scores(query,selected,n,bl,sparse=sparse_activity)
        result=[scores[pos[c]] for c in codes]
    s["vector_rows"]+=len(codes);s["unique_vector_rows"]+=len(unique)
    return result


def ppr_cache_if_scoped(dht,allowed,temporal,*,kind):
    """Same native rows, lazily preserved only during the closed query list."""
    s=_SCOPE.get()
    if s is None or s["owner"] is not dht or s["mode"] not in PPR_MODES:return None
    if allowed is not None or temporal is not None or kind not in ("episode","concept"):
        raise ValueError("Closed native PPR cache cannot mix eligibility or temporal policy")
    return s[kind+"_neighbors"]


def record_ppr_rows_if_scoped(dht,kind,before,after):
    s=_SCOPE.get()
    if s is None or s["owner"] is not dht:return
    if kind not in ("episode","concept") or not 0<=before<=after:
        raise RuntimeError("Invalid actual native PPR normalization ledger")
    s[kind+"_new_rows"]+=after-before
    s[kind+"_calls"]+=1
    s[kind+"_peak_rows"]=max(s[kind+"_peak_rows"],after)
    if s["mode"] in PPR_MODES and after>32768:
        raise RuntimeError("Closed PPR row bound exceeded")


def csr_propagate_if_scoped(dht,p0,alpha,n_iters,allowed,temporal,*,kind):
    s=_SCOPE.get()
    if s is None or s["owner"] is not dht or s["mode"] not in CSR_MODES:return None
    if allowed is not None or temporal is not None or kind not in ("episode","concept"):
        raise ValueError("Closed native CSR cannot mix eligibility or temporal policy")
    from .cam_dht_csr_ppr import propagate,scalar_reference,witness_hash
    g=s["csr"][kind]
    strategy="first_scatter" if (s["mode"] in ("csr_scatter_both","csr_scatter_verify")
        or (s["mode"] in ("csr_mixed_both","csr_mixed_verify") and kind=="episode")) else "first_sort"
    start=perf_counter()
    result=propagate(g,p0,alpha,n_iters,prune=(kind=="episode"),strategy=strategy)
    s["csr_propagation_ms"]+=(perf_counter()-start)*1000
    s["csr_"+kind+"_calls"]+=1;s["csr_"+kind+"_edges"]+=result[2]
    if s["mode"] in ("csr_verify","csr_scatter_verify","csr_mixed_verify"):
        reference=scalar_reference(g,p0,alpha,n_iters,prune=(kind=="episode"))
        actual_hash=witness_hash(result);reference_hash=witness_hash(reference)
        if actual_hash!=reference_hash:raise RuntimeError("Raw ordered CSR recurrence diverged from native scalar")
        s["csr_exact_checks"]+=1
        s["csr_witnesses"].append(dict(kind=kind,actual_sha256=actual_hash,reference_sha256=reference_hash,edges=result[2]))
    return result[:2]


def closed_query_batch(dht,queries,*,mode,owner_sha256,source_sha256,disposable=False,fingerprint_implementation="streamed"):
    """Synchronous bounded read-only native direct+PPR queries; exact exit pin."""
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    from .cam_dht_write_index import owner_sha
    from .cam_dht_version import _SCOPE as version
    from .cam_compiled_block_similarity import _SCOPE as block
    from .cam_compiled_ppr import _SCOPE as ppr
    def digest():return owner_sha(dht,scheme="canonical_json_v2",implementation=fingerprint_implementation)
    t0=perf_counter()
    if (type(dht) is not SBCVSAShardedHippocampus or disposable is not True or mode not in _ALL_MODES
            or fingerprint_implementation not in ("streamed","streamed_grouped")
            or _SCOPE.get() is not None or any(x.get() is not None for x in (version,block,ppr))
            or not 1<=len(dht.episodes_vsa)<=9600 or not 8<=dht.n_blocks<=256 or not 1<=dht.block_len<=65536
            or type(queries) is not tuple or not 1<=len(queries)<=256 or any(type(q) is not Query for q in queries)):
        raise ValueError("Exact bounded native DHT query batch required")
    if any(not _canonical(c,dht.n_blocks,dht.block_len) for q in queries for c in q.slots):
        raise ValueError("Query geometry differs from native owner")
    if runtime_source_sha256()!=source_sha256 or digest()!=owner_sha256:
        raise ValueError("Native query owner/source pin mismatch")
    if mode in (*PPR_MODES,*CSR_MODES) and (len(dht.ppr_adj)>32768 or len(dht.concept_adj)>32768
            or sum(map(len,dht.ppr_adj.values()))+sum(map(len,dht.concept_adj.values()))>1_000_000):
        raise ValueError("Bounded same-snapshot native PPR cache")
    begin=perf_counter();compiled=_compile(dht) if mode in ("compiled","compiled_both","csr_both","csr_verify","csr_scatter_both","csr_scatter_verify","csr_mixed_both","csr_mixed_verify") else None
    if mode in CSR_MODES:
        from .cam_dht_csr_ppr import compile_native
        csr=compile_native(dht)
    else:csr=None
    compile_ms=(perf_counter()-begin)*1000
    s=dict(owner=dht,mode=mode,compiled=compiled,candidate_rows=0,shard_batches=0,
        scalar_fallback_rows=0,vector_rows=0,unique_vector_rows=0,
        episode_neighbors={},concept_neighbors={},episode_new_rows=0,concept_new_rows=0,
        episode_calls=0,concept_calls=0,episode_peak_rows=0,concept_peak_rows=0,
        csr=csr,csr_episode_calls=0,csr_concept_calls=0,csr_episode_edges=0,csr_concept_edges=0,csr_exact_checks=0,csr_witnesses=[],csr_propagation_ms=0.)
    token=_SCOPE.set(s);results=[];direct_ms=0.;graph_ms=0.;kernel=perf_counter()
    try:
        for q in queries:
            at=perf_counter();direct=dht.retrieve_multiprobe(q.slots,ca1_mismatch=q.mismatch,top_k=q.top_k);direct_ms+=(perf_counter()-at)*1000
            at=perf_counter();graph=dht.ppr_associative_recall(query_slot_codes=q.slots,max_iters=3,top_k=q.top_k);graph_ms+=(perf_counter()-at)*1000
            results.append([direct,graph])
    finally:_SCOPE.reset(token)
    kernel_ms=(perf_counter()-kernel)*1000
    if runtime_source_sha256()!=source_sha256 or digest()!=owner_sha256:
        raise RuntimeError("Native DHT query changed exact closed owner")
    receipt={k:s[k] for k in ("candidate_rows","shard_batches","scalar_fallback_rows","vector_rows","unique_vector_rows")}
    # Shallow cache memory: row containers, pair tuples and ratio floats;
    # shared graph-key objects and resident native owner are excluded.
    caches=(s["episode_neighbors"],s["concept_neighbors"])
    cache_bytes=sum(sys.getsizeof(c)+sum(sys.getsizeof(row)+sum(sys.getsizeof(p)+sys.getsizeof(p[1]) for p in row) for row in c.values()) for c in caches) if mode in PPR_MODES else 0
    receipt.update({k:s[k] for k in ("episode_new_rows","concept_new_rows","episode_calls","concept_calls","episode_peak_rows","concept_peak_rows")})
    receipt.update({k:s[k] for k in ("csr_episode_calls","csr_concept_calls","csr_episode_edges","csr_concept_edges","csr_exact_checks")})
    receipt.update(mode=mode,owner_sha256=owner_sha256,query_pairs=len(results),ppr_cache_bytes=cache_bytes,csr_witnesses=s["csr_witnesses"],csr_propagation_ms=s["csr_propagation_ms"],
        csr_array_bytes=0 if csr is None else sum(g.array_bytes for g in csr.values()),
        matrix_bytes=0 if compiled is None else compiled[0].nbytes,
        compiled_identities=0 if compiled is None else len(compiled[1]),
        compile_ms=compile_ms,direct_ms=direct_ms,graph_ms=graph_ms,kernel_ms=kernel_ms,total_ms=(perf_counter()-t0)*1000)
    if fingerprint_implementation=="streamed_grouped":receipt["fingerprint_implementation"]=fingerprint_implementation
    if mode in ("csr_mixed_both","csr_mixed_verify"):
        receipt["csr_strategy_by_kind"]={"episode":"first_scatter","concept":"first_sort"}
    return results,receipt
