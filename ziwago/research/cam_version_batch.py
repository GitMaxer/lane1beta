"""Experimental closed same-snapshot native versioned query batch.

No context exposed to the caller, no Life tick, write or external callback.
Results only return after full before/after bank + owner validation. The
deferred guard is for explicit disposable read-only sequential use; no
concurrent ABA safety or live default bypass.
"""
from contextvars import ContextVar
import math
from .cam_dht_version import NativeVersionIndex,resolve_native_eligibility,_native_version_scope,_SCOPE

_BATCH=ContextVar("cam_closed_version_batch",default=None)

def deferred_digest_if_batch(s):
    b=_BATCH.get()
    if b is None or b["scope"] is not s:return False
    b["gate_calls"]+=1
    if b["mode"]=="deferred":
        b["deferred"]+=1;return True
    b["checked"]+=1;return False

def closed_version_batch(core,index,key,*,valid_at,known_at,queries,mode,anchor_sha256,source_sha256,disposable=False):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    if (type(index) is not NativeVersionIndex or core.life.hippo.episodic is not index.owner or disposable is not True
        or mode not in ("per_query","deferred") or _BATCH.get() is not None or _SCOPE.get() is not None
        or core.life.training_active or core._evaluation_depth or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256
        or type(queries) is not tuple or not 1<=len(queries)<=256):
        raise ValueError("Exact bounded closed native version query batch")
    dht=index.owner.vsa_dht
    for q in queries:
        if type(q) is not tuple or len(q)!=4:raise ValueError("Bounded native query specification")
        cue,mis,top,ppr=q
        if (type(cue) is not tuple or not 1<=len(cue)<=dht.n_shards or any(type(c) is not tuple or len(c)!=dht.n_blocks
            or any(type(v) is not int or not 0<=v<dht.block_len for v in c) for c in cue)
            or type(mis) not in (int,float) or not math.isfinite(mis) or not 0<=mis<=1
            or type(top) is not int or not 1<=top<=16 or type(ppr) is not int or not 1<=ppr<=16):
            raise ValueError("Exact canonical native query code")
    decision=resolve_native_eligibility(index,key,valid_at=valid_at,known_at=known_at)
    rows=[]
    with _native_version_scope(index,decision,disposable=True) as (_,receipts):
        s=_SCOPE.get();report=dict(mode=mode,scope=s,gate_calls=0,deferred=0,checked=0);token=_BATCH.set(report)
        try:
            for cue,mis,top,ppr in queries:
                direct=dht.retrieve_multiprobe(cue,ca1_mismatch=mis,top_k=top)
                graph=dht.ppr_associative_recall(query_slot_codes=cue,top_k=ppr,_query_retrieval=direct)
                rows.append(dict(direct=direct,ppr=graph))
        finally:_BATCH.reset(token)
    # Scope exit verified the full bank digest. Validate actual complete owner
    # state again and exact source pin before releasing any results.
    if _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256:
        raise RuntimeError("Closed native version batch owner changed")
    if len(receipts)!=2*len(queries):raise RuntimeError("Missing native batch query receipts")
    report.pop("scope");report.update(batch_boundary_bank_checks=2)
    return dict(decision=decision,rows=rows,receipts=receipts,guard=report)
