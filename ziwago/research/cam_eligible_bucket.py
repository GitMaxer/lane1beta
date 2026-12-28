"""Experimental native context-restricted source-bucket expansion.

Only expands actual LSH bucket addresses of authenticated resident eligible
sources. Native candidate iteration, identity checks, similarity, threshold,
salience, top-k and PPR remain authoritative; no target or token injection.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from .cam_dht_version import NativeVersionIndex,_SCOPE,dht_version_trial
from .cam_scope_lease import scoped_state,require_live_scope

_EXP=ContextVar("cam_eligible_bucket",default=None)

@contextmanager
def eligible_bucket_trial(index,key,*,valid_at,known_at,mode,disposable=False,max_extra=64,prune_empty=False):
    if (type(index) is not NativeVersionIndex or mode not in ("native","expand") or disposable is not True
        or type(prune_empty) is not bool or _EXP.get() is not None or _SCOPE.get() is not None or type(max_extra) is not int or not 1<=max_extra<=256):
        raise ValueError("Exact explicit native resident context bucket scope")
    with dht_version_trial(index,key,valid_at=valid_at,known_at=known_at,disposable=True) as (decision,receipts):
        s=require_live_scope(_SCOPE.get());report=[]
        with scoped_state(_EXP,dict(dht=index.owner.vsa_dht,scope=s,mode=mode,allowed=s["allowed"],max_extra=max_extra,prune_empty=prune_empty,rows=report)):
            yield decision,receipts,report

def expanded_buckets_if_scoped(dht,shard,probed,allowed):
    s=require_live_scope(_EXP.get())
    if s is None or s["dht"] is not dht:return probed
    if require_live_scope(_SCOPE.get()) is not s["scope"] or allowed is not s["allowed"]:
        raise RuntimeError("Actual native versioned bucket owner mismatch")
    initial=set(probed);extra=set();witness=[]
    # Stable bounded ordering; do not score before native iteration.
    for eid in sorted(allowed):
        live=dht.episodes_vsa.get(eid);source=dht.episode_slot_codes.get(eid)
        if live is None or not source:raise ValueError("Missing authenticated resident bucket source")
        code=source[shard%len(source)];bucket=dht._lsh_bucket(code,probe_offset=0)
        entries=dht.shard_buckets[shard].get(bucket,())
        if not any(i==eid and dht._current_bucket_entry(shard,i,c,sal) for i,c,sal in entries):
            raise ValueError("Authenticated source has no actual primary bucket")
        witness.append((eid,bucket))
        if bucket not in initial:extra.add(bucket)
    if len(extra)>s["max_extra"]:
        # Explicit fail-closed budget, not arbitrary truncation/selection.
        chosen=set();limited=True
    else:chosen=extra if s["mode"]=="expand" else set();limited=False
    s["rows"].append(dict(shard=shard,initial=sorted(initial),eligible_primary=witness,proposed_extra=sorted(extra),added=sorted(chosen),
                           budget_limited=limited,allowed_count=len(allowed)))
    return initial|chosen


def prune_empty_bucket_scan_if_scoped(dht,allowed):
    """Exact empty eligible-set proof; retain real LSH and slice receipts.

    False outside explicit disposable expansion scope; a revoked or foreign
    context fails closed. Never accept caller-supplied empty sets.
    """
    s=require_live_scope(_EXP.get())
    if s is None or s["dht"] is not dht:return False
    if require_live_scope(_SCOPE.get()) is not s["scope"] or allowed is not s["allowed"]:
        raise RuntimeError("Actual native versioned bucket owner mismatch")
    return s["prune_empty"] and not s["allowed"]
