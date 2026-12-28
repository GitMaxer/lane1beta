"""Conservative exact bitemporal whole-interval applicability.

A single native source must support the same known claim across every
requested subinterval. Same-value multi-source coverage is reported as a
timeline requiring a chain, never smuggled in as a whole-interval source.
"""
from contextlib import contextmanager
from .cam_context import VersionLedger,_real
from .cam_qualifier_lattice import qualifiers,key_qualifiers,qualifier_decision,resolve_native_qualifiers
from .cam_dht_version import NativeVersionIndex,_native_version_scope

def interval_segments(ledger,entity,relation,query,*,start,end,known_at):
    if type(ledger) is not VersionLedger:raise ValueError("Exact immutable version ledger")
    a,b,k=_real(start,"start"),_real(end,"end"),_real(known_at,"known_at")
    if not a<b:raise ValueError("Nonempty finite half-open query interval")
    q=dict(qualifiers(query));bounds={a,b}
    for r in ledger.records:
        if r.acquired_at>k or r.key.entity!=entity or r.key.relation!=relation:continue
        scope=dict(key_qualifiers(r.key))
        if any(d in q and q[d]!=v for d,v in scope.items()):continue
        if a<r.valid_from<b:bounds.add(r.valid_from)
        if r.valid_until is not None and a<r.valid_until<b:bounds.add(r.valid_until)
    if len(bounds)>257:raise ValueError("Bounded exact interval segmentation")
    times=sorted(bounds)
    return tuple(zip(times,times[1:]))

def interval_metadata(ledger,entity,relation,query,*,start,end,known_at):
    seg=interval_segments(ledger,entity,relation,query,start=start,end=end,known_at=known_at)
    by={r.record_id:r for r in ledger.records};values=set();rows=[];status=[]
    for a,b in seg:
        result=qualifier_decision(ledger,entity,relation,query,valid_at=a,known_at=known_at)
        # Compare actual known values internally, never pass a token/claim
        # value into DHT/Life. No midpoint arithmetic or false future use.
        if result["status"]=="known":
            v={by[r].value for r in result["supporting_records"]}
            if len(v)!=1 or None in v:raise RuntimeError("Known qualifier metadata inconsistent")
            values.update(v)
        status.append(result["status"])
        rows.append(dict(start=a,end=b,status=result["status"],supporting_records=result["supporting_records"]))
    if "conflict" in status:s="conflict"
    elif "incomplete_context" in status:s="incomplete_context"
    elif "unknown" in status:s="incomplete_interval"
    elif len(values)!=1:s="changed"
    else:s="known"
    return dict(status=s,segments=tuple(rows))

def resolve_native_interval(index,entity,relation,query,*,start,end,known_at):
    if type(index) is not NativeVersionIndex:raise ValueError("Actual native version owner")
    meta=interval_metadata(index.ledger,entity,relation,query,start=start,end=end,known_at=known_at)
    rows=[];common=None;missing=False
    for seg in meta["segments"]:
        d=resolve_native_qualifiers(index,entity,relation,query,valid_at=seg["start"],known_at=known_at)
        ids=set(d["allowed_ids"]);common=ids if common is None else common&ids
        missing=missing or d["status"]=="known_not_resident"
        rows.append(dict(**seg,native_status=d["status"],allowed_ids=d["allowed_ids"],unavailable=d["unavailable"]))
    status=meta["status"]
    if status=="known" and missing:status="known_interval_not_resident"
    elif status=="known" and not common:status="known_interval_requires_chain"
    return dict(status=status,allowed_ids=tuple(sorted(common)) if status=="known" else (),segments=tuple(rows))

@contextmanager
def interval_trial(index,entity,relation,query,*,start,end,known_at,disposable=False):
    decision=resolve_native_interval(index,entity,relation,query,start=start,end=end,known_at=known_at)
    with _native_version_scope(index,decision,disposable=disposable) as result:yield result
