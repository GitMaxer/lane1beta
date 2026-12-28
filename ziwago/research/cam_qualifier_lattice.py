"""Conservative caller-declared applicability qualifiers over actual versions.

No textual extraction or automatic distance, specificity, recency or truth
inference. Omitted active compatible qualifiers cause explicit abstention.
"""
from contextlib import contextmanager
import json
from .cam_context import FactKey,VersionLedger,_real
from .cam_dht_version import NativeVersionIndex,resolve_native_eligibility,_native_version_scope

_PREFIX="camq1:"

def qualifiers(items):
    if type(items) is not tuple or len(items)>16:raise ValueError("Bounded exact qualifier tuple")
    if any(type(x) is not tuple or len(x)!=2 or any(type(v) is not str or not v or len(v)>128 for v in x) for x in items):
        raise ValueError("Explicit string qualifier pairs")
    if len(dict(items))!=len(items):raise ValueError("Duplicate qualifier dimension")
    return tuple(sorted(items))

def qualifier_key(entity,relation,items):
    q=qualifiers(items)
    return FactKey(entity,relation,_PREFIX+json.dumps(q,ensure_ascii=True,separators=(",",":")))

def key_qualifiers(key):
    if type(key) is not FactKey or not key.context.startswith(_PREFIX):raise ValueError("Canonical qualifier fact key")
    try:
        obj=json.loads(key.context[len(_PREFIX):])
        if type(obj) is not list or any(type(x) is not list for x in obj):raise ValueError("Qualifier encoding")
        q=qualifiers(tuple(tuple(x) for x in obj))
    except (TypeError,ValueError) as exc:raise ValueError("Invalid qualifier key") from exc
    if qualifier_key(key.entity,key.relation,q)!=key:raise ValueError("Noncanonical qualifier key")
    return q

def qualifier_decision(ledger,entity,relation,query,*,valid_at,known_at):
    if type(ledger) is not VersionLedger:raise ValueError("Exact immutable version ledger")
    q=dict(qualifiers(query));v=_real(valid_at,"valid_at");k=_real(known_at,"known_at")
    # Establish the set of known, scoped keys using acquisition cutoff before
    # decoding metadata: a future record may not affect an earlier answer.
    keys={r.key for r in ledger.records if r.acquired_at<=k and r.key.entity==entity and r.key.relation==relation}
    matched=[];partial=[];different=[]
    for key in sorted(keys,key=lambda x:x.context):
        scope=dict(key_qualifiers(key))
        if any(d in q and q[d]!=value for d,value in scope.items()):
            different.append(key);continue
        result=ledger.query(key,valid_at=v,known_at=k)
        if not result.supporting_records:continue
        if not scope.keys()<=q.keys():partial.append((key,result))
        else:matched.append((key,result))
    support=tuple(sorted({i for key,r in matched+partial for i in r.supporting_records}))
    values={r.value for key,r in matched if r.status=="known"}
    if any(r.status=="conflict" for _,r in matched) or len(values)>1 or (values and any(r.status!="known" for _,r in matched)):
        status="conflict"
    elif partial:
        status="incomplete_context"
    elif values:status="known"
    else:status="unknown"
    # Never publish a competing value to native retrieval; resolved keys
    # are used only to recompute actual resident source eligibility.
    return dict(status=status,matched_keys=tuple(key for key,r in matched),
                pending_keys=tuple(key for key,r in partial),supporting_records=support)

def resolve_native_qualifiers(index,entity,relation,query,*,valid_at,known_at):
    if type(index) is not NativeVersionIndex:raise ValueError("Actual native version index")
    result=qualifier_decision(index.ledger,entity,relation,query,valid_at=valid_at,known_at=known_at)
    allowed=set();unavailable=set()
    if result["status"]=="known":
        for key in result["matched_keys"]:
            d=resolve_native_eligibility(index,key,valid_at=valid_at,known_at=known_at)
            if d["status"] not in ("known","known_not_resident"):raise RuntimeError("Qualifier/source ledger mismatch")
            allowed.update(d["allowed_ids"]);unavailable.update(d["unavailable"])
        if not allowed:result["status"]="known_not_resident"
    return dict(status=result["status"],allowed_ids=tuple(sorted(allowed)),
                supporting_records=result["supporting_records"],unavailable=tuple(sorted(unavailable)),
                matched_contexts=tuple(key_qualifiers(key) for key in result["matched_keys"]),
                pending_contexts=tuple(key_qualifiers(key) for key in result["pending_keys"]))

@contextmanager
def qualifier_trial(index,entity,relation,query,*,valid_at,known_at,disposable=False):
    decision=resolve_native_qualifiers(index,entity,relation,query,valid_at=valid_at,known_at=known_at)
    with _native_version_scope(index,decision,disposable=disposable) as result:yield result
