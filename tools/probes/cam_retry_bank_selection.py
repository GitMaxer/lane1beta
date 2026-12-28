"""Deterministic bounded TRAIN-only selection of actual retry feature pairs.

Only actual incomplete eligible cases, both eventful conditional rows,
positive native direct attempts for searched misses, zero attempts for
pending. Optimize diversity without adding more retry constraints than
baseline. Held keys or labels cannot enter selection.
"""
from collections import defaultdict


def choose_retry_rows(original,strict_rows,*,budget,train_keys):
    if (type(budget) is not int or not 1<=budget<=8
            or not isinstance(train_keys,tuple) or len(set(train_keys))!=len(train_keys)
            or any(r["key"] not in train_keys for r in original+strict_rows)):
        raise ValueError("Bounded TRAIN-only retry row family budget required")

    def valid(r):
        cue=r["cues"][0];state=cue["state"]
        return (r["retry"] is True and r["label"]=="next" and r["expected"] is not None
                and r["decision"]["status"]==cue["scope_status"]=="known"
                and bool(r["decision"]["allowed_ids"]) and not cue["supported"]
                and state in ("pending","searched_miss")
                and ((state=="pending")==(cue["gate_attempts"]==0)==(cue["actual_direct_calls_at_cue"]==0))
                and len(r["conditional"])==2 and all(o["eventful"] for o in r["conditional"]))

    # Actual native-stage matching rows precede expanded fallback samples,
    # while round robin first covers distinct TRAIN keys.
    def groups(rows,state):
        return [r for r in rows if r["retry"] and valid(r) and r["cues"][0]["state"]==state]
    if any(r["bucket_mode"]!="native" for r in strict_rows):
        raise ValueError("Strict retry rows must use native bucket scope")

    def diverse(rows):
        by=defaultdict(list)
        for r in sorted(rows,key=lambda a:(a["key"],a["world"])):by[r["key"]].append(r)
        ans=[]
        while any(by.values()):
            for k in sorted(by):
                if by[k]:ans.append(by[k].pop(0))
        return ans

    def feature(r):
        return r["conditional"][0]["feature_sha256"],r["conditional"][1]["feature_sha256"]

    seen=set()
    def unique(rows):
        ans=[]
        for r in rows:
            h=feature(r)
            if h not in seen:seen.add(h);ans.append(r)
        return ans

    searched=unique(diverse(groups(strict_rows,"searched_miss"))+diverse(groups(original,"searched_miss")))
    pending=unique(diverse(groups(strict_rows,"pending"))+diverse(groups(original,"pending")))
    # Balanced state strata when reachable, with at least one pending
    # for any budget >=2; unused capacity is filled from other actual rows.
    pmin=max(1,budget//2)
    chosen=searched[:budget-pmin]+pending[:pmin]
    selected={id(r) for r in chosen}
    for r in searched+pending:
        if len(chosen)>=budget:break
        if id(r) not in selected:chosen.append(r);selected.add(id(r))
    return chosen
