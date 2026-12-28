"""Exact observed query-to-readout collision localization; no answer routing."""
from collections import Counter, defaultdict

STAGES=("query_sha256","input_sha256","feature_sha256","logits_sha256")

def collision_stages(rows):
    if not rows or any(type(r.get("target")) is not int or type(r.get("eventful")) is not bool for r in rows):
        raise ValueError("actual target and event flags required")
    result={}
    for stage in STAGES:
        groups=defaultdict(Counter)
        eligible=[r for r in rows if r["eventful"]] if stage in STAGES[2:] else rows
        for r in eligible:
            fingerprint=r.get(stage)
            if not isinstance(fingerprint,str) or len(fingerprint)!=64 or any(c not in "0123456789abcdef" for c in fingerprint):
                raise ValueError("missing exact stage digest")
            groups[fingerprint][r["target"]]+=1
        result[stage]=dict(rows=len(eligible),unique=len(groups),
            conflicting_groups=sum(len(g)>1 for g in groups.values()),
            conflicting_pairs=sum((sum(g.values())**2-sum(n*n for n in g.values()))//2 for g in groups.values()),
            observed_raw_correct_upper_bound=sum(max(g.values()) for g in groups.values()))
    return dict(stages=result,eventless_rows=sum(not r["eventful"] for r in rows),
                note="Observed deterministic feature-only ceiling; no held-out accuracy estimate.",release_permitted=False)
