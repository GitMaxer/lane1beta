"""Research V659: explicit prefix evidence for second-live exclusion.

The V651 connector-only model may mistake an unnegated 'A but B' for
'not A but B'. Require invariant input-side evidence before the first
role, learned from positive second-live contrasts and absent in the
first-live/ambiguous contrast families. Conflicting polarity declines.
"""
from __future__ import annotations
from dataclasses import dataclass
from .native_contextual_role import _fingerprints
from .native_role_coordination_polarity import fit_coordination_polarity,locate_coordination_polarity

@dataclass(frozen=True)
class GuardedPolarity:
    base:object
    second_prefix:tuple[tuple[int,str],...]

def fit_guarded_polarity(ambiguous,first_live,second_live):
    base=fit_coordination_polarity(ambiguous,first_live,second_live)
    def prefix(family):
        seq=[_fingerprints(x) for x in family]
        varying=[i for i,col in enumerate(zip(*seq,strict=True)) if len(set(col))>1]
        if len(varying)!=2:raise ValueError("two independently varied roles required")
        a=varying[0]
        return {(off,seq[0][a+off]) for off in range(-4,0) if a+off>=0}
    p=[prefix(f) for f in second_live];n=[prefix(f) for f in list(ambiguous)+list(first_live)]
    evidence=set.intersection(*p)-set.union(*n)
    if not evidence:raise ValueError("no independent prefix evidence for second-live")
    # Closest distinct invariant marker; do not memorize incidental
    # farther role-context words from the teaching surface form.
    nearest=max(off for off,_ in evidence)
    return GuardedPolarity(base,tuple(sorted(x for x in evidence if x[0]==nearest)))

def locate_guarded_polarity(vectors,model,guard):
    if type(model) is not GuardedPolarity:raise ValueError("invalid guarded polarity model")
    j,r=locate_coordination_polarity(vectors,model.base,guard)
    t=_fingerprints(vectors)
    def prefix_present(a):
        return all(a+off>=0 and t[a+off]==fp for off,fp in model.second_prefix)
    status=r["status"]
    if status=="second_live":
        a,_=r["second_live_pairs"][0]
        if not prefix_present(a):return None,dict(r,status="unresolved",position=None,prefix_evidence=False,reason="second_live_without_observed_prefix")
        return j,dict(r,prefix_evidence=True)
    if status=="first_live":
        a,_=r["first_live_pairs"][0]
        if prefix_present(a):return None,dict(r,status="conflicting",position=None,prefix_evidence=True,reason="both_roles_negative")
        return j,dict(r,prefix_evidence=False)
    if status=="ambiguous" and any(prefix_present(a) for a,_ in r["ambiguous_pairs"]):
        return None,dict(r,status="unresolved",position=None,prefix_evidence=True,reason="ambiguous_connector_with_negative_prefix")
    return j,dict(r,prefix_evidence=False)
