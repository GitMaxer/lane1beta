"""Research V637: learned bounded clause-onset contrast, not an output parser.

Fit sensory prefixes appearing in multiple positive A-only clause forms
and no supplied negative-intent clause. The guard does not pick meaning or
answer; it permits already grounded role localization within that clause.
Failure/novel prefix declines experimental scope. Negative tests deliberately
include same relation words and different commands.
"""
from __future__ import annotations
from dataclasses import dataclass
from .native_contextual_role import _fingerprints

@dataclass(frozen=True)
class ScopeIntentGuard:
    prefixes:tuple[tuple[str,...],...]
    covered_forms:tuple[int,...]
    positive_forms:int
    negative_count:int
    max_prefix:int

def fit_scope_intent(positive_forms,negative,*,minimum_support=2,max_prefix=5,max_terms=16):
    if (not 2<=len(positive_forms)<=32 or not 3<=len(negative)<=512
            or type(minimum_support) is not int or not 2<=minimum_support<=len(positive_forms)
            or type(max_prefix) is not int or not 1<=max_prefix<=8
            or type(max_terms) is not int or not 1<=max_terms<=32):
        raise ValueError("invalid bounded clause intent training")
    positives=[]
    for form in positive_forms:
        if not 3<=len(form)<=64:raise ValueError("multiple filler contrasts required")
        positives.append(tuple(_fingerprints(v) for v in form))
    negatives=tuple(_fingerprints(v) for v in negative)
    candidates={}
    for i,group in enumerate(positives):
        for k in range(1,min(max_prefix,min(map(len,group)))+1):
            t=group[0][:k]
            if any(v[:k]!=t for v in group):break
            if any(n[:k]==t for n in negatives):continue
            candidates.setdefault(t,set()).add(i)
    candidates={t:ids for t,ids in candidates.items() if len(ids)>=minimum_support}
    chosen=[];covered=set()
    while len(chosen)<max_terms:
        remaining=[t for t in candidates if t not in chosen and candidates[t]-covered]
        if not remaining:break
        t=min(remaining,key=lambda t:(-len(candidates[t]-covered),len(t),t))
        chosen.append(t);covered|=candidates[t]
    return ScopeIntentGuard(tuple(chosen),tuple(sorted(covered)),len(positives),len(negatives),max_prefix)

def intent_admitted(vectors,model):
    if type(model) is not ScopeIntentGuard:raise ValueError("invalid scope intent guard")
    tokens=_fingerprints(vectors)
    matches=[i for i,t in enumerate(model.prefixes) if tokens[:len(t)]==t]
    return bool(matches),dict(prefix_matches=matches)
