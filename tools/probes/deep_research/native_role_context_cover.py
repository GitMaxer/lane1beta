"""Research candidate: A-input-only disjunctive context cover.

Learn terms of 1 or 2 invariant sensory markers covering multiple independent
positive form families and no supplied negative input. Deterministic greedy
set cover over input contrasts, bounded term inventory. No target labels or
answer mapping. This remains a lexical/context gate, not semantic parsing.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from .native_contextual_role import _fingerprints,locate_role_crossform

@dataclass(frozen=True)
class ContextCover:
    terms:tuple[tuple[str,...],...]
    covered_forms:tuple[int,...]
    positive_forms:int
    negative_count:int
    minimum_support:int

def fit_context_cover(positive_forms,negative,*,minimum_support=2,max_terms=16,max_term_size=2):
    if (not 2<=len(positive_forms)<=16 or not 3<=len(negative)<=512
            or type(minimum_support) is not int or not 2<=minimum_support<=len(positive_forms)
            or type(max_terms) is not int or not 1<=max_terms<=16
            or type(max_term_size) is not int or not 1<=max_term_size<=2):
        raise ValueError("invalid bounded context cover configuration")
    invariant=[]
    for form in positive_forms:
        if not 3<=len(form)<=64:raise ValueError("need independently varied filler inputs")
        fp=[set(_fingerprints(v)) for v in form]
        invariant.append(set.intersection(*fp))
    negatives=[set(_fingerprints(v)) for v in negative]
    pool=set()
    for markers in invariant:
        for size in range(1,max_term_size+1):
            pool.update(combinations(sorted(markers),size))
    if len(pool)>20000:raise ValueError("context term budget exceeded")
    candidates={}
    for term in sorted(pool):
        t=set(term)
        covered=tuple(i for i,markers in enumerate(invariant) if t<=markers)
        if len(covered)>=minimum_support and not any(t<=n for n in negatives):
            candidates[term]=set(covered)
    covered=set();chosen=[]
    while len(chosen)<max_terms:
        remaining=[t for t in candidates if t not in chosen and candidates[t]-covered]
        if not remaining:break
        # Max additional independent forms; smaller term then stable tie.
        term=min(remaining,key=lambda t:(-len(candidates[t]-covered),len(t),t))
        chosen.append(term);covered|=candidates[term]
    return ContextCover(tuple(chosen),tuple(sorted(covered)),len(invariant),len(negatives),minimum_support)

def covered_crossform(vectors,model,guard):
    if type(guard) is not ContextCover:raise ValueError("invalid context cover")
    tokens=set(_fingerprints(vectors));matched=[i for i,t in enumerate(guard.terms) if set(t)<=tokens]
    if not matched:return None,dict(status="context_declined",term_matches=[],candidates=[])
    pos,receipt=locate_role_crossform(vectors,model)
    return pos,dict(receipt,term_matches=matched)
