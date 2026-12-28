"""Budgeted native temporal context closure; no claim of semantic prerequisites.

Each oriented edge is an earlier physically witnessed adjacent episode in an
explicit caller-declared trajectory. The exact prefix DP chooses contextual
episode addresses, never answers or missing facts. Native PPR supplies scores.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
import math
from .cam_dht_successor import TemporalDHTIndex,temporal_dht_trial,_SCOPE as temporal_scope
from .cam_dht_version import _bank_digest,_SCOPE as version_scope
from .cam_scope_lease import scoped_state

@dataclass(frozen=True)
class ClosurePlan:
    index:TemporalDHTIndex
    owner:object
    bank_sha256:str
    allowed_ids:tuple
    source_seeds:tuple
    budget:int
    native_scores:tuple
    selected:tuple
    blocked:tuple
    paths:tuple
    objective:float

def choose_closed_prefixes(paths,scores,valid,budget):
    """Exact multiple-choice knapsack over physically attested disjoint paths."""
    if type(budget) is not int or not 1<=budget<=32 or not 1<=len(paths)<=128:raise ValueError("Bounded context closure")
    ids=[i for p in paths for i in p]
    if len(ids)!=len(set(ids)) or len(ids)>128 or any(type(i) is not int for i in ids) or set(scores)-set(ids) or set(valid)-set(ids):
        raise ValueError("Unique known temporal paths")
    if any(not isinstance(score,(int,float)) or not math.isfinite(score) or score<0 for score in scores.values()):
        raise ValueError("Nonnegative finite native relevance scores")
    # DP with exact budget; first absent predecessor truncates the entire path.
    states={0:(0.,())};blocked=[]
    for path in paths:
        prefix=[];prefix_values=[(0.,())];value=0.;cut=False
        for i in path:
            if i not in valid:cut=True
            if cut:blocked.append(i);continue
            prefix.append(i);value+=float(scores.get(i,0.));prefix_values.append((value,tuple(prefix)))
        new={}
        for cost,(v,chosen) in states.items():
            for n,(score,selection) in enumerate(prefix_values[:budget-cost+1]):
                k=cost+n;candidate=(v+score,tuple(sorted(chosen+selection)))
                old=new.get(k)
                if old is None or candidate[0]>old[0] or candidate[0]==old[0] and candidate[1]<old[1]:new[k]=candidate
        states=new
    # Prefer smaller actual budget if score is exactly equal (no empty filler).
    b,(value,selection)=min(states.items(),key=lambda z:(-z[1][0],z[0],z[1][1]))
    return selection,tuple(sorted(blocked)),value

def _paths(index):
    ids={i for i,*_ in index.address_pairs};nxt=dict(index.edges);prev={j:i for i,j in index.edges}
    if len(nxt)!=len(index.edges) or len(prev)!=len(index.edges) or not set(nxt)<=ids or not set(prev)<=ids:
        raise ValueError("Contested actual temporal dependency path")
    paths=[];seen=set()
    for i in sorted(ids-set(prev)):
        p=[]
        while i is not None:
            if i in seen:raise ValueError("Cycle in actual temporal lineage")
            seen.add(i);p.append(i);i=nxt.get(i)
        paths.append(tuple(p))
    if seen!=ids:raise ValueError("Native temporal path cycle")
    return tuple(paths)

def plan_context_closure(index,*,seed_episode_ids,budget,metadata_allowed=None,disposable=False):
    if (type(index) is not TemporalDHTIndex or type(seed_episode_ids) is not tuple or not 1<=len(seed_episode_ids)<=16
        or len(set(seed_episode_ids))!=len(seed_episode_ids) or any(type(i) is not int for i in seed_episode_ids)
        or type(budget) is not int or not 1<=budget<=32 or disposable is not True):
        raise ValueError("Explicit actual native context closure plan")
    h=index.owner;dht=h.vsa_dht;paths=_paths(index);digest=_bank_digest(dht)
    if metadata_allowed is not None and (type(metadata_allowed) is not tuple or any(type(i) is not int for i in metadata_allowed)
                                        or len(set(metadata_allowed))!=len(metadata_allowed)):raise ValueError("Explicit metadata allowlist")
    # Native PPR first computes scores without invented seeds, under exact
    # resident allowlist and any additional version eligibility. Then closure.
    with temporal_dht_trial(index,mix=0.,disposable=True):
        live=temporal_scope.get()["live"]
    allowed=frozenset(live if metadata_allowed is None else set(live)&set(metadata_allowed))
    s=dict(dht=dht,allowed=allowed,digest=digest,rows=[])
    if version_scope.get() is not None:raise ValueError("Independent exact native closure scope")
    with scoped_state(version_scope,s):
        rank=dht.ppr_associative_recall(seed_episode_ids=list(seed_episode_ids),top_k=len(index.address_pairs))
    scores={i:float(v) for i,v in zip(rank["ranked_episode_ids"],rank["ranked_scores"],strict=True)}
    if any(i not in allowed for i in scores) or _bank_digest(dht)!=digest:raise RuntimeError("Native temporal score provenance changed")
    selected,blocked,value=choose_closed_prefixes(paths,scores,allowed,budget)
    return ClosurePlan(index,h,digest,tuple(sorted(allowed)),seed_episode_ids,budget,tuple(scores.items()),selected,blocked,paths,value)

@contextmanager
def context_closure_trial(plan,*,require_observed_prefix=False,observed_replan=False,disposable=False):
    if (type(plan) is not ClosurePlan or disposable is not True or version_scope.get() is not None
        or type(require_observed_prefix) is not bool or type(observed_replan) is not bool
        or (require_observed_prefix and observed_replan)):
        raise ValueError("Explicit exact context closure plan scope")
    dht=plan.owner.vsa_dht
    if plan.index.owner is not plan.owner or _bank_digest(dht)!=plan.bank_sha256 or not set(plan.selected)<=set(plan.allowed_ids):
        raise ValueError("Stale native closure plan")
    # Recompute exact mathematical selection at use; no mutable answer list.
    verified=plan_context_closure(plan.index,seed_episode_ids=plan.source_seeds,budget=plan.budget,metadata_allowed=plan.allowed_ids,disposable=True)
    if verified!=plan:raise ValueError("Native closure plan was altered")
    s=dict(dht=dht,allowed=frozenset(plan.allowed_ids if observed_replan else plan.selected),digest=plan.bank_sha256,rows=[])
    if observed_replan:
        s.update(consumer_only=True,observed_replan=(plan.paths,plan.budget))
    if require_observed_prefix:
        s["observed_requirements"]={i:tuple(path[:k]) for path in plan.paths for k,i in enumerate(path) if i in plan.selected}
    try:
        with scoped_state(version_scope,s):
            yield s["rows"]
    finally:
        if _bank_digest(dht)!=plan.bank_sha256:raise RuntimeError("Native closure retrieval changed owner inventory")
