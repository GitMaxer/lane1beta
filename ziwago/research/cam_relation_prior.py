"""Experimental causal acquisition-hazard prior over actual eligible native DHT evidence.

No truth inference: immutable ledger validity/conflict admission precedes
ranking. Hazard is an observed correction-rate heuristic, not confidence in
factual correctness. Only selected native candidate IDs are filtered.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
import math
from .cam_context import FactKey,VersionLedger,_real
from .cam_dht_version import NativeVersionIndex,resolve_native_eligibility,_native_version_scope,_bank_digest

def relation_hazards(ledger,known_at,*,alpha=.5,beta=50.):
    if (type(ledger) is not VersionLedger or len(ledger.records)>512 or type(alpha) not in (int,float) or type(beta) not in (int,float) or not math.isfinite(alpha) or not math.isfinite(beta)
        or not .01<=alpha<=10 or not 1<=beta<=100000):raise ValueError("Bounded acquisition hazard prior")
    cutoff=_real(known_at,"known_at");first={};events={}
    for r in ledger.records:
        if r.acquired_at>cutoff:break
        first.setdefault(r.key,r.acquired_at)
        # One correction acquisition per record, not one per parent edge.
        events[r.key.relation]=events.get(r.key.relation,0)+int(bool(r.supersedes))
    exposure={}
    for k,t in first.items():
        age=cutoff-t
        if not 0<=age<=10**12:raise ValueError("Bounded acquisition exposure")
        exposure[k.relation]=exposure.get(k.relation,0.)+float(age)
    return {rel:dict(events=events[rel],exposure=t,rate=(alpha+events[rel])/(beta+t)) for rel,t in sorted(exposure.items())}

@dataclass(frozen=True)
class RelationPriorPlan:
    bank_sha256:str
    keys:tuple
    valid_at:object
    known_at:object
    seeds:tuple
    budget:int
    mode:str
    allowed:tuple
    decisions:tuple
    hazards:tuple
    native_scores:tuple
    weighted_scores:tuple
    selected:tuple

def plan_relation_prior(index,keys,*,valid_at,known_at,seeds,budget,mode,disposable=False):
    if (type(index) is not NativeVersionIndex or type(keys) is not tuple or not 1<=len(keys)<=128
        or any(type(k) is not FactKey for k in keys) or len(set(keys))!=len(keys)
        or type(seeds) is not tuple or not 1<=len(seeds)<=16 or any(type(i) is not int or i<0 for i in seeds) or len(set(seeds))!=len(seeds)
        or type(budget) is not int or not 1<=budget<=32 or mode not in ("native","fixed","hazard","hazard_soft","hazard_anchor") or disposable is not True):
        raise ValueError("Explicit actual relation-prior context")
    valid=_real(valid_at,"valid_at");known=_real(known_at,"known_at")
    dht=index.owner.vsa_dht;digest=_bank_digest(dht)
    decisions=[resolve_native_eligibility(index,k,valid_at=valid,known_at=known) for k in keys]
    allowed=tuple(sorted({i for d in decisions for i in d["allowed_ids"]}))
    with _native_version_scope(index,dict(status="versioned_relation_prior",allowed_ids=allowed),disposable=True):
        raw=dht.ppr_associative_recall(seed_episode_ids=list(seeds),top_k=max(1,len(allowed)))
    native=tuple(zip(raw["ranked_episode_ids"],raw["ranked_scores"],strict=True))
    if any(i not in allowed or not math.isfinite(s) or s<0 for i,s in native) or _bank_digest(dht)!=digest:raise RuntimeError("Native prior score provenance")
    hazards=relation_hazards(index.ledger,known)
    byid={b.episode_id:b.record for b in index.bindings}
    weighted=[]
    for i,score in native:
        r=byid[i];age=float(known-r.acquired_at)
        if age<0 or r.key.relation not in hazards:raise RuntimeError("Future or unattested relation prior")
        rate=0. if mode=="native" else math.log(2)/128 if mode=="fixed" else hazards[r.key.relation]["rate"]
        weight=math.exp(-rate*age)
        if mode=="hazard_soft":weight=.75+.25*weight
        weighted.append((i,float(score)*weight,age,weight))
    ranked=sorted(weighted,key=lambda r:-r[1])
    if mode=="hazard_anchor" and native:
        # Keep the strongest actual native candidate before spending the
        # remaining budget on the prior. No new seed or answer injected.
        anchor=native[0][0];ranked=[next(r for r in ranked if r[0]==anchor)]+[r for r in ranked if r[0]!=anchor]
    selected=tuple(r[0] for r in ranked[:budget])
    return RelationPriorPlan(digest,keys,valid,known,seeds,budget,mode,allowed,
        tuple((d["status"],d["allowed_ids"],d["supporting_records"],d["unavailable"]) for d in decisions),
        tuple((k,v["events"],v["exposure"],v["rate"]) for k,v in hazards.items()),native,tuple(weighted),selected)

def observed_relation_weights(index,plan):
    hazards=relation_hazards(index.ledger,plan.known_at);byid={b.episode_id:b.record for b in index.bindings}
    result={}
    for i in plan.allowed:
        r=byid[i];age=float(plan.known_at-r.acquired_at)
        if age<0 or r.key.relation not in hazards:raise RuntimeError("Future or unattested relation prior")
        rate=0. if plan.mode=="native" else math.log(2)/128 if plan.mode=="fixed" else hazards[r.key.relation]["rate"]
        w=math.exp(-rate*age)
        if plan.mode=="hazard_soft":w=.75+.25*w
        result[i]=w
    return result

def observed_relation_choose(accepted,weights,budget,anchor=False):
    ranked=sorted(accepted,key=lambda row:-max(0.,float(row[1]))*weights[row[0]])
    if anchor and accepted:
        native=max(accepted,key=lambda row:float(row[1]));ranked=[native]+[r for r in ranked if r[0]!=native[0]]
    keep={i for i,_ in ranked[:budget]}
    return [(i,v) for i,v in accepted if i in keep]

@contextmanager
def relation_prior_trial(index,plan,*,observed=False,disposable=False):
    if type(plan) is not RelationPriorPlan or disposable is not True or type(observed) is not bool:raise ValueError("Exact bounded relation prior plan")
    updated=plan_relation_prior(index,plan.keys,valid_at=plan.valid_at,known_at=plan.known_at,seeds=plan.seeds,budget=plan.budget,mode=plan.mode,disposable=True)
    if updated!=plan:raise ValueError("Stale or changed native relation prior plan")
    with _native_version_scope(index,dict(status="versioned_relation_prior",allowed_ids=plan.allowed if observed else plan.selected),disposable=True) as (_,rows):
        if observed:
            from .cam_dht_version import _SCOPE
            _SCOPE.get().update(consumer_only=True,relation_observed=(observed_relation_weights(index,plan),plan.budget,plan.mode=="hazard_anchor"))
        yield rows
