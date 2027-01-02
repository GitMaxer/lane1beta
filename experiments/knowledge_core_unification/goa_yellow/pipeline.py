"""Explicitly opt-in GOA query pipeline over one immutable HKB Map.

Only verified current observations support direct facts. A composed result is
conditional on declared HKB law(s); this layer does not validate scientific
laws, change HKB or execute physical readout. The direct fast path never calls
compatibility graph search. Learning policy, when supplied, selects a mode,
not a fact or a physical event. Truncation remains unresolved.
"""
from dataclasses import dataclass
from typing import Any
from .extraction import GraphRequest, ExtractionBudget, ExtractionCost, Verification, extract_view, verify_current_view
from .proofs import Query, Rule, ReasonResult, reason
from .adaptive_routing import Mode, Offer, Observation, Signals, AdaptiveRouter


@dataclass(frozen=True)
class Stage:
    mode: Mode
    reserve: int
    measured: int
    extraction: object
    verification: object
    result: ReasonResult | None
    refusal: str = ''


@dataclass(frozen=True)
class ReadResult:
    owner: str
    generation: str
    scope: str
    stages: tuple[Stage, ...]
    result: ReasonResult | None
    budget: int
    charged: int
    stop: str
    view: object | None
    # A query-local view, not a durable storage/learning authority.
    execution_permitted: bool = False


def _limit(cap):
    if type(cap) is not int or cap < 0:
        raise ValueError('nonnegative work cap required')
    return cap


def _cost(view):
    c=view.cost
    return c.candidate_reads+c.role_checks+c.schema_reads+c.lookups+c.rows_inspected


def _budget(cap, *, verification=False):
    # Conservative charge reserve for lookup, row and role accounting.
    # Validation/normalization and small result serialization are separately
    # bounded by shape caps, not treated as physical or timed cost.
    share=max(0,(cap-1)//5)
    return ExtractionBudget(max_candidates=0,max_seeds=1,max_roles=min(16,share),
          max_role_checks=share,max_lookups=share,max_rows=share,
          max_edges=min(256,share),max_nodes=min(128,share+1))


def _stage(world, owner, scope, query, rules, mode, cap, audit_rules=False):
    cap=_limit(cap)
    fast=mode==Mode.FAST
    # A direct read only requests the exact outgoing role. All remaining modes
    # allow declared body/guard roles; untyped role selection is never inferred.
    role_set={query.predicate}
    max_depth=1
    if not fast:
        for rule in rules:
            if rule.conclusion==query.predicate:
                role_set.update(rule.chain)
                if rule.guard:
                    role_set.add(rule.guard[0])
                max_depth=max(max_depth,len(rule.chain))
    depth=1 if fast or mode==Mode.LOCAL else min(max_depth,2) if mode==Mode.STRUCTURAL else max_depth
    roles=tuple(sorted(role_set))
    # Three prospective finite subcaps. All extraction units are bounded before
    # execution; unused units are available to later phases (never overspend).
    # Reserve extraction and verification each 1/3 and leave at least 1/3 proof.
    exp=cap//3; vb=cap//3
    eb=_budget(exp); ver_b=_budget(vb,verification=True)
    if len(roles)>eb.max_roles or len(roles)>ver_b.max_roles or not eb.max_lookups:
        return Stage(mode,cap,0,ExtractionCost(),Verification(False,'budget'),None,'insufficient_role_budget'),None
    req=GraphRequest(owner,world.version,scope,roles,depth,subjects=(query.subject,),
                     expected_scope_version=world.scope_versions.get(scope,''))
    view=extract_view(world,req,eb,owner=owner)
    w=_cost(view)
    if w>exp:
        raise AssertionError('extraction work exceeded predeclared cap')
    v=verify_current_view(world,view,ver_b,owner=owner)
    # Count the actual independent closure verification work.
    verify_work=v.lookups+v.rows_inspected+v.role_checks+v.schema_reads
    if verify_work>vb:
        raise AssertionError('verification work exceeded predeclared cap')
    measured=w+verify_work
    if not v.ok:
        return Stage(mode,cap,measured,view.cost,v,None,'view_refused:'+v.reason),view
    rem=cap-measured
    result=reason(view,query,() if fast else rules,current_owner=owner,
                  current_generation=world.version,
                  current_scope_version=world.scope_versions.get(scope,''),
                  current_law_versions=world.scope_versions,budget=rem,force_rules=bool(audit_rules and not fast))
    measured+=result.work
    if measured>cap:
        raise AssertionError('proof work exceeded predeclared cap')
    return Stage(mode,cap,measured,view.cost,v,result),view


def _signals(query,rules,last):
    # Pre-action diagnostics only. No expected answer, hidden label, or
    # future result enters the learned router.
    r=last.result
    observed=bool(r and r.witnesses)
    uncertainty=0.0 if r and r.status=='fact' else 1.0
    unresolved=min(1.,len(r.unresolved)/4) if r else 1.
    conflict=1. if r and r.conflicts else 0.
    complexity=min(1.,max((len(rule.chain) for rule in rules if rule.conclusion==query.predicate),default=1)/4)
    branches=min(1.,last.extraction.accepted_edges/16)
    return Signals(uncertainty,float(not observed),complexity,unresolved,conflict,1.,branches,float(observed))


def read(world:Any,*,owner:str,scope:str,query:Query,rules:tuple[Rule,...]=(),
         budget:int=512,router:AdaptiveRouter|None=None,fast_cap:int=90,
         static:tuple[Mode,...]=(Mode.STRUCTURAL, Mode.DEEP), audit_rules:bool=False) -> ReadResult:
    """Fast first, then an explicitly supplied adaptive or static policy.

    Real HKB Map and its current version/scope pins are caller authority. A
    router may abstain; the caller must retain unresolved status. Policy is
    research-only, not auto-enabled. Default static structural fallback is
    deliberately simple. No production path is modified.
    """
    budget=_limit(budget);fast_cap=_limit(fast_cap)
    if type(audit_rules) is not bool:
        raise ValueError('audit_rules must be bool')
    if len(rules)>32 or len(static)>3 or any(type(m) is not Mode or m==Mode.FAST for m in static):
        raise ValueError('bounded rule/operator menu required')
    if tuple(sorted(set(static)))!=static:
        raise ValueError('static menu must escalate monotonically')
    generation=world.version
    stages=[]; charged=0; last=None; view=None; stop='no_budget'
    next_mode=Mode.FAST
    while next_mode is not None and charged<budget:
        if world.version!=generation:
            stop='snapshot_changed';last=None;view=None;break
        cap=min(budget-charged,fast_cap) if next_mode==Mode.FAST else budget-charged
        if cap<9:
            stop='insufficient_work';break
        stage,view=_stage(world,owner,scope,query,rules,next_mode,cap,audit_rules)
        stages.append(stage);charged+=stage.measured;last=stage.result
        if last and last.status=='fact' and not (audit_rules and rules and next_mode==Mode.FAST):
            stop='direct_fact';break
        if last and last.status=='refused':
            stop='refused';break
        if last and last.status=='derived' and last.complete:
            stop='conditional_derivation';break
        if not rules:
            stop='no_declared_rule';break
        remaining=budget-charged
        if remaining<9:
            stop='insufficient_work';break
        menus=tuple(Offer(m,remaining,9) for m in (Mode.LOCAL,Mode.STRUCTURAL,Mode.DEEP) if m>next_mode)
        if router is None:
            chosen=next((m for m in static if m>next_mode),None)
        else:
            decision=router.choose(Observation(_signals(query,rules,stage),next_mode,budget,remaining),menus)
            chosen=decision.mode
        if chosen is None:
            stop='policy_stop_unresolved';break
        next_mode=chosen
    return ReadResult(owner,generation,scope,tuple(stages),last,budget,charged,stop,view)
