"""GY02 pooled-work query pipeline; detached and explicitly opt-in.

Unlike GY01's per-counter estimate, each extraction and verification action
uses the actual pooled deterministic work meter, including schema dispatch,
seed, row, edge and slot checks. Proof work is separately metered and added.
This natural-unit accounting is not physical energy or measured runtime.
"""
from dataclasses import dataclass
from .extraction import (ExtractionBudget, ExtractionCost, Verification,
                         GraphRequest, extract_view, verify_current_view)
from .proofs import Query, Rule, reason
from .adaptive_routing import Mode, Offer, Observation, AdaptiveRouter
from .pipeline import Stage, ReadResult, _signals, _limit


def _pooled(cap):
    cap=_limit(cap)
    return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=1,
        max_roles=min(16,cap),max_role_checks=cap,max_lookups=cap,max_rows=cap,
        max_edges=min(256,cap),max_nodes=min(128,cap+1))


def pooled_stage(world, owner, scope, query, rules, mode, cap, audit_rules=False):
    cap=_limit(cap)
    fast=mode==Mode.FAST
    role_set={query.predicate};max_depth=1
    if not fast:
        for rule in rules:
            if rule.conclusion==query.predicate:
                role_set.update(rule.chain)
                if rule.guard:
                    role_set.add(rule.guard[0])
                max_depth=max(max_depth,len(rule.chain))
    roles=tuple(sorted(role_set))
    depth=1 if fast or mode==Mode.LOCAL else min(max_depth,2) if mode==Mode.STRUCTURAL else max_depth
    # The pooled cap guarantees each phase is precharged. Reclaim unused
    # capacity prospectively for verification and then for proof. No silent
    # increase of the outer query budget. Structural shape limits still apply.
    exp=cap//3
    eb=_pooled(exp)
    if len(roles)>eb.max_roles or not eb.max_lookups:
        return Stage(mode,cap,0,ExtractionCost(),Verification(False,'budget'),None,'insufficient_role_budget'),None
    req=GraphRequest(owner,world.version,scope,roles,depth,subjects=(query.subject,),
                     expected_scope_version=world.scope_versions.get(scope,''))
    view=extract_view(world,req,eb,owner=owner)
    work=view.cost.work_units
    if work>exp: raise AssertionError('pooled extraction exceeded allocation')
    vb=min(cap-work,cap//3+exp-work)
    v=verify_current_view(world,view,_pooled(vb),owner=owner)
    if v.work_units>vb: raise AssertionError('pooled verification exceeded allocation')
    work+=v.work_units
    if not v.ok:
        return Stage(mode,cap,work,view.cost,v,None,'view_refused:'+v.reason),view
    r=reason(view,query,() if fast else rules,current_owner=owner,
             current_generation=world.version,current_scope_version=world.scope_versions.get(scope,''),
             current_law_versions=world.scope_versions,budget=cap-work,
             force_rules=bool(audit_rules and not fast))
    work+=r.work
    if work>cap: raise AssertionError('pooled stage exceeded allocation')
    return Stage(mode,cap,work,view.cost,v,r),view


def read_pooled(world,*,owner:str,scope:str,query:Query,rules:tuple[Rule,...]=(),
                budget:int=512,router:AdaptiveRouter|None=None,fast_cap:int=90,
                static:tuple[Mode,...]=(Mode.STRUCTURAL,Mode.DEEP),audit_rules:bool=False,
                start_mode:Mode=Mode.FAST) -> ReadResult:
    """Live HKB read, bounded by total metered work and monotonic mode order.

    start_mode is benchmark-only for equal-budget static comparison. The
    public research default starts FAST. For explicit law audit a raw direct
    fact is retained in the intermediate receipt but cannot finish the audit.
    """
    budget=_limit(budget);fast_cap=_limit(fast_cap)
    if type(audit_rules) is not bool or type(start_mode) is not Mode:
        raise ValueError('invalid audit or start mode')
    if len(rules)>32 or len(static)>3 or any(type(m) is not Mode or m==Mode.FAST for m in static):
        raise ValueError('bounded menu required')
    if tuple(sorted(set(static)))!=static:
        raise ValueError('static menu must escalate monotonically')
    generation=world.version
    stages=[];charged=0;last=None;view=None;stop='no_budget';next_mode=start_mode
    while next_mode is not None and charged<budget:
        if world.version!=generation:
            stop='snapshot_changed';last=None;view=None;break
        cap=min(budget-charged,fast_cap) if next_mode==Mode.FAST else budget-charged
        if cap<9:
            stop='insufficient_work';break
        s,view=pooled_stage(world,owner,scope,query,rules,next_mode,cap,audit_rules)
        stages.append(s);charged+=s.measured;last=s.result
        if last and last.status=='fact' and not(audit_rules and rules and next_mode==Mode.FAST):
            stop='direct_fact';break
        if last and last.status=='refused':stop='refused';break
        if last and last.status=='derived' and last.complete:stop='conditional_derivation';break
        if not rules:stop='no_declared_rule';break
        rem=budget-charged
        if rem<9:stop='insufficient_work';break
        menu=tuple(Offer(m,rem,9) for m in (Mode.LOCAL,Mode.STRUCTURAL,Mode.DEEP) if m>next_mode)
        if router is None:chosen=next((m for m in static if m>next_mode),None)
        else:chosen=router.choose(Observation(_signals(query,rules,s),next_mode,budget,rem),menu).mode
        if chosen is None:stop='policy_stop_unresolved';break
        next_mode=chosen
    if audit_rules and rules and last and last.status=='fact' and stages[-1].mode==Mode.FAST:
        # Conditional reasoning was requested, not merely a raw observation.
        last=None;stop='audit_unresolved'
    return ReadResult(owner,generation,scope,tuple(stages),last,budget,charged,stop,view)
