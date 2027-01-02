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


from .pooled_stage_core import _pooled, pooled_stage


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
