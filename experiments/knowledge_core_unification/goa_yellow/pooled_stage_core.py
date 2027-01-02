"""Exact pooled stage and historic Stage type, independent of learned routing.

Algorithm and logical accounting are unchanged from GY21 pipeline_pooled.
"""
from dataclasses import dataclass
from .extraction import (ExtractionBudget, ExtractionCost, Verification,
                         GraphRequest, extract_view, verify_current_view,
                         _local_component_types,NoncanonicalHKBComponent)
from .proofs import ReasonResult, reason
from .routing_mode import Mode

@dataclass(frozen=True)
class Stage:
    mode: Mode
    reserve: int
    measured: int
    extraction: object
    verification: object
    result: ReasonResult | None
    refusal: str = ''


# Legacy public class identity, including pickles and type fingerprints.
Stage.__module__ = __package__ + '.pipeline'


def _limit(cap):
    if type(cap) is not int or cap < 0:
        raise ValueError('nonnegative work cap required')
    return cap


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
    try:role_type,fact_type=_local_component_types(world)
    except NoncanonicalHKBComponent as exc:
        return Stage(mode,cap,0,ExtractionCost(),Verification(False,str(exc)),None,str(exc)),None
    view=extract_view(world,req,eb,owner=owner,expected_fact_type=fact_type,expected_role_type=role_type)
    work=view.cost.work_units
    if work>exp: raise AssertionError('pooled extraction exceeded allocation')
    if any(x.startswith(('nonexact_HKB_','noncanonical_HKB_','malformed_current_row_type')) for x in view.reason.split('+')):
        return Stage(mode,cap,work,view.cost,Verification(False,view.reason),None,view.reason),None
    vb=min(cap-work,cap//3+exp-work)
    v=verify_current_view(world,view,_pooled(vb),owner=owner,expected_fact_type=fact_type,expected_role_type=role_type)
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


# Preserve historical callable identity for explicit pickling/introspection.
_pooled.__module__ = __package__ + '.pipeline_pooled'
pooled_stage.__module__ = __package__ + '.pipeline_pooled'
_limit.__module__ = __package__ + '.pipeline'
