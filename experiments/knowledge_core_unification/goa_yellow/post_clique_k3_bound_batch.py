"""Monotone, residual-budget-only composition of already paid exact ω bound.

First run strongest prior seeded interval with identical full grant.
Only after it finishes, spend residual work on strict upper improvement,
or independently valid lower rescued by derived upper. No earlier shift.
"""
from dataclasses import dataclass,replace
from .qualified_graph_batch import (GraphBatchTask,GraphBatchRead,_check_inputs,_prepare,
    _pin_current,_max_mono_root_topology_audit_current,_interval_current,FINAL)
from .seeded_graph_batch import _seeded_interval_current,M
from .clique_k3_bound_batch import GATE,FEE,_derived_upper
from .direct_relaxed_interval import DirectInterval

@dataclass(frozen=True)
class PostInterval:
    interval:DirectInterval
    used:bool
    reason:str
    inconsistent:bool=False

def _post_current(graph,view,budget,method,maximum,baseline='seeded'):
    if type(baseline) is not str or baseline not in ('seeded','fixed'):
        raise ValueError('explicit current interval baseline required')
    if baseline=='fixed':
        base=_interval_current(graph,view,budget,method)
    else:
        seed=_seeded_interval_current(graph,view,budget,method,maximum,'upper_first')
        base=seed.result
        if seed.reason.startswith('seed:') or seed.reason in ('malformed_maximum','seed_lower_audit'):
            return PostInterval(base,False,seed.reason,True)
    if not maximum.independently_optimal or base.lower is None or not base.lower.ok:
        return PostInterval(base,False,'no_independent_lower_or_max')
    # Budget preflight only. No proof scan, count calculation or new
    # charge if a complete atomic gate+derivation cannot be afforded.
    if budget-base.work<GATE+FEE:
        return PostInterval(base,False,'residual_budget_abstain')
    def no(reason):return PostInterval(replace(base,common_work=base.common_work+GATE),False,reason)
    n=graph.size;s=maximum.count
    if type(s)is not int or not 0<=s<=n:
        return PostInterval(DirectInterval('refused','bad_max_count',base.lower,base.upper,base.common_work+GATE,budget),False,'bad_max_count',True)
    candidate=min(n,3*s)
    prior=base.upper
    if prior is not None and prior.ok:
        if len(base.lower.witness)>prior.upper:
            return PostInterval(base,False,'existing_upper_inconsistent',True)
        if candidate>=prior.upper:return no('no_strict_upper_gain')
    elif candidate>=n:return no('trivial_bound_no_rescue')
    up=_derived_upper(graph,maximum,prior)
    if not up.ok or len(base.lower.witness)>up.upper:
        r=DirectInterval('refused','derived_interval_audit',base.lower,up,base.common_work+GATE,budget)
        return PostInterval(r,False,'derived_interval_audit',True)
    r=DirectInterval('verified','post_max_clique_derived_k3_interval',base.lower,up,base.common_work+GATE,budget)
    if r.work>budget or (base.ok and (r.L!=base.L or r.U>=base.U)):raise AssertionError('post-composition monotonic proof')
    return PostInterval(r,True,'strict_upper_gain'if base.ok else'qualified_lower_rescue')

@dataclass(frozen=True)
class PostGraphBatch:
    batch:GraphBatchRead
    used_bound:bool
    reason:str

def read_post_clique_bound_batch(binding,world,task,*,extraction_budget,total_budget,baseline='seeded'):
    if type(baseline) is not str or baseline not in ('seeded','fixed'):raise ValueError('explicit current interval baseline required')
    if type(task)is not GraphBatchTask or task.maximum_method!=M or task.fallback:raise ValueError('explicit V3 post-compose objective')
    _check_inputs(binding,world,task,extraction_budget,total_budget);q=task.request
    s,v,g,costs=_prepare(binding,world,q,extraction_budget,total_budget,build=True)
    def finish(status,reason,maxr=None,interval=None,ms='unattempted',ins='unattempted',mw=0,iw=0,fw=0):
        r=GraphBatchRead(status,reason,task,maxr,interval,ms,ins,total_budget,maximum_work=mw,interval_work=iw,final_work=fw,**costs)
        if r.work>total_budget:raise AssertionError('paired graph budget')
        return r
    if s!='verified':return PostGraphBatch(finish('unqualified',s),False,'preparation_refused')
    cap=total_budget-sum(costs[k]for k in costs if k!='graph_builds')-FINAL
    maximum=_max_mono_root_topology_audit_current(world,v,g,q.owner,cap*task.maximum_share//100)
    z=_post_current(g,v,cap-maximum.work,task.interval_method,maximum,baseline);interval=z.interval
    if not _pin_current(binding,world,q):r=finish('unqualified','final_current_pin_mismatch',ms=maximum.status,ins=interval.status,mw=maximum.work,iw=interval.work,fw=FINAL)
    else:
        m=maximum if maximum.independently_optimal and not z.inconsistent else None;i=interval if interval.ok else None
        status='complete_both'if m is not None and i is not None else'partial_verified'if m is not None or i is not None else'unqualified'
        r=finish(status,'explicit_distinct_structural_objectives',m,i,maximum.status,interval.status,maximum.work,interval.work,FINAL)
    return PostGraphBatch(r,z.used,z.reason)
