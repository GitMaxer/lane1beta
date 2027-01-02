"""Explicit independently certified max-clique seed in same-call K3 interval.

Only internal current V3 maximum receipt, never external proof/graph/token.
A clique is feasible K3, but the result is still structural hypothesis.
The seed is independently checked on the actual graph; any extension is
independently audited again. Upper certificate is unmodified.
"""
from dataclasses import dataclass,replace
from bisect import bisect_left
from .qualified_graph_batch import (GraphBatchTask,GraphBatchRead, _check_inputs,_prepare,
    _pin_current,_max_mono_root_topology_audit_current,_interval_current,FINAL)
from .direct_relaxed_interval import DirectLower,DirectInterval,direct_lower,direct_upper,_audit_lower,_output_cost
from .allocated_relaxed_interval import _extension,full_cover_first_cap
from .disjoint_hard_cover import _disjoint_upper
from .grouped_fact_masks import _Meter,_Budget,_Refuse

M='monochromatic_root_topology_audit'
MODES=('same_split','upper_first')

@dataclass(frozen=True)
class SeededIntervalReceipt:
    result:DirectInterval
    used_seed:bool
    seed_size:int
    seed_cost:int
    reason:str

def _seed_cost(n,s):
    w=max(1,(n+63)//64)
    # Exact upfront reserve: tuple shape + s binary search comparisons
    # (bisect over sorted IDs from actual current graph construction), bit mask
    # insertion, canonical membership check; independent lower audit separately.
    return 4+s*(4+max(1,n.bit_length())+2*w)+(6+w+s*(5+9*w))

def _seed_current(graph,maximum,budget):
    n=graph.size;m=_Meter(budget,n);w=m.words
    # Called only by same-call trusted operator. Independently validate the
    # receipt shape, sorted unique actual row IDs and K3 lower with zero missing.
    if not maximum.independently_optimal:return None,0,'maximum_unqualified'
    ws=maximum.witness;s=maximum.count
    if type(ws)is not tuple or type(s)is not int or len(ws)!=s or not 0<=s<=n:
        return None,0,'malformed_maximum'
    if budget<_seed_cost(n,s):return None,0,'seed_budget'
    try:
        m.pay(4);mask=0;last=None
        for key in ws:
            m.pay(4+max(1,n.bit_length()),2)
            m.need(type(key)is str and (last is None or key>last),'seed_id_order')
            ix=bisect_left(graph.ids,key)
            m.need(ix<n and graph.ids[ix]==key,'foreign_seed')
            mask|=1<<ix;last=key
        ok,aw=_audit_lower(graph,mask,ws,(),budget-m.work,3,None,None)
        if not ok:return None,m.work+aw,'seed_lower_audit'
        return DirectLower(mask,ws,(),m.work,aw,True),m.work+aw,'seed_verified'
    except (_Budget,_Refuse)as exc:return None,m.work,'seed:'+str(exc)

def _upper(graph,view,budget,method):
    return direct_upper(graph,budget,k=3) if method=='direct_cover'else _disjoint_upper(graph,view,budget,3,None,None,'functional_disjoint')

def _seeded_interval_current(graph,view,budget,method,maximum,mode):
    w=max(1,(graph.size+63)//64);minlower=_output_cost(0,0,w);minupper=5+w if method=='direct_cover'else 9+2*w
    if mode not in MODES:raise ValueError('explicit interval seed allocation')
    if not maximum.independently_optimal:
        return SeededIntervalReceipt(_interval_current(graph,view,budget,method),False,0,0,'maximum_unqualified')
    if budget<minlower+minupper:
        return SeededIntervalReceipt(_interval_current(graph,view,budget,method),False,0,0,'interval_escrow')
    lowercap=max(minlower,min(budget//2,budget-minupper))
    seedcap=lowercap if mode=='same_split'else budget-minupper
    seed,spent,why=_seed_current(graph,maximum,seedcap)
    if seed is None:
        # Budget-only safe abstain, no scans. Malformed/tampered internal
        # certificate fails closed for interval rather than silently accepting it.
        if why=='seed_budget':return SeededIntervalReceipt(_interval_current(graph,view,budget,method),False,0,0,why)
        return SeededIntervalReceipt(DirectInterval('refused',why,None,None,spent,budget),False,0,spent,why)
    if mode=='same_split':
        lower=_extension(graph,seed,lowercap-seed.total,3,None,None)
        if not lower.ok:return SeededIntervalReceipt(DirectInterval('refused','extension_audit',lower,None,0,budget),True,len(seed.witness),spent,why)
        upper=_upper(graph,view,budget-lower.total,method)
    else:
        # Reserve upper proof using remaining actual grant. Existing direct
        # upper full-cover cap mathematical bound; disjoint uses its same
        # deterministic capped procedure, no unsupported cap estimate.
        room=budget-seed.total
        upcap=min(room,full_cover_first_cap(graph.size,w))if method=='direct_cover'else room
        upper=_upper(graph,view,upcap,method)
        if not upper.ok:return SeededIntervalReceipt(DirectInterval('refused','upper_audit',seed,upper,0,budget),True,len(seed.witness),spent,why)
        lower=seed if len(seed.witness)==upper.upper else _extension(graph,seed,room-upper.total,3,None,None)
    if not lower.ok or not upper.ok or len(lower.witness)>upper.upper:
        result=DirectInterval('refused','interval_audit',lower,upper,0,budget)
    else:result=DirectInterval('verified','current_structural_k3_interval_seeded',lower,upper,0,budget)
    if result.work>budget:raise AssertionError('interval seed budget')
    return SeededIntervalReceipt(result,True,len(seed.witness),spent,why)

@dataclass(frozen=True)
class SeededGraphBatch:
    batch:GraphBatchRead
    seed_used:bool
    seed_size:int
    seed_work:int
    seed_reason:str

def read_seeded_graph_batch(binding,world,task,*,extraction_budget,total_budget,mode):
    if type(task)is not GraphBatchTask or task.maximum_method!=M or task.fallback or mode not in MODES:
        raise ValueError('explicit V3 same-call seed objective')
    _check_inputs(binding,world,task,extraction_budget,total_budget);q=task.request
    s,v,g,costs=_prepare(binding,world,q,extraction_budget,total_budget,build=True)
    def finish(status,reason,maxr=None,interval=None,ms='unattempted',ins='unattempted',mw=0,iw=0,fw=0):
        r=GraphBatchRead(status,reason,task,maxr,interval,ms,ins,total_budget,maximum_work=mw,interval_work=iw,final_work=fw,**costs)
        if r.work>total_budget:raise AssertionError('paired graph budget')
        return r
    if s!='verified':return SeededGraphBatch(finish('unqualified',s),False,0,0,'preparation_refused')
    cap=total_budget-sum(costs[k]for k in costs if k!='graph_builds')-FINAL
    maximum=_max_mono_root_topology_audit_current(world,v,g,q.owner,cap*task.maximum_share//100)
    z=_seeded_interval_current(g,v,cap-maximum.work,task.interval_method,maximum,mode);interval=z.result
    if not _pin_current(binding,world,q):
        r=finish('unqualified','final_current_pin_mismatch',ms=maximum.status,ins=interval.status,mw=maximum.work,iw=interval.work,fw=FINAL)
    else:
        m=maximum if maximum.independently_optimal and z.reason not in ('malformed_maximum','seed_lower_audit') and not z.reason.startswith('seed:') else None;i=interval if interval.ok else None
        status='complete_both'if m is not None and i is not None else'partial_verified'if m is not None or i is not None else'unqualified'
        r=finish(status,'explicit_distinct_structural_objectives',m,i,maximum.status,interval.status,maximum.work,interval.work,FINAL)
    return SeededGraphBatch(r,z.used_seed,z.seed_size,z.seed_cost,z.reason)
