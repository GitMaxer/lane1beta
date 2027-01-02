"""Explicit all-actual-rows K3 interval shortcut, same-call current graph.

No independent upper graph traversal is needed: all feasible witnesses are
subsets of the actual n rows. Independently validate the full lower on the
actual graph and verify trivial upper n. Not HKB support or native output.
"""
from dataclasses import dataclass,replace
from .qualified_graph_batch import (GraphBatchTask,GraphBatchRead,_check_inputs,_prepare,_pin_current,
  _max_mono_root_topology_audit_current,_interval_current,FINAL)
from .direct_relaxed_interval import DirectLower,DirectUpper,DirectInterval,_audit_lower,_upper_audit
from .allocated_relaxed_interval import allocated_graph_interval
from .seeded_graph_batch import _seed_current,_seed_cost,_seeded_interval_current,M
from .grouped_fact_masks import _Meter,_Budget,_Refuse

MODES=('full_exact','mapped_trivial','allocated_control')
GATE=3
@dataclass(frozen=True)
class FullVertexInterval:
    interval:DirectInterval
    used_full:bool
    reason:str
    gate:int
    audit:int
    inconsistent:bool=False

def _full_current(graph,view,budget,method,maximum,mode):
    w=max(1,(graph.size+63)//64);n=graph.size
    if mode=='allocated_control':
        if method!='direct_cover':raise ValueError('allocated direct control')
        a=allocated_graph_interval(graph,budget,k=3).result
        return FullVertexInterval(a,False,'allocated_existing',0,0)
    if mode not in MODES:raise ValueError('explicit full-vertex mode')
    def ordinary(reason,gate=0):
        r=_interval_current(graph,view,budget-gate,method)
        return FullVertexInterval(replace(r,budget=budget,common_work=r.common_work+gate),False,reason,gate,0)
    if budget<GATE:return ordinary('gate_budget')
    # Constant decision only, charged even on non-full negative. Already
    # certified current max and actual graph size are same-call local values.
    if not maximum.independently_optimal or maximum.count!=n:return ordinary('not_all_actual_rows',GATE)
    # Independent trivial upper audit and independent exact full lower audit.
    # No graph pair scan, greedy extension, color cover, or unmetered witness
    # reconstruction; graph.ids is already an immutable canonical tuple.
    mapcap=4+n+(6+w+n*(5+9*w));upcap=5+w
    need=(mapcap if mode=='full_exact'else _seed_cost(n,n))+upcap
    if budget-GATE<need:return ordinary('full_proof_budget',GATE)
    if mode=='mapped_trivial':
        lower,spent,why=_seed_current(graph,maximum,budget-GATE-upcap)
        if lower is None:
            return FullVertexInterval(DirectInterval('refused',why,None,None,GATE+spent,budget),False,why,GATE,spent,True)
    else:
        m=_Meter(budget-GATE-upcap,n)
        try:
            m.pay(4+n)
            m.need(type(maximum.witness)is tuple and maximum.witness==graph.ids and len(graph.ids)==n,'full_row_identity')
            mask=graph.all_vertices;ws=graph.ids
            ok,aw=_audit_lower(graph,mask,ws,(),m.budget-m.work,3,None,None)
            if not ok:
                return FullVertexInterval(DirectInterval('refused','full_lower_audit',None,None,GATE+m.work+aw,budget),False,'full_lower_audit',GATE,aw,True)
            lower=DirectLower(mask,ws,(),m.work,aw,True)
        except (_Budget,_Refuse)as ex:
            return FullVertexInterval(DirectInterval('refused','full:'+str(ex),None,None,GATE+m.work,budget),False,'full_identity',GATE,m.work,True)
    ok,aw=_upper_audit(graph,(),(),n,budget-GATE-lower.total,3,None,None)
    upper=DirectUpper((),(),n,0,aw,ok)
    if not ok or len(lower.witness)!=n:
        return FullVertexInterval(DirectInterval('refused','full_upper_audit',lower,upper,GATE,budget),False,'full_upper_audit',GATE,lower.audit_work+aw,True)
    r=DirectInterval('verified','all_actual_rows_exact_k3_interval',lower,upper,GATE,budget)
    if r.work>budget or not r.independently_optimal:raise AssertionError('full vertex interval')
    return FullVertexInterval(r,True,'all_actual_rows',GATE,lower.audit_work+aw)

@dataclass(frozen=True)
class FullVertexGraphBatch:
    batch:GraphBatchRead
    used_full:bool
    reason:str
    gate:int
    audit:int

def read_full_vertex_graph_batch(binding,world,task,*,extraction_budget,total_budget,mode):
    if type(task)is not GraphBatchTask or task.maximum_method!=M or task.fallback or mode not in MODES:raise ValueError('explicit V3 full-vertex objective')
    _check_inputs(binding,world,task,extraction_budget,total_budget);q=task.request
    s,v,g,costs=_prepare(binding,world,q,extraction_budget,total_budget,build=True)
    def finish(status,reason,maxr=None,interval=None,ms='unattempted',ins='unattempted',mw=0,iw=0,fw=0):
        r=GraphBatchRead(status,reason,task,maxr,interval,ms,ins,total_budget,maximum_work=mw,interval_work=iw,final_work=fw,**costs)
        if r.work>total_budget:raise AssertionError('graph-batch budget')
        return r
    if s!='verified':return FullVertexGraphBatch(finish('unqualified',s),False,'preparation_refused',0,0)
    cap=total_budget-sum(costs[k]for k in costs if k!='graph_builds')-FINAL
    maximum=_max_mono_root_topology_audit_current(world,v,g,q.owner,cap*task.maximum_share//100)
    z=_full_current(g,v,cap-maximum.work,task.interval_method,maximum,mode);interval=z.interval
    if not _pin_current(binding,world,q):r=finish('unqualified','final_current_pin_mismatch',ms=maximum.status,ins=interval.status,mw=maximum.work,iw=interval.work,fw=FINAL)
    else:
        m=maximum if maximum.independently_optimal and not z.inconsistent else None;i=interval if interval.ok else None
        status='complete_both'if m is not None and i is not None else'partial_verified'if m is not None or i is not None else'unqualified'
        r=finish(status,'explicit_distinct_structural_objectives',m,i,maximum.status,interval.status,maximum.work,interval.work,FINAL)
    return FullVertexGraphBatch(r,z.used_full,z.reason,z.gate,z.audit)
