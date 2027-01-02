"""Explicit residual-only K3 upper by independently audited no-cross cover.

For feasible K3 S intersecting >=2 positive-edge components, choose vertices
in distinct parts A,B. Each misses every selected vertex outside its part,
so |S|-|A∩S|<=2 and |S|-|B∩S|<=2; disjoint counts imply |S|<=4.
A witness inside one part has size <= min(n_i,3ω_i_upper), where the already
independent global max ω is a valid per-part upper, and n_i is exact.
No local optimum assertion or global graph metadata. Hard forbidden ignored
only in upper; all actual lower checks established separately.
"""
from dataclasses import dataclass,replace
from .qualified_graph_batch import (GraphBatchTask,GraphBatchRead,_check_inputs,_prepare,
    _pin_current,_max_mono_root_topology_audit_current,FINAL)
from .post_clique_k3_bound_batch import _post_current,M
from .clique_k3_bound_batch import _receipt_kind
from .direct_relaxed_interval import DirectInterval
from .grouped_fact_masks import _Meter,_Budget,_Refuse

GATE=4
class _NoGain(Exception):pass

def _reserve(n,w):
    # full proposal max n outer starts, n row visits, n part outputs;
    # full independent cover audit n headers+n row tests+fixed proof.
    return (3+w)+n*((3+5*w)+(4+7*w)+(2+w))+(2+n*(1+w))+(14+2*w)+n*((5+5*w)+(3+4*w))

def _propose(graph,omega,prior_upper,m):
    m.pay(3,1);remaining=graph.all_vertices;out=[]
    while remaining:
        m.pay(3,5);bit=remaining&-remaining;remaining^=bit;todo=bit;part=bit
        while todo:
            m.pay(4,7);bit=todo&-todo;todo^=bit;i=bit.bit_length()-1
            added=graph.rows[i]&remaining;remaining^=added;todo|=added;part|=added
            # Any eventual verified part is at least this large. If this
            # local cap already cannot improve prior U, no full proposal
            # or independent audit should be paid. This is abstention only.
            if min(part.bit_count(),3*omega)>=prior_upper:raise _NoGain
        m.pay(2,1);out.append(part)
    return tuple(out)

def _audit(graph,maximum,parts,prior_upper,claimed,budget):
    m=_Meter(budget,graph.size);n=graph.size
    try:
        m.pay(14,2);kind=_receipt_kind(maximum)
        m.need(kind is not None and type(parts)is tuple and len(parts)<=n and type(prior_upper)is int and 0<=prior_upper<=n,'component_proof_shape')
        omega=maximum.count;m.need(0<=omega<=n,'component_max_count')
        covered=0;caps=[];sizes=[]
        for part in parts:
            m.pay(5,5)
            m.need(type(part)is int and 0<part<=graph.all_vertices and not part&covered,'component_overlap')
            covered|=part;size=part.bit_count();sizes.append(size)
            # global independently exact ω is an upper for each induced part;
            # local size also upper, no local maximum search or claim.
            cap=min(size,omega);caps.append(cap)
            rows=part
            while rows:
                m.pay(3,4);b=rows&-rows;i=b.bit_length()-1;rows^=b
                m.need(not graph.rows[i]&~part,'positive_cross_edge')
        m.need(covered==graph.all_vertices,'component_coverage')
        # Connectivity need not be trusted. Disjoint exact no-cross cover
        # suffices for spanning-witness bound and within-part caps.
        if len(parts)>=2:upper=max(min(4,n),max((min(a,3*b)for a,b in zip(sizes,caps)),default=0))
        else:upper=min(n,3*omega) if n else 0
        m.need(type(claimed)is int and claimed==min(prior_upper,upper),'component_bound_mismatch')
        return True,m.work,tuple(caps),kind
    except (_Budget,_Refuse):return False,m.work,(),None

@dataclass(frozen=True)
class ComponentK3Upper:
    theorem:str
    parts:tuple[int,...]
    local_clique_uppers:tuple[int,...]
    global_omega:int
    upper:int
    prior:object
    maximum_proof_kind:str
    work:int
    audit_work:int
    ok:bool
    @property
    def total(self):return self.prior.total+self.work+self.audit_work

@dataclass(frozen=True)
class ComponentInterval:
    interval:DirectInterval
    used:bool
    reason:str
    component_count:int
    paid:int
    inconsistent:bool=False

def _current_component(graph,view,budget,method,maximum,baseline='seeded'):
    z=_post_current(graph,view,budget,method,maximum,baseline);base=z.interval
    if z.inconsistent:return ComponentInterval(base,False,z.reason,0,0,True)
    if not base.ok or not maximum.independently_optimal:return ComponentInterval(base,False,'no_qualified_base',0,0)
    if base.L==base.U or base.U<=min(4,graph.size):return ComponentInterval(base,False,'no_possible_gain',0,0)
    n=graph.size;w=max(1,(n+63)//64)
    room=budget-base.work
    # Conservative full proof reserve. No decomposition work if independent
    # full coverage cannot be afforded. Actual units only charged on work.
    if room<GATE+_reserve(n,w):return ComponentInterval(base,False,'component_budget_abstain',0,0)
    m=_Meter(room,n);m.pay(GATE)
    def keep(reason,count=0):return ComponentInterval(replace(base,common_work=base.common_work+m.work),False,reason,count,m.work)
    s=maximum.count
    if type(s)is not int or not 0<=s<=n:
        return ComponentInterval(DirectInterval('refused','bad_max_count',base.lower,base.upper,base.common_work+m.work,budget),False,'bad_max_count',0,m.work,True)
    try:parts=_propose(graph,s,base.U,m)
    except _NoGain:return keep('component_no_gain')
    except _Budget:return keep('component_cutoff')
    # Producer computes count during bounded part iteration; the independent
    # replay recomputes exact sizes and local caps from actual masks.
    try:
        m.pay(2+len(parts),len(parts));p=max((min(x.bit_count(),3*s)for x in parts),default=0)
        candidate=min(base.U,max(min(4,n),p)if len(parts)>=2 else min(n,3*s))
    except _Budget:return keep('component_cutoff')
    if candidate>=base.U:return keep('component_no_gain',len(parts))
    ok,aw,local,kind=_audit(graph,maximum,parts,base.U,candidate,room-m.work)
    if not ok or candidate<base.L:
        # Fail closed on actual internal proof inconsistency. Budget escrow
        # should prevent independent cutoff; no candidate is published.
        rr=DirectInterval('refused','component_audit',base.lower,base.upper,base.common_work+m.work+aw,budget)
        return ComponentInterval(rr,False,'component_audit',len(parts),m.work+aw,True)
    up=ComponentK3Upper('no_cross_parts_k3_multi_part_cap4',parts,local,s,candidate,base.upper,kind or'invalid',m.work,aw,True)
    out=DirectInterval('verified','post_component_k3_interval',base.lower,up,base.common_work,budget)
    if out.work>budget or out.L!=base.L or out.U>=base.U:raise AssertionError('component budget/monotonicity')
    return ComponentInterval(out,True,'component_strict_gain',len(parts),m.work+aw)

@dataclass(frozen=True)
class ComponentGraphBatch:
    batch:GraphBatchRead
    used_component:bool
    reason:str
    component_count:int
    component_work:int

def read_component_k3_batch(binding,world,task,*,extraction_budget,total_budget,baseline='seeded'):
    if type(baseline) is not str or baseline not in ('seeded','fixed'):raise ValueError('explicit current interval baseline required')
    if type(task)is not GraphBatchTask or task.maximum_method!=M or task.fallback:raise ValueError('explicit V3 component objective')
    _check_inputs(binding,world,task,extraction_budget,total_budget);q=task.request
    s,v,g,costs=_prepare(binding,world,q,extraction_budget,total_budget,build=True)
    def finish(status,reason,maxr=None,interval=None,ms='unattempted',ins='unattempted',mw=0,iw=0,fw=0):
        r=GraphBatchRead(status,reason,task,maxr,interval,ms,ins,total_budget,maximum_work=mw,interval_work=iw,final_work=fw,**costs)
        if r.work>total_budget:raise AssertionError('paired graph budget')
        return r
    if s!='verified':return ComponentGraphBatch(finish('unqualified',s),False,'preparation_refused',0,0)
    cap=total_budget-sum(costs[k]for k in costs if k!='graph_builds')-FINAL
    maximum=_max_mono_root_topology_audit_current(world,v,g,q.owner,cap*task.maximum_share//100)
    z=_current_component(g,v,cap-maximum.work,task.interval_method,maximum,baseline);interval=z.interval
    if not _pin_current(binding,world,q):r=finish('unqualified','final_current_pin_mismatch',ms=maximum.status,ins=interval.status,mw=maximum.work,iw=interval.work,fw=FINAL)
    else:
        m=maximum if maximum.independently_optimal and not z.inconsistent else None;i=interval if interval.ok else None
        status='complete_both'if m is not None and i is not None else'partial_verified'if m is not None or i is not None else'unqualified'
        r=finish(status,'explicit_distinct_structural_objectives',m,i,maximum.status,interval.status,maximum.work,interval.work,FINAL)
    return ComponentGraphBatch(r,z.used,z.reason,z.component_count,z.paid)
