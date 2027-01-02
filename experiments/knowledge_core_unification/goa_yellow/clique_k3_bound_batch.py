"""Independent max-clique proof ⇒ K3 upper min(n,3ω), same actual graph.

For any feasible K3 subset, the complement induced on that subset has
maximum degree ≤2, hence a greedy 3-coloring. Each color is a positive
compatibility clique of size ≤ independently proved ω. Hard conflicts
are ignored only in this upper inequality. No quasi-clique transfer.
"""
from dataclasses import dataclass,replace
from .qualified_graph_batch import (GraphBatchTask,GraphBatchRead,MaximumObjective,_check_inputs,
    _prepare,_pin_current,_max_mono_root_topology_audit_current,FINAL)
from .monochromatic_triangle import MonoDirectResult
from .root_certificate import RootCertificateResult
from .budget_audit import AuditReceipt
from .cardinality_topology import CardinalityAudit
from .direct_relaxed_interval import DirectInterval
from .allocated_relaxed_interval import _extension
from .seeded_graph_batch import _seed_current,_seeded_interval_current,M
from .full_vertex_graph_batch import _full_current

GATE=3
PRODUCTION=6
AUDIT=18
FEE=PRODUCTION+AUDIT
MODES=('combined','bound_only')

@dataclass(frozen=True)
class CliqueK3Upper:
    theorem:str
    n:int
    omega:int
    upper:int
    maximum_proof_kind:str
    other_upper:object|None
    work:int
    audit_work:int
    ok:bool
    @property
    def total(self):return self.work+self.audit_work+(self.other_upper.total if self.other_upper is not None else 0)

def _receipt_kind(maximum):
    # This is NOT a public authentication API. The exact current graph max
    # producer and independently qualified proof already ran in this call.
    # Check its local immutable result fields/identity before derivation;
    # mathematical upper is explicitly dependent on that exact proof.
    if type(maximum)is not MaximumObjective or maximum.status!='verified' or maximum.independently_optimal is not True:
        return None
    s=maximum.count;ws=maximum.witness;e=maximum.evidence;a=maximum.audit
    if type(s)is not int or type(ws)is not tuple or len(ws)!=s:return None
    if type(e)is MonoDirectResult and a is None:
        if e.complete and e.independently_complete and e.maximum==s and e.witness is ws:return 'monochromatic_triangle_free'
    elif type(e)is RootCertificateResult and type(a)is AuditReceipt:
        if a.ok and a.independently_certified and e.search.complete and e.independent_upper==s and e.search.witness is ws:return 'root_independent_upper'
    elif type(e)is tuple and len(e)==2 and type(a)is tuple and len(a)==2:
        mono,root=e;wa,ca=a
        if type(mono)is MonoDirectResult and type(root)is RootCertificateResult and type(wa)is AuditReceipt and type(ca)is CardinalityAudit:
            if mono.status=='not_qualified' and wa.ok and root.search.complete and root.search.witness is ws and ca.ok and ca.exact_upper==s and ca.cardinality==s:return 'current_topology_independent_upper'
    return None

def _audit_arithmetic(graph,maximum,claimed,prior):
    # Independently recompute from concrete already-audited proof receipt,
    # never trust incoming claimed arithmetic or an unverified other upper.
    kind=_receipt_kind(maximum)
    if kind is None or not 0<=maximum.count<=graph.size:return False,kind
    limit=graph.size
    if prior is not None and prior.ok:
        if type(prior.upper)is not int or not 0<=prior.upper<=limit:return False,kind
        limit=prior.upper
    correct=min(limit,graph.size,3*maximum.count)
    return type(claimed)is int and claimed==correct,kind

def _derived_upper(graph,maximum,prior):
    # Fixed production and independent arithmetic replay fees prepaid by
    # trusted caller; prior.total (including failed attempt) retained.
    n=graph.size;s=maximum.count
    if type(s)is not int or not 0<=s<=n:
        return CliqueK3Upper('complement_degree2_three_clique_cover',n,-1,n,'invalid',prior,PRODUCTION,AUDIT,False)
    claimed=min(n,3*s,prior.upper if prior is not None and prior.ok else n)
    ok,kind=_audit_arithmetic(graph,maximum,claimed,prior)
    return CliqueK3Upper('complement_degree2_three_clique_cover',n,s,claimed,kind or'invalid',prior,PRODUCTION,AUDIT,ok)

@dataclass(frozen=True)
class DerivedInterval:
    interval:DirectInterval
    used_bound:bool
    reason:str
    inconsistent:bool=False

def _current_interval(graph,view,budget,method,maximum,mode):
    if mode not in MODES:raise ValueError('explicit K3 max-derived bound mode')
    def ordinary(reason,gate=0):
        z=_seeded_interval_current(graph,view,budget-gate,method,maximum,'upper_first')
        r=z.result
        return DerivedInterval(replace(r,budget=budget,common_work=r.common_work+gate),False,reason)
    if budget<GATE:return ordinary('gate_budget')
    if not maximum.independently_optimal:return ordinary('max_unqualified',GATE)
    n=graph.size;s=maximum.count
    # n case has independent exact full-vertex shortcut. Other 3ω≥n cases
    # cannot tighten trivial n and are left on strongest existing seed path.
    if type(s)is not int or not 0<=s<=n:
        return DerivedInterval(DirectInterval('refused','bad_max_count',None,None,GATE,budget),False,'bad_max_count',True)
    if s==n:
        z=_full_current(graph,view,budget-GATE,method,maximum,'full_exact');r=z.interval
        return DerivedInterval(replace(r,budget=budget,common_work=r.common_work+GATE),False,z.reason,z.inconsistent)
    if 3*s>=n:return ordinary('trivial_bound',GATE)
    if budget-GATE<FEE:return ordinary('bound_fee_budget',GATE)
    room=budget-GATE-FEE
    if mode=='combined':
        z=_seeded_interval_current(graph,view,room,method,maximum,'upper_first');base=z.result
        # Invalid internal seed is not repaired by derived bound.
        if z.reason.startswith('seed:') or z.reason in ('malformed_maximum','seed_lower_audit'):
            return DerivedInterval(replace(base,budget=budget,common_work=base.common_work+GATE),False,z.reason,True)
        lower=base.lower;prior=base.upper;common=base.common_work+GATE
        if lower is None or not lower.ok:
            return DerivedInterval(replace(base,budget=budget,common_work=common),False,'lower_unqualified')
        # Upper arithmetic check only after prior lower is independently
        # qualified. Prior failure work remains part of derived total.
        up=_derived_upper(graph,maximum,prior)
    else:
        seed,spent,why=_seed_current(graph,maximum,room)
        if seed is None:
            if why=='seed_budget':return ordinary('seed_budget',GATE)
            return DerivedInterval(DirectInterval('refused',why,None,None,GATE+spent,budget),False,why,True)
        up=_derived_upper(graph,maximum,None);common=GATE
        if not up.ok:
            return DerivedInterval(DirectInterval('refused','derived_arithmetic',seed,up,common,budget),False,'derived_arithmetic',True)
        lower=seed if len(seed.witness)==up.upper else _extension(graph,seed,room-seed.total,3,None,None)
    if not up.ok or not lower.ok or len(lower.witness)>up.upper:
        r=DirectInterval('refused','derived_interval_audit',lower,up,common,budget)
        return DerivedInterval(r,False,'derived_interval_audit',not up.ok or (lower.ok and len(lower.witness)>up.upper))
    r=DirectInterval('verified','max_clique_derived_k3_interval',lower,up,common,budget)
    if r.work>budget:raise AssertionError('derived interval pooled cap')
    return DerivedInterval(r,True,'combined_bound'if mode=='combined'else'bound_only')

@dataclass(frozen=True)
class DerivedGraphBatch:
    batch:GraphBatchRead
    used_bound:bool
    reason:str

def read_clique_bound_graph_batch(binding,world,task,*,extraction_budget,total_budget,mode):
    if type(task)is not GraphBatchTask or task.maximum_method!=M or task.fallback or mode not in MODES:raise ValueError('explicit V3 K3 max-derived objective')
    _check_inputs(binding,world,task,extraction_budget,total_budget);q=task.request
    s,v,g,costs=_prepare(binding,world,q,extraction_budget,total_budget,build=True)
    def finish(status,reason,maxr=None,interval=None,ms='unattempted',ins='unattempted',mw=0,iw=0,fw=0):
        r=GraphBatchRead(status,reason,task,maxr,interval,ms,ins,total_budget,maximum_work=mw,interval_work=iw,final_work=fw,**costs)
        if r.work>total_budget:raise AssertionError('paired graph budget')
        return r
    if s!='verified':return DerivedGraphBatch(finish('unqualified',s),False,'preparation_refused')
    cap=total_budget-sum(costs[k]for k in costs if k!='graph_builds')-FINAL
    maximum=_max_mono_root_topology_audit_current(world,v,g,q.owner,cap*task.maximum_share//100)
    z=_current_interval(g,v,cap-maximum.work,task.interval_method,maximum,mode);interval=z.interval
    if not _pin_current(binding,world,q):r=finish('unqualified','final_current_pin_mismatch',ms=maximum.status,ins=interval.status,mw=maximum.work,iw=interval.work,fw=FINAL)
    else:
        m=maximum if maximum.independently_optimal and not z.inconsistent else None;i=interval if interval.ok else None
        status='complete_both'if m is not None and i is not None else'partial_verified'if m is not None or i is not None else'unqualified'
        r=finish(status,'explicit_distinct_structural_objectives',m,i,maximum.status,interval.status,maximum.work,interval.work,FINAL)
    return DerivedGraphBatch(r,z.used_bound,z.reason)
