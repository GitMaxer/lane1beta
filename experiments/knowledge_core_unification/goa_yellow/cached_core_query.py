"""Current verified HKB wrapper for exact lazy per-reduce degree-sum cache.
Count solver k-plex/QC; support delta k3 only. Full quotient row parity and
actual witness audit mandatory, same run representation and singleton guard.
"""
from dataclasses import dataclass,replace
try:
    from .quotient_runs import (RunQueryResult,ROUTES,_has_duplicate,_make_run_quotient,_audit_actual_run)
    from .relaxed_quotient import (_parameters,_groups_from_view,ENTRY)
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
    from .relaxed_core import relaxed_core_max
    from .budget_audit import audit_relaxed_core,worst_case_audit_reserve
    from .degree_sum_cache import MODES,CacheStats
    from .cached_core_count import cached_count_solve
    from .cached_core_delta import cached_delta_solve
    from .kplex_support_delta import DeltaStats
except ImportError:
    from quotient_runs import (RunQueryResult,ROUTES,_has_duplicate,_make_run_quotient,_audit_actual_run)
    from relaxed_quotient import (_parameters,_groups_from_view,ENTRY)
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES
    from relaxed_core import relaxed_core_max
    from budget_audit import audit_relaxed_core,worst_case_audit_reserve
    from degree_sum_cache import MODES,CacheStats
    from cached_core_count import cached_count_solve
    from cached_core_delta import cached_delta_solve
    from kplex_support_delta import DeltaStats

@dataclass(frozen=True)
class CacheReceipt:
    active_builds: int
    compiled_positive: int
    compiled_complement: int
    hits: int
    compile_terms: int
    updates: int
    watcher_terms: int
    invalidations: int

@dataclass(frozen=True)
class CachedQueryResult:
    result: RunQueryResult
    solver: str
    sum_mode: str
    cache: CacheReceipt
    delta: DeltaStats
    @property
    def work(self):return self.result.work
    @property
    def ok(self):return self.result.ok
    @property
    def search(self):return self.result.search
    @property
    def quotient(self):return self.result.quotient

def qualified_cached_core(world,view,verification_budget,*,owner:str,total_budget:int,k=None,numerator=None,denominator=None,route='singleton_bypass',solver='count',sum_mode='minimum')->CachedQueryResult:
    from .extraction import verify_current_view
    return _qualified_cached(world,view,verification_budget,owner,total_budget,k,numerator,denominator,route,solver,sum_mode,verify_current_view)

def _qualified_cached(world,view,vb,owner,total_budget,k,numerator,denominator,route,solver,sum_mode,verify_current_view):
    _parameters(k,numerator,denominator)
    if solver not in ('count','support_delta') or sum_mode not in MODES or route not in ROUTES or type(total_budget) is not int or total_budget<0:raise ValueError('solver/mode/route/budget')
    if solver=='support_delta' and (k!=3 or route!='always_run'):raise ValueError('support delta only k3 always_run')
    sumstats=CacheStats();deltastats=DeltaStats()
    v=None;graph_work=gate_work=group_work=gs=ga=runs=0;parity=None;q=None;count=None;search=None;selected_route='none'
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason):
        r=RunQueryResult(owner,gen,scope,sv,status,reason,selected_route,v,graph_work,gate_work,group_work,parity,
                         q if parity and parity.ok else None,count,search,gs,ga,runs,total_budget)
        return CachedQueryResult(r,solver,sum_mode,CacheReceipt(sumstats.active_builds,sumstats.compiled_positive,sumstats.compiled_complement,sumstats.hits,sumstats.compile_terms,sumstats.updates,sumstats.watcher_terms,sumstats.invalidations),deltastats)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    group_work=ENTRY;v=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-ENTRY-v.work_units
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry_budget')
    rep,_=_from_verified_edges(world,view,owner,remaining);graph_work=rep.work
    if not rep.ok:return finish(rep.status,'graph:'+rep.reason)
    graph=rep.graph;remaining-=graph_work
    if route=='singleton_bypass':
        gm=_Meter(remaining,graph.size)
        try:duplicate=_has_duplicate(view,gm)
        except _Budget:gate_work=gm.work;return finish('budget_exhausted','duplicate_gate_budget')
        gate_work=gm.work;remaining-=gate_work
        if not duplicate:
            selected_route='singleton_generic'
            # No quotient state-space compression. Generic pruned bitset
            # solver under same remaining cap, half of residual reserved for
            # independent local audit, bounded by existing safe reserve.
            if remaining<8:return finish('budget_exhausted','final_pin_reserve')
            available=remaining-8
            param={'k':k} if k is not None else {'numerator':numerator,'denominator':denominator}
            kind='relaxed_core_kplex' if k is not None else 'relaxed_core_qc'
            reserve=min(worst_case_audit_reserve(graph.size,kind,**param),available//2)
            sb=available-reserve;r=relaxed_core_max(graph,sb,mode='pruned',**param);gs=r.search.work
            a=audit_relaxed_core(graph,r,solver_budget=sb,audit_budget=available-gs,mode='pruned',**param);ga=a.work
            if not a.ok:return finish(a.status,'generic_audit:'+a.reason)
            fm=_Meter(8,graph.size)
            try:_pin(world,owner,gen,scope,sv,fm)
            except _Refuse as e:group_work+=fm.work;return finish('refused',str(e))
            group_work+=fm.work;search=r.search;return finish('verified','singleton_generic_hypothesis')
    selected_route='run_quotient';m=_Meter(remaining,graph.size)
    try:
        _pin(world,owner,gen,scope,sv,m);groups,labels=_groups_from_view(graph,view,m);q,runs=_make_run_quotient(graph,groups,labels,m);group_work=ENTRY+m.work
    except _Budget:group_work=ENTRY+m.work;return finish('budget_exhausted','run_constructor_budget')
    except _Refuse as e:group_work=ENTRY+m.work;return finish('refused',str(e))
    remaining-=m.work;parity=_audit_actual_run(world,view,owner,graph,q,remaining)
    if not parity.ok:return finish(parity.status,parity.reason)
    if parity.runs!=runs:return finish('refused','run_layout_mismatch')
    remaining-=parity.work
    if remaining<8:return finish('budget_exhausted','final_pin_reserve')
    if solver=='count':count,sumstats=cached_count_solve(graph,q,remaining-8,k=k,numerator=numerator,denominator=denominator,sum_mode=sum_mode)
    else:count,deltastats,sumstats=cached_delta_solve(graph,q,remaining-8,sum_mode=sum_mode)
    if not count.ok:return finish(count.status,count.reason)
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,gen,scope,sv,fm)
    except _Refuse as e:
        group_work+=fm.work;count=replace(count,status='refused',reason=str(e),search=None,counts=())
        return finish('refused',str(e))
    group_work+=fm.work;search=count.search
    return finish('verified','run_quotient_hypothesis')
