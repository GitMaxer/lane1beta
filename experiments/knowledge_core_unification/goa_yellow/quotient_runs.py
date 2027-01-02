"""Exact representative-index run compression/expansion for verified true twins.

Samples quotient rows with contiguous representative shifts; independently
expands all positive/forbidden full rows using reverse runs and duplicate tails.
Actual HKB duplicate labels re-read and verified. Same integer count solver;
partial counts never saturated except its established safe universal rule.
Optional singleton-only bypass to generic pruned solver (no symmetry gain).
"""
from dataclasses import dataclass,replace
from typing import Any
try:
    from .relaxed_quotient import (Quotient,QuotientParity,CountSolve,_partition_masks,_groups_from_view,_solve_counts,_parameters,ENTRY,CONTRACT)
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .proposition_diversity import _actual_entries
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import SearchResult,MAX_VERTICES
    from .relaxed_core import relaxed_core_max
    from .budget_audit import audit_relaxed_core,worst_case_audit_reserve
except ImportError:
    from relaxed_quotient import (Quotient,QuotientParity,CountSolve,_partition_masks,_groups_from_view,_solve_counts,_parameters,ENTRY,CONTRACT)
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from proposition_diversity import _actual_entries
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import SearchResult,MAX_VERTICES
    from relaxed_core import relaxed_core_max
    from budget_audit import audit_relaxed_core,worst_case_audit_reserve

ROUTES=('always_run','singleton_bypass')

@dataclass(frozen=True)
class RunParity:
    status: str
    reason: str
    work: int
    runs: int=0
    tail_groups: int=0
    @property
    def ok(self):return self.status=='verified'

@dataclass(frozen=True)
class RunQueryResult:
    owner: str
    generation: str
    scope: str
    scope_version: str
    status: str
    reason: str
    route: str
    verification: Any
    graph_work: int
    gate_work: int
    group_work: int
    parity: RunParity|None
    quotient: Quotient|None
    count_solve: CountSolve|None
    search: SearchResult|None
    generic_solver_work: int
    generic_audit_work: int
    runs: int
    budget: int
    contract: str=CONTRACT
    epistemic_kind: str='hypothesis'
    @property
    def verification_work(self):return self.verification.work_units if self.verification is not None else 0
    @property
    def work(self):
        return self.verification_work+self.graph_work+self.gate_work+self.group_work+(self.parity.work if self.parity else 0)+(self.count_solve.work if self.count_solve else 0)+self.generic_solver_work+self.generic_audit_work
    @property
    def ok(self):return self.status=='verified' and self.search is not None


def _forward_runs(groups,m):
    raw=[]
    for j,g in enumerate(groups):
        m.pay(4);i=g[0]
        if raw and i==raw[-1][0]+raw[-1][2] and j==raw[-1][1]+raw[-1][2]:
            a,b,k=raw[-1];raw[-1]=(a,b,k+1)
        else:raw.append((i,j,1))
    out=[]
    for a,b,k in raw:m.pay(2,2);out.append((a,b,(1<<k)-1))
    m.pay(1+len(out));return tuple(out)


def _reverse_runs(groups,n,m):
    # Independent inverse layout: map exact full representative index, scan
    # full canonical row order, grouping only contiguous quotient/full runs.
    m.pay(2+2*len(groups));representatives={g[0]:i for i,g in enumerate(groups)}
    raw=[]
    for full in range(n):
        m.pay(2);j=representatives.get(full)
        if j is None:continue
        m.pay(2)
        if raw and full==raw[-1][0]+raw[-1][2] and j==raw[-1][1]+raw[-1][2]:
            a,b,k=raw[-1];raw[-1]=(a,b,k+1)
        else:raw.append((full,j,1))
    out=[]
    for a,b,k in raw:m.pay(2,2);out.append((a,b,(1<<k)-1))
    m.pay(1+len(out));return tuple(out)


def _make_run_quotient(graph,groups,labels,m):
    # Partition checked before sampling; full parity MUST follow, since
    # representative sampling alone says nothing about group equivalence.
    masks=_partition_masks(graph,groups,m);m.pay(2);m.need(type(labels) is tuple and len(labels)==len(groups),'label_shape')
    runs=_forward_runs(groups,m);rows=[];hard=[]
    for g in groups:
        m.pay(3);r=graph.rows[g[0]];f=graph.forbidden[g[0]];pos=bad=0
        for a,b,mask in runs:
            m.pay(1,8);pos|=((r>>a)&mask)<<b;bad|=((f>>a)&mask)<<b
        m.pay(2);rows.append(pos);hard.append(bad)
    m.pay(3+2*len(groups));return Quotient(graph.ids,groups,labels,masks,tuple(rows),tuple(hard)),len(runs)


def _verify_run_expansion(graph,q,m):
    m.pay(5+graph.size);m.need(type(q) is Quotient and q.ids==graph.ids,'quotient_id_pin')
    masks=_partition_masks(graph,q.groups,m);k=len(masks)
    m.pay(4+k);m.need(q.masks==masks and type(q.labels) is tuple and len(q.labels)==k and
                      type(q.rows) is tuple and type(q.forbidden) is tuple and len(q.rows)==len(q.forbidden)==k,'quotient_shape')
    runs=_reverse_runs(q.groups,graph.size,m)
    tails=[];multi=0;tail_count=0
    for i,g in enumerate(q.groups):
        m.pay(2,2);tail=masks[i]^(1<<g[0]);tails.append(tail)
        if tail:m.pay(1,2);multi|=1<<i;tail_count+=1
    m.pay(2,2);allg=(1<<k)-1
    for i,g in enumerate(q.groups):
        m.pay(4,4);r=q.rows[i];f=q.forbidden[i]
        m.need(type(r) is int and type(f) is int and 0<=r<=allg and 0<=f<=allg and
               not ((r|f)&(1<<i)) and not r&f,'quotient_relation_shape')
        expected=masks[i];bad=0
        for a,b,mask in runs:
            m.pay(1,8);expected|=((r>>b)&mask)<<a;bad|=((f>>b)&mask)<<a
        m.pay(1,2);rp=r&multi;fp=f&multi
        while rp:
            m.pay(2,5);bit=rp&-rp;j=bit.bit_length()-1;rp^=bit;expected|=tails[j]
        while fp:
            m.pay(2,5);bit=fp&-fp;j=bit.bit_length()-1;fp^=bit;bad|=tails[j]
        for v in g:
            m.pay(2,3);m.need(graph.rows[v]==expected^(1<<v) and graph.forbidden[v]==bad,'full_row_twin_parity')
    return len(runs),tail_count


def verify_run_quotient(graph,q,*,budget:int)->RunParity:
    """Detached structural audit, not an HKB current-view authorization."""
    m=_Meter(budget,graph.size)
    try:r,t=_verify_run_expansion(graph,q,m);return RunParity('verified','all_full_rows',m.work,r,t)
    except _Budget:return RunParity('budget_exhausted','parity_budget',m.work)
    except _Refuse as e:return RunParity('refused',str(e),m.work)


def build_run_quotient(graph,groups,*,budget:int):
    """Detached partition construction with mandatory independent full parity."""
    m=_Meter(budget,graph.size)
    try:
        m.pay(1);m.need(type(groups) is tuple and len(groups)<=graph.size,'group_shape')
        m.pay(1+len(groups));q,r=_make_run_quotient(graph,groups,tuple(None for _ in groups),m)
        reverse,t=_verify_run_expansion(graph,q,m);m.need(r==reverse,'run_layout_mismatch')
        return q,RunParity('verified','all_full_rows',m.work,r,t)
    except _Budget:return None,RunParity('budget_exhausted','constructor_or_parity_budget',m.work)
    except _Refuse as e:return None,RunParity('refused',str(e),m.work)


def _audit_actual_run(world,view,owner,graph,q,budget):
    m=_Meter(budget,graph.size)
    try:
        _pin(world,owner,view.generation,view.context,view.scope_version,m)
        actual,_=_actual_entries(world,view,m);n=len(actual)
        m.pay(3+2*graph.size+n*(3+max(1,n.bit_length())))
        lookup={key:i for i,key in enumerate(graph.ids)};ordered=sorted(actual,key=lambda e:(e.source,e.proposition,e.id))
        groups=[];key=None;members=[]
        for e in ordered:
            m.pay(4);k=e.source,e.proposition;m.need(e.id in lookup,'audit_group_foreign_id')
            if k!=key:
                if key is not None:m.pay(1+len(members));groups.append((tuple(members),key))
                key=k;members=[]
            members.append(lookup[e.id])
        if key is not None:m.pay(1+len(members));groups.append((tuple(members),key))
        m.pay(3+len(groups)*(3+max(1,len(groups).bit_length())));groups.sort(key=lambda z:z[0][0])
        m.need(tuple(g for g,k in groups)==q.groups and tuple(k for g,k in groups)==q.labels,'actual_duplicate_partition_mismatch')
        r,t=_verify_run_expansion(graph,q,m);_pin(world,owner,view.generation,view.context,view.scope_version,m)
        return RunParity('verified','actual_groups_all_full_rows',m.work,r,t)
    except _Budget:return RunParity('budget_exhausted','parity_budget',m.work)
    except _Refuse as e:return RunParity('refused',str(e),m.work)


def _has_duplicate(view,m):
    m.pay(2);seen=set()
    for e in view.edges:
        m.pay(4);key=e.source,e.subject,e.predicate,e.object
        if key in seen:return True
        seen.add(key)
    return False


def qualified_relaxed_run_quotient(world,view,verification_budget,*,owner:str,total_budget:int,k=None,numerator=None,denominator=None,route='always_run')->RunQueryResult:
    from .extraction import verify_current_view
    return _qualified_run(world,view,verification_budget,owner,total_budget,k,numerator,denominator,route,verify_current_view)


def _qualified_run(world,view,vb,owner,total_budget,k,numerator,denominator,route,verify_current_view):
    _parameters(k,numerator,denominator)
    if route not in ROUTES or type(total_budget) is not int or total_budget<0:raise ValueError('route or budget')
    v=None;graph_work=gate_work=group_work=gs=ga=runs=0;parity=None;q=None;count=None;search=None;selected_route='none'
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason):
        return RunQueryResult(owner,gen,scope,sv,status,reason,selected_route,v,graph_work,gate_work,group_work,parity,
                              q if parity and parity.ok else None,count,search,gs,ga,runs,total_budget)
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
    count=_solve_counts(graph,q,remaining-8,k=k,numerator=numerator,denominator=denominator,mode='count_pruned')
    if not count.ok:return finish(count.status,count.reason)
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,gen,scope,sv,fm)
    except _Refuse as e:
        group_work+=fm.work;count=replace(count,status='refused',reason=str(e),search=None,counts=())
        return finish('refused',str(e))
    group_work+=fm.work;search=count.search
    return finish('verified','run_quotient_hypothesis')
