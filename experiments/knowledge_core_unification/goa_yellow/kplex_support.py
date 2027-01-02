"""Exact k=3 support-first true-twin quotient (NOT quasi-clique).

For a hard-compatible support with complement degree d_i<=2, universal
groups saturate multiplicity. Nonuniversal counts at most two. Extra copy
allowed exactly when every selected nonneighbor has base d_j=1, and all such
extras simultaneously feasible (each receiving degree-one vertex has one
nonneighbor). Thus closed-form best count vector for a fixed support.
Enumerate all feasible support prefixes (not just maximal). Always hypothesis.
"""
from dataclasses import replace
try:
    from .relaxed_quotient import (CountSolve,_charges,_reconstruct,_count_audit,_groups_from_view,ENTRY)
    from .quotient_runs import (_make_run_quotient,_audit_actual_run,build_run_quotient,RunQueryResult)
    from .operators import SearchResult,MAX_VERTICES
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .budget_audit import audit_search_result
except ImportError:
    from relaxed_quotient import (CountSolve,_charges,_reconstruct,_count_audit,_groups_from_view,ENTRY)
    from quotient_runs import (_make_run_quotient,_audit_actual_run,build_run_quotient,RunQueryResult)
    from operators import SearchResult,MAX_VERTICES
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from budget_audit import audit_search_result

MODES=('support_direct','support_pruned')


def _support_info(q,mult,nonadj,r,m):
    """Fixed-support exact score and masks; no integer count enumeration."""
    todo=r;nonuniversal=0;saturated=0;score=0;selected=[]
    m.pay(2)
    while todo:
        m.pay(4,8);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
        if q.forbidden[i]&r:return None
        d=(nonadj[i]&r).bit_count()
        if d>2:return None
        selected.append((i,bit,d))
        if d:
            nonuniversal|=bit;score+=1
            if d==2:saturated|=bit
        else:score+=mult[i]
    eligible=0
    for i,bit,d in selected:
        m.pay(2,2)
        if d and mult[i]>=2 and not(nonadj[i]&saturated):
            m.pay(0,1);eligible|=bit;score+=1
    return score,nonuniversal,saturated,eligible


def _counts_from_info(q,mult,r,info,m):
    score,nonuniversal,_,eligible=info;x=[]
    for i in range(q.size):
        m.pay(2,3);b=1<<i
        x.append(0 if not r&b else (2 if eligible&b else 1) if nonuniversal&b else mult[i])
    m.pay(1+len(x));m.need(sum(x)==score,'support_score_invariant')
    return tuple(x)


def _support_solve(graph,q,budget,mode):
    if mode not in MODES or type(budget) is not int or budget<0:raise ValueError('mode or budget')
    n=graph.size;t=q.size;escrow=sum(_charges(n,t,0,0))
    if escrow>budget:return CountSolve('budget_exhausted','initial_output_audit_escrow',None,(),0,0,0,0,0,0,0)
    m=_Meter(budget-escrow,t);best=tuple(0 for _ in range(t));bestsize=bestg=0;nodes=seedsize=reductions=forces=0
    complete=False
    def sum_mask(mask,counts):
        value=0
        while mask:
            m.pay(2,4);b=mask&-mask;i=b.bit_length()-1;mask^=b;value+=counts[i]
        return value
    def improve(r,info):
        nonlocal best,bestsize,bestg,escrow
        size=info[0]
        if size<=bestsize:return
        x=_counts_from_info(q,mult,r,info,m);todo=r;total=0
        while todo:
            m.pay(3,5);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
            deficit=sum_mask(nonadj[i]&r,x)
            if deficit>2 or q.forbidden[i]&r:raise AssertionError('support closed-form deficit')
            total+=x[i]*deficit
        m.pay(6)
        if total%2:raise AssertionError('asymmetric support deficit')
        g=total//2;new=sum(_charges(n,t,size,g))
        if m.work+new>budget:raise _Budget
        best,bestsize,bestg,escrow=x,size,g,new;m.budget=budget-new
    def filter_candidates(r,p,info):
        nonlocal reductions
        sat=info[2];todo=sat
        before=p
        while todo:
            m.pay(2,6);b=todo&-todo;i=b.bit_length()-1;todo^=b;p&=~nonadj[i]
        todo=p
        while todo:
            m.pay(2,7);b=todo&-todo;i=b.bit_length()-1;todo^=b
            if q.forbidden[i]&r or (nonadj[i]&r).bit_count()>2:
                m.pay(0,1);p&=~b
        m.pay(1,2);reductions+=(before&~p).bit_count()
        return p
    def upper_caps(r,p,info):
        # Counts of present groups can only decline when support extends.
        # For a future group j with existing nonneighbor i of d_i>=1,
        # adding j makes i saturated, thus x_j cannot exceed one.
        nonuniversal=info[1];eligible=info[3];caps=[]
        for i in range(t):
            m.pay(2,3);bit=1<<i
            if r&bit:
                caps.append((2 if eligible&bit else 1) if nonuniversal&bit else mult[i])
            elif p&bit:
                m.pay(1,2);miss=nonadj[i]&r
                caps.append(1 if miss&nonuniversal else min(mult[i],2) if miss else mult[i])
            else:caps.append(0)
        return caps
    def weighted_reduce(r,p,info):
        nonlocal reductions
        caps=upper_caps(r,p,info);target=bestsize+1;need=max(0,target-3)
        while True:
            m.pay(2+t)
            if sum(caps)<target:return 0
            todo=r|p;reject=0
            while todo:
                m.pay(3,6);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                d=caps[i]-1+sum_mask(q.rows[i],caps)
                if d<need:
                    if r&bit:return 0
                    m.pay(1,1);reject|=bit;caps[i]=0
            if not reject:return p
            m.pay(1,3);p&=~reject;reductions+=reject.bit_count()
            if not p:return 0
    def expand(r,p):
        nonlocal nodes,forces
        m.pay(1);nodes+=1
        info=_support_info(q,mult,nonadj,r,m)
        if info is None:raise AssertionError('support traversal infeasible prefix')
        improve(r,info);score=info[0]
        p=filter_candidates(r,p,info)
        if not p:return
        m.pay(1)
        if score+sum_mask(p,mult)<=bestsize:return
        if mode=='support_pruned':
            p=weighted_reduce(r,p,info)
            if not p:return
            # Force every group positive to all possible and selected groups.
            # Adding it at full multiplicity cannot lower any other's count.
            m.pay(1,1);universal=0;todo=p;allpossible=r|p
            while todo:
                m.pay(2,6);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                if not (nonadj[i]&allpossible):m.pay(0,1);universal|=bit
            if universal:
                m.pay(1,3);forces+=universal.bit_count();expand(r|universal,p&~universal);return
        weight=sum_mask(p,mult)
        while p:
            m.pay(3,7)
            if score+weight<=bestsize:return
            bit=p&-p;i=bit.bit_length()-1;p^=bit;weight-=mult[i]
            expand(r|bit,p&~q.forbidden[i])
    try:
        m.pay(3+t,2);mult=q.multiplicities;allg=(1<<t)-1
        nonadj=[]
        for i,row in enumerate(q.rows):m.pay(2,4);nonadj.append(allg&~row&~(1<<i))
        # Greedy feasible support prefix seed; keep best score even if a
        # later added group reduces multiplicity of formerly universal groups.
        r=0;info=(0,0,0,0)
        try:
            for i in range(t):
                m.pay(2,2);bit=1<<i
                if q.forbidden[i]&r:continue
                candidate=_support_info(q,mult,nonadj,r|bit,m)
                if candidate is not None:r|=bit;info=candidate;improve(r,info)
        finally:seedsize=bestsize
        if bestsize<n:expand(0,allg)
        complete=True
    except _Budget:pass
    if bestsize==n:complete=True
    solver_work=m.work;solver_budget=m.budget;R,A,Q=_charges(n,t,bestsize,bestg)
    if escrow!=R+A+Q:raise AssertionError('output escrow mismatch')
    witness,missing,reconstruction=_reconstruct(graph,q,best,bestsize,bestg,budget-solver_work)
    if reconstruction!=R:raise AssertionError('reconstruction charge mismatch')
    search=SearchResult('max_kplex',witness,'complete' if complete else 'budget_exhausted',solver_work,solver_budget,bestsize if complete else n,missing,'hypothesis')
    count_audit=_count_audit(graph,q,best,witness,budget-solver_work-reconstruction)
    if count_audit!=Q:raise AssertionError('count audit charge mismatch')
    audit=audit_search_result(graph,search,operator='max_kplex',solver_budget=solver_budget,
                              audit_budget=budget-solver_work-reconstruction-count_audit,k=3)
    if not audit.ok:return CountSolve('refused','actual_witness_audit:'+audit.reason,None,(),solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,forces)
    if audit.work!=A:raise AssertionError('actual witness audit charge mismatch')
    return CountSolve('verified','actual_k3_support_hypothesis',search,best,solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,forces)


def solve_support_true_twins(graph,groups,*,budget:int,mode='support_pruned'):
    """Detached structural only; full row parity before support optimization."""
    q,parity=build_run_quotient(graph,groups,budget=budget)
    if not parity.ok:return None,parity,None
    return q,parity,_support_solve(graph,q,budget-parity.work,mode)


def qualified_k3_support(world,view,verification_budget,*,owner:str,total_budget:int,mode='support_pruned')->RunQueryResult:
    from .extraction import verify_current_view
    return _qualified_k3_support(world,view,verification_budget,owner,total_budget,mode,verify_current_view)


def _qualified_k3_support(world,view,vb,owner,total_budget,mode,verify_current_view):
    if mode not in MODES or type(total_budget) is not int or total_budget<0:raise ValueError('mode or budget')
    v=None;graph_work=group_work=runs=0;parity=None;q=None;count=None;search=None
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason):
        return RunQueryResult(owner,gen,scope,sv,status,reason,mode,v,graph_work,0,group_work,parity,
                              q if parity and parity.ok else None,count,search,0,0,runs,total_budget)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    group_work=ENTRY;v=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-ENTRY-v.work_units
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry_budget')
    rep,_=_from_verified_edges(world,view,owner,remaining);graph_work=rep.work
    if not rep.ok:return finish(rep.status,'graph:'+rep.reason)
    graph=rep.graph;remaining-=graph_work;m=_Meter(remaining,graph.size)
    try:
        _pin(world,owner,gen,scope,sv,m);groups,labels=_groups_from_view(graph,view,m);q,runs=_make_run_quotient(graph,groups,labels,m);group_work=ENTRY+m.work
    except _Budget:group_work=ENTRY+m.work;return finish('budget_exhausted','run_constructor_budget')
    except _Refuse as e:group_work=ENTRY+m.work;return finish('refused',str(e))
    remaining-=m.work;parity=_audit_actual_run(world,view,owner,graph,q,remaining)
    if not parity.ok:return finish(parity.status,parity.reason)
    if parity.runs!=runs:return finish('refused','run_layout_mismatch')
    remaining-=parity.work
    if remaining<8:return finish('budget_exhausted','final_pin_reserve')
    count=_support_solve(graph,q,remaining-8,mode)
    if not count.ok:return finish(count.status,count.reason)
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,gen,scope,sv,fm)
    except _Refuse as e:
        group_work+=fm.work;count=replace(count,status='refused',reason=str(e),search=None,counts=())
        return finish('refused',str(e))
    group_work+=fm.work;search=count.search
    return finish('verified','k3_support_hypothesis')
