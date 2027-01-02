"""Separate exact active-cap degree sum variant of reversible k3 delta.
No QC support transfer; same k3 support/delta/escrow, degree arithmetic only.
"""
try:
    from .kplex_support_delta import _State,DeltaStats
    from .relaxed_quotient import (CountSolve,_charges,_reconstruct,_count_audit)
    from .operators import SearchResult
    from .grouped_fact_masks import _Meter,_Budget
    from .budget_audit import audit_search_result
    from .weighted_core_sum import MODES,SumStats,ActiveCaps,potential_degree
except ImportError:
    from kplex_support_delta import _State,DeltaStats
    from relaxed_quotient import (CountSolve,_charges,_reconstruct,_count_audit)
    from operators import SearchResult
    from grouped_fact_masks import _Meter,_Budget
    from budget_audit import audit_search_result
    from weighted_core_sum import MODES,SumStats,ActiveCaps,potential_degree

def weighted_delta_solve(graph,q,budget,sum_mode='minimum'):
    mode='delta_pruned';sumstats=SumStats()
    if sum_mode not in MODES or type(budget) is not int or budget<0:raise ValueError('mode or budget')
    n=graph.size;t=q.size;escrow=sum(_charges(n,t,0,0))
    if escrow>budget:return CountSolve('budget_exhausted','initial_output_audit_escrow',None,(),0,0,0,0,0,0,0),DeltaStats(),sumstats
    m=_Meter(budget-escrow,t);best=tuple(0 for _ in range(t));bestsize=bestg=0;nodes=seedsize=reductions=forces=0
    complete=False;state=None
    def sum_mask(mask,counts):
        value=0
        while mask:
            m.pay(2,4);b=mask&-mask;i=b.bit_length()-1;mask^=b;value+=counts[i]
        return value
    def improve():
        nonlocal best,bestsize,bestg,escrow
        size=state.score;g=state.gap
        if size<=bestsize:return
        m.pay(6+t);new=sum(_charges(n,t,size,g))
        if m.work+new>budget:raise _Budget
        best,bestsize,bestg,escrow=tuple(state.counts),size,g,new;m.budget=budget-new
    def filter_candidates(p):
        nonlocal reductions
        todo=state.sat;before=p
        while todo:
            m.pay(2,6);b=todo&-todo;i=b.bit_length()-1;todo^=b;p&=~state.nonadj[i]
        todo=p
        while todo:
            m.pay(2,7);b=todo&-todo;i=b.bit_length()-1;todo^=b
            if q.forbidden[i]&state.r or (state.nonadj[i]&state.r).bit_count()>2:
                m.pay(0,1);p&=~b
        m.pay(1,2);reductions+=(before&~p).bit_count()
        return p
    def upper_caps(p):
        caps=[]
        for i in range(t):
            m.pay(2,3);bit=1<<i
            if state.r&bit:caps.append(state.counts[i])
            elif p&bit:
                m.pay(1,2);miss=state.nonadj[i]&state.r
                caps.append(1 if miss&state.nonuniv else min(state.mult[i],2) if miss else state.mult[i])
            else:caps.append(0)
        return caps
    def weighted_reduce(p):
        nonlocal reductions
        caps=upper_caps(p);active=ActiveCaps(caps,m,sumstats);target=bestsize+1;need=max(0,target-3)
        while True:
            m.pay(2)
            if active.total<target:return 0
            todo=state.r|p;reject=0
            while todo:
                m.pay(3,6);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                d=potential_degree(q.rows,state.nonadj,i,active,m,sum_mode,sumstats)
                if d<need:
                    if state.r&bit:return 0
                    m.pay(1,1);reject|=bit;active.drop(i,m,sumstats)
            if not reject:return p
            m.pay(1,3);p&=~reject;reductions+=reject.bit_count()
            if not p:return 0
    def expand(p):
        nonlocal nodes,forces
        m.pay(1);nodes+=1;improve();score=state.score
        p=filter_candidates(p)
        if not p:return
        m.pay(1)
        if score+sum_mask(p,state.mult)<=bestsize:return
        if mode=='delta_pruned':
            p=weighted_reduce(p)
            if not p:return
            m.pay(1,1);universal=0;todo=p;allpossible=state.r|p
            while todo:
                m.pay(2,6);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                if not (state.nonadj[i]&allpossible):m.pay(0,1);universal|=bit
            if universal:
                m.pay(1,3);forces+=universal.bit_count();todo=universal;deltas=[]
                try:
                    while todo:
                        m.pay(1,4);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                        d=state.advance(i,m)
                        if d is None:raise AssertionError('universal support delta')
                        deltas.append(d)
                    expand(p&~universal)
                finally:
                    for d in reversed(deltas):state.undo(d)
                return
        weight=sum_mask(p,state.mult)
        while p:
            m.pay(3,7)
            if score+weight<=bestsize:return
            bit=p&-p;i=bit.bit_length()-1;p^=bit;weight-=state.mult[i]
            d=state.advance(i,m)
            if d is None:raise AssertionError('filtered support delta')
            try:expand(p&~q.forbidden[i])
            finally:state.undo(d)
    try:
        state=_State(q,m);m.pay(1,2);allg=(1<<t)-1;deltas=[]
        try:
            for i in range(t):
                m.pay(2);d=state.advance(i,m)
                if d is not None:deltas.append(d);improve()
        finally:
            seedsize=bestsize
            for d in reversed(deltas):state.undo(d)
        if bestsize<n:expand(allg)
        complete=True
    except _Budget:pass
    if state is not None:
        if (state.r,state.sat,state.nonuniv,state.eligible,state.score,state.gap)!=(0,0,0,0,0,0) or state.steps!=state.rollbacks:
            raise AssertionError('unbalanced support delta')
        stats=state.stats()
    else:stats=DeltaStats()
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
    if not audit.ok:return CountSolve('refused','actual_witness_audit:'+audit.reason,None,(),solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,forces),stats,sumstats
    if audit.work!=A:raise AssertionError('actual witness audit charge mismatch')
    return CountSolve('verified','actual_k3_delta_hypothesis',search,best,solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,forces),stats,sumstats
