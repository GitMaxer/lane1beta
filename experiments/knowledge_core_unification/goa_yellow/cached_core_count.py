"""Separate exact per-reduce cached weighted sum count solver variant.
Same count branch/prune/escrow as frozen relaxed_quotient, degree sum only changed.
"""
try:
    from .relaxed_quotient import (CountSolve,_parameters,_charges,_reconstruct,_count_audit)
    from .operators import SearchResult
    from .grouped_fact_masks import _Meter,_Budget
    from .budget_audit import audit_search_result
    from .degree_sum_cache import MODES,CacheStats,DegreeSumCache
except ImportError:
    from relaxed_quotient import (CountSolve,_parameters,_charges,_reconstruct,_count_audit)
    from operators import SearchResult
    from grouped_fact_masks import _Meter,_Budget
    from budget_audit import audit_search_result
    from degree_sum_cache import MODES,CacheStats,DegreeSumCache

def cached_count_solve(graph,q,budget,*,k=None,numerator=None,denominator=None,sum_mode='minimum'):
    mode='count_pruned';stats=CacheStats()
    k,num,den=_parameters(k,numerator,denominator)
    if sum_mode not in MODES or type(budget) is not int or budget<0:raise ValueError('mode or budget')
    n=graph.size;t=q.size;escrow=sum(_charges(n,t,0,0))
    if escrow>budget:return CountSolve('budget_exhausted','initial_output_audit_escrow',None,(),0,0,0,0,0,0,0),stats
    m=_Meter(budget-escrow,t);best=tuple(0 for _ in range(t));bestsize=bestg=0;nodes=seedsize=reductions=saturations=0
    complete=False
    def allowance(size):
        if k is not None:return k-1
        return max(0,((den-num)*(size-1))//den)
    def minimum(size):
        if k is not None:return max(0,size-k)
        return max(0,(num*(size-1)+den-1)//den)
    def sum_mask(mask,counts):
        value=0
        while mask:
            m.pay(2,4);b=mask&-mask;i=b.bit_length()-1;mask^=b;value+=counts[i]
        return value
    def qualify(x,sel,size):
        allowed=allowance(size);total=0;todo=sel
        m.pay(2)
        while todo:
            m.pay(3,6);b=todo&-todo;i=b.bit_length()-1;todo^=b
            if q.forbidden[i]&sel:return False,0
            d=sum_mask(nonadj[i]&sel,x)
            if d>allowed:return False,0
            total+=x[i]*d
        m.pay(2)
        if total%2:raise AssertionError('asymmetric count deficit')
        return True,total//2
    def improve(x,s,g):
        nonlocal best,bestsize,bestg,escrow
        if s<=bestsize:return
        m.pay(6+t)
        new=sum(_charges(n,t,s,g))
        if m.work+new>budget:raise _Budget
        best=tuple(x);bestsize=s;bestg=g;escrow=new;m.budget=budget-new
    def reduce(x,sel,size,caps):
        nonlocal reductions
        m.pay(1+t);cl=list(caps);cache=None
        while True:
            if cache is None:
                m.pay(3+2*t);cap=size+sum(cl);target=bestsize+1
                if cap<target or cap<size:return None
                avail=[a+b for a,b in zip(x,cl)];cache=DegreeSumCache(q.rows,nonadj,avail,m,sum_mode,stats)
                if cache.total!=cap:raise AssertionError('initial frozen active cap total')
            else:
                m.pay(3);cap=cache.total;target=bestsize+1
                if cap<target or cap<size:return None
            threshold=minimum(target);selected=[];todo=sel
            while todo:
                m.pay(4,5);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                d=cache.degree(i,m)
                if d<threshold:return None
                localcap=d+k if k is not None else (d*den)//num+1
                cap=min(cap,localcap);miss=sum_mask(nonadj[i]&sel,x);selected.append((i,miss))
            if cap<target or cap<size:return None
            allowed=allowance(cap)
            for i,miss in selected:
                m.pay(2)
                if miss>allowed:return None
            changed=False;pending=[]
            for j,old in enumerate(cl):
                m.pay(2)
                if not old:continue
                m.pay(2,2)
                new=old
                if q.forbidden[j]&sel:new=0
                else:
                    d=cache.degree(j,m)
                    miss=sum_mask(nonadj[j]&sel,x)
                    if d<threshold or miss>allowed:new=0
                    else:
                        for i,di in selected:
                            m.pay(1,2)
                            if nonadj[j]&(1<<i):new=min(new,allowed-di)
                if new<old:
                    m.pay(3);cl[j]=new;reductions+=old-new;changed=True;pending.append((j,new))
            if not changed:
                m.pay(1+t);return tuple(cl)
            # Original count core uses frozen avail through the entire pass.
            # Only now synchronize the cache to all pending cap decreases.
            for j,new in pending:
                m.pay(1);m.need(x[j]==0,'selected_pending_capacity')
                cache.decrease(j,new,m)
    def expand(x,sel,size,caps):
        nonlocal nodes,saturations
        m.pay(2+t);nodes+=1
        if size+sum(caps)<=bestsize:return
        valid,g=qualify(x,sel,size)
        if valid:improve(x,size,g)
        elif k is not None:return # hereditary only for k-plex
        if mode=='count_pruned':
            caps=reduce(x,sel,size,caps)
            if caps is None:return
        chosen=None;available=0
        for i,c in enumerate(caps):
            m.pay(2,2)
            if c:
                available|=1<<i
                if chosen is None:chosen=i
        if chosen is None:return
        i=chosen;a=caps[i];bit=1<<i
        m.pay(3+2*t,2)
        base=tuple(c if j!=i else 0 for j,c in enumerate(caps))
        # Hard neighbors may never be selected together.
        child=[]
        for j,c in enumerate(base):
            m.pay(1,2);child.append(0 if q.forbidden[i]&(1<<j) else c)
        m.pay(2+t);child=tuple(child);childcap=sum(child)
        universal=False
        if mode=='count_pruned':
            m.pay(2,3);universal=not (nonadj[i]&(sel|available))
            if universal:saturations+=1
        for value in ((a,) if universal else range(a,0,-1)):
            m.pay(2,1)
            if size+value+childcap<=bestsize:break
            x[i]=value
            try:expand(x,sel|bit,size+value,child)
            finally:x[i]=0
        if not universal:
            m.pay(1);expand(x,sel,size,base)
    try:
        m.pay(4+3*t,2);mult=q.multiplicities;allg=(1<<t)-1;x=[0]*t
        nonadj=[]
        for i,r in enumerate(q.rows):
            m.pay(2,4);nonadj.append(allg&~r&~(1<<i))
        # Greedy feasible seed, count by count descending. QC seed is only an
        # incumbent, never a proof that infeasible prefixes have no extension.
        sel=0;s=0
        try:
            for i,a in enumerate(mult):
                m.pay(2,2)
                if q.forbidden[i]&sel:continue
                for c in range(a,0,-1):
                    m.pay(2,2);x[i]=c;new=sel|(1<<i);valid,g=qualify(x,new,s+c)
                    if valid:
                        s+=c;sel=new;improve(x,s,g);break
                    x[i]=0
        finally:seedsize=bestsize
        if bestsize<n:
            m.pay(1+t);x=[0]*t;expand(x,0,0,mult)
        complete=True
    except _Budget:pass
    if bestsize==n:complete=True
    solver_work=m.work;solver_budget=m.budget
    R,A,Q=_charges(n,t,bestsize,bestg)
    if escrow!=R+A+Q:raise AssertionError('output escrow mismatch')
    witness,missing,reconstruction=_reconstruct(graph,q,best,bestsize,bestg,budget-solver_work)
    if reconstruction!=R:raise AssertionError('reconstruction charge mismatch')
    search=SearchResult('max_kplex' if k is not None else 'max_quasiclique',witness,'complete' if complete else 'budget_exhausted',
                        solver_work,solver_budget,bestsize if complete else n,missing,'hypothesis')
    count_audit=_count_audit(graph,q,best,witness,budget-solver_work-reconstruction)
    if count_audit!=Q:raise AssertionError('count audit charge mismatch')
    audit=audit_search_result(graph,search,operator=search.operator,solver_budget=solver_budget,
                            audit_budget=budget-solver_work-reconstruction-count_audit,
                            **({'k':k} if k is not None else {'numerator':num,'denominator':den}))
    if not audit.ok:return CountSolve('refused','actual_witness_audit:'+audit.reason,None,(),solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,saturations),stats
    if audit.work!=A:raise AssertionError('actual witness audit charge mismatch')
    return CountSolve('verified','actual_hypothesis_counts',search,best,solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,saturations),stats
