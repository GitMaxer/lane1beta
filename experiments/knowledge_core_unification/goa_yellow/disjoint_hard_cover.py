"""Disjoint hard partition + positive independent-class upper certificate.
No reduction double-count: positive classes restricted to complement of
all already independently verified hard-partition actual rows.
"""
from dataclasses import replace
try:
    from .hard_relaxed_cover import HardCertificate,CompositeUpper,greedy_hard,functional_hard
    from .direct_relaxed_interval import DirectInterval,direct_lower,_output_cost
    from .relaxed_cover_interval import _allow
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .relaxed_quotient import _parameters,ENTRY
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
except ImportError:
    from hard_relaxed_cover import HardCertificate,CompositeUpper,greedy_hard,functional_hard
    from direct_relaxed_interval import DirectInterval,direct_lower,_output_cost
    from relaxed_cover_interval import _allow
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from relaxed_quotient import _parameters,ENTRY
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES
MODES=('greedy_disjoint','functional_disjoint')

def _coverage_cost(parts,w):
    # Caller already internally built and audited bounded parts. prepay
    # traversal to count bundles, then production and independent replay.
    return 3+len(parts)*(1+w)+sum(len(p)*(1+2*w) for p in parts)

def _coverage(parts,m):
    m.pay(3);used=0
    for p in parts:
        m.pay(1,1)
        for b in p:
            m.pay(1,2);used|=b
    return used

def _audit_disjoint(graph,hard,classes,trace,U,budget,k,num,den):
    # Hard certificate originates only from same trusted current graph
    # hard audit; independent replay of its row coverage derives residual
    # exactly, not trusting producer's covered mask or class counts.
    m=_Meter(budget,graph.size)
    try:
        m.pay(3);hard_used=0
        for p in reversed(hard.partitions):
            m.pay(1,1)
            for b in reversed(p):
                m.pay(1,2);m.need(not b&hard_used,'hard_overlap_replay');hard_used^=b
        m.pay(5,1);n=graph.size
        m.need(type(classes) is tuple and len(classes)<=n//2 and type(trace) is tuple and len(trace)<=n and type(U) is int and 0<=hard.upper<=n,'color_shape')
        covered=0;sizes=[]
        for c in classes:
            m.pay(3,4);m.need(type(c) is int and 0<c<=graph.all_vertices and not c&(covered|hard_used) and c.bit_count()>1,'class_or_hard_overlap')
            covered^=c;sizes.append(c.bit_count());todo=c
            while todo:
                m.pay(2,4);i=todo.bit_length()-1;todo^=1<<i;m.need(not graph.rows[i]&c,'positive_class_pair')
        # hard.upper already accounts exact sum largest bundles plus all
        # uncovered rows. Subtract only colored residual membership.
        base=hard.upper-covered.bit_count();old=hard.upper;m.need(base>=0,'negative_residual')
        for nxt in trace:
            m.pay(4+2*len(sizes));A=k-1 if k is not None else max(0,old-1-((num*(old-1)+den-1)//den))
            bound=base+sum(min(s,A+1) for s in sizes)
            m.need(type(nxt) is int and nxt==min(old,bound) and 0<=nxt<old,'bound_step');old=nxt
        m.need(old==U,'upper_mismatch');return True,m.work
    except (_Budget,_Refuse):return False,m.work

def _disjoint_after_hard(graph,hard,budget,k,num,den):
    m=_Meter(budget,graph.size);w=m.words;n=graph.size;U=hard.upper
    # Cost preflight counts partition bundles; charge before traversal.
    if budget<2+len(hard.partitions):return CompositeUpper(hard,(),(),U,0,0,True)
    m.pay(2+len(hard.partitions));C=_coverage_cost(hard.partitions,w);P=C+5+w;B=4
    if m.work+C+P+2*w+2>budget:return CompositeUpper(hard,(),(),U,m.work,0,True)
    hard_used=_coverage(hard.partitions,m)
    m.pay(2,2);uncovered=graph.all_vertices^hard_used
    classes=[];sizes=[];covered=0
    while uncovered:
        if m.work+2+2*w+P+2*B>budget:break
        m.pay(2,2);c=0;size=0;available=uncovered
        while available:
            s=size+1;dp=(3+4*w+2*(2+4*w)) if s==2 else (2+4*w if s>2 else 0);db=2 if s==2 else 0
            if m.work+5+8*w+P+dp+2*(B+db)>budget:break
            m.pay(5,8);b=available&-available;i=b.bit_length()-1;c|=b;uncovered^=b;available&=~b&~graph.rows[i];size=s;P+=dp;B+=db
        if size>=2:classes.append(c);sizes.append(size);covered+=size
        if available:break
    trace=[]
    if classes:
        while m.work+B+P+(len(trace)+1)*B<=budget:
            m.pay(B);A=_allow(U,k,num,den);nxt=min(U,hard.upper-covered+sum(min(s,A+1) for s in sizes))
            if nxt==U:break
            U=nxt;trace.append(U)
            if k is not None:break
    ok,a=_audit_disjoint(graph,hard,tuple(classes),tuple(trace),U,budget-m.work,k,num,den)
    return CompositeUpper(hard,tuple(classes) if ok else (),tuple(trace) if ok else (),U if ok else hard.upper,m.work,a,ok)

def _disjoint_upper(graph,view,budget,k,num,den,mode):
    w=max(1,(graph.size+63)//64);minhard=4+w;minpos=5+w
    if budget<minhard+minpos:return CompositeUpper(HardCertificate((),graph.size,0,0,False),(),(),graph.size,0,0,False)
    cap=max(minhard,min(budget//2,budget-minpos))
    hard=greedy_hard(graph,cap) if mode=='greedy_disjoint' else functional_hard(graph,view,cap)
    if not hard.ok:return CompositeUpper(hard,(),(),graph.size,0,0,False)
    return _disjoint_after_hard(graph,hard,budget-hard.total,k,num,den)

def qualified_disjoint_interval(world,view,verification_budget,*,owner,total_budget,k=None,numerator=None,denominator=None,mode='functional_disjoint'):
    from .extraction import verify_current_view
    return _qualified_disjoint(world,view,verification_budget,owner,total_budget,k,numerator,denominator,mode,verify_current_view)

def _qualified_disjoint(world,view,vb,owner,total_budget,k,num,den,mode,verify_current_view):
    _parameters(k,num,den)
    if type(total_budget) is not int or total_budget<0 or mode not in MODES:raise ValueError('budget/mode')
    common=0;lower=upper=None
    def finish(s,r):return DirectInterval(s,r,lower,upper,common,total_budget)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    common=ENTRY;v=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    common+=v.work_units
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-common
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry')
    rep,_=_from_verified_edges(world,view,owner,remaining);common+=rep.work
    if not rep.ok:return finish(rep.status,rep.reason)
    graph=rep.graph;available=total_budget-common-8;w=max(1,(graph.size+63)//64)
    minlower=_output_cost(0,0,w);minupper=4+w+5+w
    if available<minlower+minupper:return finish('budget_exhausted','interval_escrow')
    lower=direct_lower(graph,max(minlower,min(available//2,available-minupper)),k=k,numerator=num,denominator=den)
    if not lower.ok:return finish('refused','lower_audit')
    upper=_disjoint_upper(graph,view,available-lower.total,k,num,den,mode)
    if not upper.ok or len(lower.witness)>upper.upper:return finish('refused','upper_audit')
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,view.generation,view.context,view.scope_version,fm)
    except _Refuse as e:common+=fm.work;return finish('refused',str(e))
    common+=fm.work;return finish('verified','disjoint_hard_structural_interval')
