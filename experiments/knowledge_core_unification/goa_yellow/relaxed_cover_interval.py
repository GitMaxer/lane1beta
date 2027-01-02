"""Weighted independent-class anytime upper bounds for verified true twins.
Hard conflicts are relaxed ONLY for upper bounds. Lower is audited separately.
"""
from dataclasses import dataclass,replace
try:
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .relaxed_quotient import _parameters,_groups_from_view,_solve_counts,_charges,ENTRY
    from .quotient_runs import _make_run_quotient,_audit_actual_run
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
except ImportError:
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from relaxed_quotient import _parameters,_groups_from_view,_solve_counts,_charges,ENTRY
    from quotient_runs import _make_run_quotient,_audit_actual_run
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES

@dataclass(frozen=True)
class WeightedCover:
    classes: tuple
    trace: tuple
    upper: int

@dataclass(frozen=True)
class CoverBound:
    certificate: WeightedCover|None
    production_work: int
    audit_work: int
    reason: str
    @property
    def work(self):return self.production_work+self.audit_work
    @property
    def ok(self):return self.certificate is not None

def _allow(U,k,num,den):
    return k-1 if k is not None else max(0,(den-num)*(U-1)//den)

def _local(caps,A,m):
    # caps sorted descending. For r>=2, T-x_i<=A for every selected
    # i requires T<=A+m_r and (r-1)T<=rA, also T<=sum largest r.
    # Sufficiency (ignoring hard): lower max(1,T-A) for each element
    # fits all top r; r*lower<=T<=prefix, so allocate integer counts.
    m.pay(2);best=prefix=caps[0]
    for r in range(2,len(caps)+1):
        m.pay(5);a=caps[r-1];prefix+=a;T=min(prefix,A+a,r*A//(r-1))
        if T>=r:best=max(best,T)
    return best

def _prepare(q,classes,m):
    m.pay(5+q.size,2);n=sum(len(g) for g in q.groups)
    allmask=(1<<q.size)-1
    m.need(type(classes) is tuple and len(classes)<=q.size//2,'class_shape')
    used=0;parts=[]
    for c in classes:
        m.pay(3,4);m.need(type(c) is int and 0<c<=allmask and not c&used and c.bit_count()>=2,'class_shape')
        used|=c;todo=c;caps=[]
        while todo:
            m.pay(3,5);b=todo&-todo;i=b.bit_length()-1;todo^=b
            m.need(not q.rows[i]&c,'positive_class_pair');caps.append(len(q.groups[i]))
        t=len(caps);m.pay(3+t*(3+t.bit_length()));parts.append(tuple(sorted(caps,reverse=True)))
    m.pay(2,2);todo=allmask^used;uncovered=0
    while todo:
        m.pay(2,4);b=todo&-todo;i=b.bit_length()-1;todo^=b;uncovered+=len(q.groups[i])
    m.pay(1+len(parts));return n,tuple(parts),uncovered

def _bound(parts,uncovered,U,k,num,den,m):
    m.pay(4);A=_allow(U,k,num,den)
    return uncovered+sum(_local(c,A,m) for c in parts)

def _audit(q,cert,budget,k,num,den):
    m=_Meter(budget,q.size)
    try:
        # Trivial bound audit independently sums original multiplicities.
        if type(cert) is not WeightedCover:return False,m.work
        if cert.classes==() and cert.trace==():
            m.pay(3+q.size);m.need(type(cert.upper) is int and cert.upper==sum(len(g) for g in q.groups),'trivial_upper')
            return True,m.work
        # Independent audit traversal (reverse extraction; ascending
        # capacities); no reliance on production partition/sum routines.
        m.pay(5+q.size,2);n=sum(map(len,q.groups));allmask=(1<<q.size)-1
        m.need(type(cert.classes) is tuple and len(cert.classes)<=q.size//2,'class_shape')
        covered=0;parts=[]
        for c in cert.classes:
            m.pay(3,4);m.need(type(c) is int and 0<c<=allmask and c.bit_count()>1 and c&covered==0,'class_shape')
            covered^=c;todo=c;caps=[]
            while todo:
                m.pay(3,5);i=todo.bit_length()-1;todo^=1<<i
                m.need((q.rows[i]&c)==0,'positive_class_pair');caps.append(len(q.groups[i]))
            t=len(caps);m.pay(3+t*(3+t.bit_length()));parts.append(tuple(sorted(caps)))
        m.pay(2,2);todo=allmask^covered;uncovered=0
        while todo:
            m.pay(2,4);i=todo.bit_length()-1;todo^=1<<i;uncovered+=len(q.groups[i])
        m.pay(1+len(parts))
        m.pay(3);m.need(type(cert.trace) is tuple and len(cert.trace)<=n and type(cert.upper) is int,'trace_shape')
        U=n
        for nxt in cert.trace:
            m.pay(4);A=k-1 if k is not None else max(0,U-1-((num*(U-1)+den-1)//den))
            bound=uncovered
            for asc in parts:
                m.pay(2);best=top=asc[-1]
                for r in range(2,len(asc)+1):
                    m.pay(5);small=asc[-r];top+=small
                    # rA/(r-1) = A+A//(r-1). Check nonempty
                    # group support by T>=r independently.
                    cap=min(top,small+A,A+A//(r-1))
                    if cap>=r:best=max(best,cap)
                bound+=best
            m.pay(2);m.need(type(nxt) is int and nxt==min(U,bound) and 0<=nxt<U,'invalid_bound_step')
            U=nxt
        m.need(U==cert.upper,'upper_mismatch')
        return True,m.work
    except (_Budget,_Refuse,AttributeError,TypeError):return False,m.work

def relaxed_cover(q,budget,*,k=None,numerator=None,denominator=None):
    k,num,den=_parameters(k,numerator,denominator)
    # q is trusted internal verified quotient. Reserve exact arithmetic and
    # independent verification as each class grows. Production bookkeeping
    # is also paid per admitted vertex; singleton skipped from certificate.
    m=_Meter(budget,q.size);w=m.words;t=q.size
    n=len(q.ids);P=8+t+4*w+t*(2+4*w);B=4
    def reserve(p,b):return 2*p+2*(b+2)+3
    if budget<reserve(P,B):
        cert=WeightedCover((),(),n);ok,a=_audit(q,cert,budget,k,num,den)
        return CoverBound(cert if ok else None,0,a,'trivial_bound' if ok else 'audit_budget')
    classes=[];uncovered=(1<<t)-1
    # Reserve marginal costs using exact preparation formula. Failed
    # admission retains only prior committed members of current class.
    while uncovered:
        if m.work+2+2*w+reserve(P,B)>budget:break
        m.pay(2,2);c=0;size=0;available=uncovered
        while available:
            s=size+1;deltaP=0;deltaB=0
            if s==2:
                deltaP=7+4*w+s*(4+w+s.bit_length());deltaB=7
            elif s>2:
                deltaP=s*(4+w+s.bit_length())-size*(4+w+size.bit_length());deltaB=5
            if m.work+6+8*w+reserve(P+deltaP,B+deltaB)>budget:break
            m.pay(6,8);b=available&-available;i=b.bit_length()-1
            c|=b;uncovered^=b;available&=~b&~q.rows[i];size=s;P+=deltaP;B+=deltaB
        if size>=2:classes.append(c)
        if available:break
    if not classes:
        cert=WeightedCover((),(),n);ok,a=_audit(q,cert,budget-m.work,k,num,den)
        return CoverBound(cert if ok else None,m.work,a,'trivial_bound' if ok else 'audit_budget')
    start=m.work;nn,parts,uncovered_weight=_prepare(q,tuple(classes),m)
    assert nn==n and m.work-start==P
    U=n;trace=[]
    while m.work+(B+2)+P+(len(trace)+1)*(B+2)+3<=budget:
        lo=m.work;b=_bound(parts,uncovered_weight,U,k,num,den,m);m.pay(2)
        assert m.work-lo==B+2
        nxt=min(U,b)
        if nxt==U:break
        U=nxt;trace.append(U)
        if k is not None:break
    cert=WeightedCover(tuple(classes),tuple(trace),U)
    ok,a=_audit(q,cert,budget-m.work,k,num,den)
    return CoverBound(cert if ok else None,m.work,a,'verified_cover' if ok else 'audit_failed')

@dataclass(frozen=True)
class RelaxedInterval:
    status: str
    reason: str
    lower: object
    bound: CoverBound|None
    common_work: int
    prep_work: int
    budget: int
    epistemic_kind: str='hypothesis'
    @property
    def work(self):return self.common_work+self.prep_work+(self.lower.work if self.lower else 0)+(self.bound.work if self.bound else 0)
    @property
    def ok(self):return self.status=='verified'
    @property
    def L(self):return len(self.lower.search.witness) if self.ok else None
    @property
    def U(self):return self.bound.certificate.upper if self.ok else None
    @property
    def independently_optimal(self):return self.ok and self.L==self.U

def qualified_relaxed_interval(world,view,verification_budget,*,owner,total_budget,k=None,numerator=None,denominator=None):
    from .extraction import verify_current_view
    return _qualified_interval(world,view,verification_budget,owner,total_budget,k,numerator,denominator,verify_current_view)

def _qualified_interval(world,view,vb,owner,total_budget,k,num,den,verify_current_view):
    _parameters(k,num,den)
    if type(total_budget) is not int or total_budget<0:raise ValueError('budget')
    common=prep=0;lower=bound=None
    def finish(s,r):return RelaxedInterval(s,r,lower,bound,common,prep,total_budget)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    common=ENTRY;v=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    common+=v.work_units
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-common
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry')
    rep,_=_from_verified_edges(world,view,owner,remaining);common+=rep.work
    if not rep.ok:return finish(rep.status,rep.reason)
    graph=rep.graph;remaining=total_budget-common;m=_Meter(remaining,graph.size)
    gen=view.generation;scope=view.context;sv=view.scope_version
    try:
        _pin(world,owner,gen,scope,sv,m);groups,labels=_groups_from_view(graph,view,m);q,runs=_make_run_quotient(graph,groups,labels,m)
    except (_Budget,_Refuse) as e:
        prep=m.work;return finish('budget_exhausted' if isinstance(e,_Budget) else 'refused',str(e))
    prep=m.work;parity=_audit_actual_run(world,view,owner,graph,q,remaining-prep);prep+=parity.work
    if not parity.ok or parity.runs!=runs:return finish('refused','quotient_parity:'+parity.reason)
    available=total_budget-common-prep-8
    minimum_lower=sum(_charges(graph.size,q.size,0,0));minimum_upper=3+q.size
    if available<minimum_lower+minimum_upper:return finish('budget_exhausted','interval_escrow')
    lower_cap=max(minimum_lower,min(available//2,available-minimum_upper))
    lower=_solve_counts(graph,q,lower_cap,k=k,numerator=num,denominator=den,mode='count_pruned')
    if not lower.ok:return finish(lower.status,lower.reason)
    bound=relaxed_cover(q,available-lower.work,k=k,numerator=num,denominator=den)
    if not bound.ok:return finish('refused',bound.reason)
    if len(lower.search.witness)>bound.certificate.upper:return finish('refused','inconsistent_interval')
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,gen,scope,sv,fm)
    except _Refuse as e:prep+=fm.work;return finish('refused',str(e))
    prep+=fm.work;return finish('verified','audited_structural_interval')
