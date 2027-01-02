"""Hard-forbidden partition upper certificates for actual current fact graph.
One bundle per disjoint partition may be selected; positive cover uses
independent minimum and QC monotone cap update, never adds reductions.
"""
from dataclasses import dataclass,replace
try:
    from .direct_relaxed_interval import DirectInterval,direct_lower,_output_cost
    from .relaxed_cover_interval import _allow
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .relaxed_quotient import _parameters,ENTRY
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
except ImportError:
    from direct_relaxed_interval import DirectInterval,direct_lower,_output_cost
    from relaxed_cover_interval import _allow
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from relaxed_quotient import _parameters,ENTRY
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES
MODES=('greedy_hard','functional_hard','greedy_combined','functional_combined')

@dataclass(frozen=True)
class HardCertificate:
    partitions: tuple  # tuple of disjoint partitions; each tuple of bundle masks
    upper: int
    work: int
    audit_work: int
    ok: bool
    @property
    def total(self):return self.work+self.audit_work

@dataclass(frozen=True)
class CompositeUpper:
    hard: HardCertificate
    classes: tuple
    trace: tuple
    upper: int
    work: int
    audit_work: int
    ok: bool
    @property
    def total(self):return self.hard.total+self.work+self.audit_work

def _hard_audit(graph,partitions,U,budget):
    m=_Meter(budget,graph.size)
    try:
        m.pay(4,1);n=graph.size
        m.need(type(partitions) is tuple and len(partitions)<=n//2 and type(U) is int,'partition_shape')
        covered=0;upper=n
        for partition in partitions:
            m.pay(3,2);m.need(type(partition) is tuple and 2<=len(partition)<=n,'bundle_shape')
            joined=0;largest=0
            for b in partition:
                m.pay(3,4);m.need(type(b) is int and 0<b<=graph.all_vertices and not b&(joined|covered),'bundle_overlap')
                joined|=b;largest=max(largest,b.bit_count())
            for b in partition:
                m.pay(1,2);others=joined^b;todo=b
                while todo:
                    m.pay(2,5);i=todo.bit_length()-1;todo^=1<<i
                    m.need(graph.forbidden[i]&others==others,'not_hard_cross_partition')
            m.pay(2,2);covered|=joined;upper-=joined.bit_count()-largest
        m.need(upper==U,'hard_cap_mismatch');return True,m.work
    except (_Budget,_Refuse):return False,m.work

def greedy_hard(graph,budget):
    m=_Meter(budget,graph.size);w=m.words;n=graph.size
    P=4+w;parts=[];uncovered=graph.all_vertices;U=n
    if budget<P:return HardCertificate((),n,0,0,False)
    while uncovered:
        if m.work+2+2*w+P>budget:break
        m.pay(2,2);available=uncovered;part=[]
        while available:
            s=len(part)+1
            # Singleton bundles: header+footer (5+4w); each admitted
            # bundle adds mask check, other mask, one row audit.
            delta=(5+4*w+2*(6+11*w)) if s==2 else (6+11*w if s>2 else 0)
            if m.work+5+7*w+P+delta>budget:break
            m.pay(5,7);b=available&-available;i=b.bit_length()-1;part.append(b);uncovered^=b;available&=graph.forbidden[i]&~b;P+=delta
        if len(part)>=2:parts.append(tuple(part));U-=len(part)-1
        if available:break
    cert=tuple(parts);ok,a=_hard_audit(graph,cert,U,budget-m.work)
    return HardCertificate(cert if ok else (),U if ok else n,m.work,a,ok)

def functional_hard(graph,view,budget):
    # This function is internal to the trusted current-view call. The actual
    # positive observations were already verified; all selected cross-bundle
    # pairs still independently checked against the actual immutable graph.
    m=_Meter(budget,graph.size);w=m.words;n=graph.size;P=4+w
    if budget<P:return HardCertificate((),n,0,0,False)
    parts=[];U=n
    try:
        if m.work+3+2*n+P>budget:raise _Budget
        m.pay(3+2*n);index={key:i for i,key in enumerate(graph.ids)};slots={}
        for e in view.edges:
            if m.work+5+2*w+P>budget:raise _Budget
            m.pay(5,2);i=index[e.id]
            if e.functional:
                slot=(e.subject,e.predicate);by=slots.setdefault(slot,{})
                by[e.object]=by.get(e.object,0)|(1<<i)
        for by in slots.values():
            if m.work+2+P>budget:raise _Budget
            m.pay(2)
            if len(by)<2:continue
            # Prepare one candidate only after precharge (traversal costs
            # per bundle); compute exact independent audit reserve.
            candidate=[];count=largest=0
            for b in by.values():
                if m.work+2+w+P>budget:raise _Budget
                m.pay(2,1);candidate.append(b);s=b.bit_count();count+=s;largest=max(largest,s)
            delta=5+4*w+len(candidate)*(4+6*w)+count*(2+5*w)
            if m.work+1+len(candidate)+P+delta>budget:raise _Budget
            m.pay(1+len(candidate));parts.append(tuple(candidate));P+=delta;U-=count-largest
    except _Budget:pass
    cert=tuple(parts);ok,a=_hard_audit(graph,cert,U,budget-m.work)
    return HardCertificate(cert if ok else (),U if ok else n,m.work,a,ok)

def _positive_audit(graph,classes,trace,U,start,budget,k,num,den):
    m=_Meter(budget,graph.size)
    try:
        m.pay(5,1);n=graph.size
        m.need(type(classes) is tuple and len(classes)<=n//2 and type(trace) is tuple and len(trace)<=n and type(U) is int and 0<=start<=n,'color_shape')
        covered=0;sizes=[]
        for c in classes:
            m.pay(3,4);m.need(type(c) is int and 0<c<=graph.all_vertices and not c&covered and c.bit_count()>1,'class_shape')
            covered^=c;sizes.append(c.bit_count());todo=c
            while todo:
                m.pay(2,4);i=todo.bit_length()-1;todo^=1<<i;m.need(not graph.rows[i]&c,'positive_class_pair')
        # Only the prior independently verified hard cap is reused. The two
        # covers need not be disjoint across certificates: min is safe.
        old=start;remaining=n-covered.bit_count()
        for nxt in trace:
            m.pay(4+2*len(sizes));A=k-1 if k is not None else max(0,old-1-((num*(old-1)+den-1)//den))
            bound=remaining+sum(min(s,A+1) for s in sizes)
            m.need(type(nxt) is int and nxt==min(old,bound) and 0<=nxt<old,'bound_step');old=nxt
        m.need(old==U,'upper_mismatch');return True,m.work
    except (_Budget,_Refuse):return False,m.work

def _positive_composite(graph,hard,budget,k,num,den):
    m=_Meter(budget,graph.size);w=m.words;n=graph.size
    classes=[];sizes=[];uncovered=graph.all_vertices;P=5+w;B=4;covered=0;U=hard.upper
    if budget<P:return CompositeUpper(hard,(),(),U,0,0,False)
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
            m.pay(B);A=_allow(U,k,num,den);nxt=min(U,n-covered+sum(min(s,A+1) for s in sizes))
            if nxt==U:break
            U=nxt;trace.append(U)
            if k is not None:break
    ok,a=_positive_audit(graph,tuple(classes),tuple(trace),U,hard.upper,budget-m.work,k,num,den)
    return CompositeUpper(hard,tuple(classes) if ok else (),tuple(trace) if ok else (),U if ok else hard.upper,m.work,a,ok)

def _composite_upper(graph,view,budget,k,num,den,mode):
    w=max(1,(graph.size+63)//64);minhard=4+w;minpos=5+w
    iscombined=mode.endswith('combined')
    if budget<minhard+(minpos if iscombined else 0):return CompositeUpper(HardCertificate((),graph.size,0,0,False),(),(),graph.size,0,0,False)
    cap=max(minhard,min(budget//2,budget-minpos)) if iscombined else budget
    hard=greedy_hard(graph,cap) if mode.startswith('greedy') else functional_hard(graph,view,cap)
    if not hard.ok:return CompositeUpper(hard,(),(),graph.size,0,0,False)
    if not iscombined:return CompositeUpper(hard,(),(),hard.upper,0,0,True)
    return _positive_composite(graph,hard,budget-hard.total,k,num,den)

def qualified_hard_interval(world,view,verification_budget,*,owner,total_budget,k=None,numerator=None,denominator=None,mode='functional_combined'):
    from .extraction import verify_current_view
    return _qualified_hard_interval(world,view,verification_budget,owner,total_budget,k,numerator,denominator,mode,verify_current_view)

def _qualified_hard_interval(world,view,vb,owner,total_budget,k,num,den,mode,verify_current_view):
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
    minlower=_output_cost(0,0,w);minupper=4+w+(5+w if mode.endswith('combined') else 0)
    if available<minlower+minupper:return finish('budget_exhausted','interval_escrow')
    lower=direct_lower(graph,max(minlower,min(available//2,available-minupper)),k=k,numerator=num,denominator=den)
    if not lower.ok:return finish('refused','lower_audit')
    upper=_composite_upper(graph,view,available-lower.total,k,num,den,mode)
    if not upper.ok or len(lower.witness)>upper.upper:return finish('refused','upper_audit')
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,view.generation,view.context,view.scope_version,fm)
    except _Refuse as e:common+=fm.work;return finish('refused',str(e))
    common+=fm.work;return finish('verified','hard_structural_interval')
