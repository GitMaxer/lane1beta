"""Identity quotient relaxed anytime interval on a current verified graph.
No duplicate-group compilation or view copying. Lower is only a hypothesis.
"""
from dataclasses import dataclass,replace
try:
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .relaxed_quotient import _parameters,ENTRY
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
    from .relaxed_cover_interval import _allow
except ImportError:
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from relaxed_quotient import _parameters,ENTRY
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES
    from relaxed_cover_interval import _allow

@dataclass(frozen=True)
class DirectLower:
    mask: int
    witness: tuple
    missing_pairs: tuple
    work: int
    audit_work: int
    ok: bool
    @property
    def total(self):return self.work+self.audit_work

@dataclass(frozen=True)
class DirectUpper:
    classes: tuple
    trace: tuple
    upper: int
    work: int
    audit_work: int
    ok: bool
    @property
    def total(self):return self.work+self.audit_work

@dataclass(frozen=True)
class DirectInterval:
    status: str
    reason: str
    lower: DirectLower|None
    upper: DirectUpper|None
    common_work: int
    budget: int
    epistemic_kind: str='hypothesis'
    @property
    def work(self):return self.common_work+(self.lower.total if self.lower else 0)+(self.upper.total if self.upper else 0)
    @property
    def ok(self):return self.status=='verified'
    @property
    def L(self):return len(self.lower.witness) if self.ok else None
    @property
    def U(self):return self.upper.upper if self.ok else None
    @property
    def independently_optimal(self):return self.ok and self.L==self.U

def _output_cost(s,g,w):
    # reconstruction 3+s(5+10w)+g(3+4w);
    # independent audit 6+s(5+9w)+g(3+4w).
    return 9+w+s*(10+19*w)+g*(6+8*w)

def _audit_lower(graph,mask,ws,missing,budget,k,num,den):
    m=_Meter(budget,graph.size)
    try:
        m.pay(6,1);m.need(type(mask) is int and 0<=mask<=graph.all_vertices and type(ws) is tuple and type(missing) is tuple,'lower_shape')
        s=mask.bit_count();m.need(len(ws)==s and len(missing)<=s*(s-1)//2,'lower_count')
        threshold=max(0,s-k) if k is not None else max(0,(num*(s-1)+den-1)//den)
        todo=mask;wi=s;mi=len(missing)
        while todo:
            m.pay(5,9);i=todo.bit_length()-1;todo^=1<<i;wi-=1
            m.need(ws[wi]==graph.ids[i] and not graph.forbidden[i]&mask and (graph.rows[i]&mask).bit_count()>=threshold,'lower_witness')
            # reverse lexicographic canonical missing list
            gaps=mask&~((1<<(i+1))-1)&~graph.rows[i]
            while gaps:
                m.pay(3,4);j=gaps.bit_length()-1;gaps^=1<<j;mi-=1
                m.need(mi>=0 and missing[mi]==(graph.ids[i],graph.ids[j]),'lower_missing')
        m.need(wi==mi==0,'extra_missing');return True,m.work
    except (_Budget,_Refuse):return False,m.work

def direct_lower(graph,budget,*,k=None,numerator=None,denominator=None):
    k,num,den=_parameters(k,numerator,denominator);m=_Meter(budget,graph.size);w=m.words
    S=G=0;mask=0
    if budget<_output_cost(0,0,w):return DirectLower(0,(),(),0,0,False)
    # First exact greedy clique: every addition is compatible with all
    # already chosen rows, so deficit zero. Preserve this feasible lower.
    candidate=graph.all_vertices
    while candidate:
        if m.work+3+6*w+_output_cost(S+1,G,w)>budget:break
        m.pay(3,6);b=candidate&-candidate;i=b.bit_length()-1;mask|=b;S+=1;candidate&=graph.rows[i]
    # One deterministic augmentation sweep, accepting only feasible full
    # witness; QC feasibility is checked after addition (not hereditary).
    try:
        if m.work+1+2*w+_output_cost(S,G,w)>budget:raise _Budget
        m.pay(1,2);todo=graph.all_vertices^mask
        while todo:
            if m.work+4+5*w+_output_cost(S,G,w)>budget:break
            m.pay(4,5);b=todo&-todo;i=b.bit_length()-1;todo^=b
            if graph.forbidden[i]&mask:continue
            A=_allow(S+1,k,num,den);gap=S-(graph.rows[i]&mask).bit_count()
            if gap>A:continue
            # Explicit whole candidate deficit check for prior rows. Hard
            # previous witness already audited by inductive construction.
            old=mask;ok=True
            while old:
                if m.work+2+5*w+_output_cost(S,G,w)>budget:raise _Budget
                m.pay(2,5);a=old&-old;j=a.bit_length()-1;old^=a
                if S-(graph.rows[j]&(mask|b)).bit_count()>A:ok=False;break
            if ok and m.work+2+1*w+_output_cost(S+1,G+gap,w)<=budget:
                m.pay(2,1);mask|=b;S+=1;G+=gap
    except _Budget:pass
    # Exact output costs reserved throughout. Reconstruction in canonical
    # ascending actual graph order, audit independently in reverse.
    m.pay(2);todo=mask;ws=[];missing=[]
    while todo:
        m.pay(2,4);b=todo&-todo;i=b.bit_length()-1;todo^=b;ws.append(graph.ids[i])
        m.pay(2,6);gaps=mask&~((1<<(i+1))-1)&~graph.rows[i]
        while gaps:
            m.pay(2,4);a=gaps&-gaps;j=a.bit_length()-1;gaps^=a;missing.append((graph.ids[i],graph.ids[j]))
    m.pay(1+S+G);assert len(ws)==S and len(missing)==G
    ws=tuple(ws);missing=tuple(missing);ok,a=_audit_lower(graph,mask,ws,missing,budget-m.work,k,num,den)
    return DirectLower(mask,ws if ok else (),missing if ok else (),m.work,a,ok)

def _upper_audit(graph,classes,trace,U,budget,k,num,den):
    m=_Meter(budget,graph.size)
    try:
        m.pay(5,1);n=graph.size
        m.need(type(classes) is tuple and len(classes)<=n//2 and type(trace) is tuple and len(trace)<=n and type(U) is int,'upper_shape')
        covered=0;sizes=[]
        for c in classes:
            m.pay(3,4);m.need(type(c) is int and 0<c<=graph.all_vertices and not c&covered and c.bit_count()>1,'class_shape')
            covered^=c;sizes.append(c.bit_count());todo=c
            while todo:
                m.pay(2,4);i=todo.bit_length()-1;todo^=1<<i;m.need(not graph.rows[i]&c,'positive_class_pair')
        # Identity classes have unit capacities. At most A+1 vertices
        # can survive any one independent class (deficit within class).
        old=n;remaining=n-covered.bit_count()
        for nxt in trace:
            m.pay(4+2*len(sizes));A=k-1 if k is not None else max(0,old-1-((num*(old-1)+den-1)//den))
            bound=remaining+sum(min(s,A+1) for s in sizes)
            m.need(type(nxt) is int and nxt==min(old,bound) and 0<=nxt<old,'bound_step');old=nxt
        m.need(old==U,'upper_mismatch');return True,m.work
    except (_Budget,_Refuse):return False,m.work

def direct_upper(graph,budget,*,k=None,numerator=None,denominator=None):
    k,num,den=_parameters(k,numerator,denominator);m=_Meter(budget,graph.size);w=m.words;n=graph.size
    classes=[];sizes=[];uncovered=graph.all_vertices;P=5+w;B=4;covered=0
    if budget<P:return DirectUpper((),(),n,0,0,False)
    while uncovered:
        if m.work+2+2*w+P+2*B>budget:break
        m.pay(2,2);c=0;size=0;available=uncovered
        while available:
            s=size+1;dp=(3+4*w+2*(2+4*w)) if s==2 else (2+4*w if s>2 else 0);db=2 if s==2 else 0
            if m.work+5+8*w+P+dp+2*(B+db)>budget:break
            m.pay(5,8);b=available&-available;i=b.bit_length()-1;c|=b;uncovered^=b;available&=~b&~graph.rows[i];size=s;P+=dp;B+=db
        if size>=2:classes.append(c);sizes.append(size);covered+=size
        if available:break
    U=n;trace=[]
    if classes:
        while m.work+B+P+(len(trace)+1)*B<=budget:
            m.pay(B);A=_allow(U,k,num,den);nxt=min(U,n-covered+sum(min(s,A+1) for s in sizes))
            if nxt==U:break
            U=nxt;trace.append(U)
            if k is not None:break
    ok,a=_upper_audit(graph,tuple(classes),tuple(trace),U,budget-m.work,k,num,den)
    return DirectUpper(tuple(classes) if ok else (),tuple(trace) if ok else (),U if ok else n,m.work,a,ok)

def qualified_direct_interval(world,view,verification_budget,*,owner,total_budget,k=None,numerator=None,denominator=None):
    from .extraction import verify_current_view
    return _qualified_direct(world,view,verification_budget,owner,total_budget,k,numerator,denominator,verify_current_view)

def _qualified_direct(world,view,vb,owner,total_budget,k,num,den,verify_current_view):
    _parameters(k,num,den)
    if type(total_budget) is not int or total_budget<0:raise ValueError('budget')
    lower=upper=None;common=0
    def finish(s,r):return DirectInterval(s,r,lower,upper,common,total_budget)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    common=ENTRY;v=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    common+=v.work_units
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-common
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry')
    rep,_=_from_verified_edges(world,view,owner,remaining);common+=rep.work
    if not rep.ok:return finish(rep.status,rep.reason)
    graph=rep.graph;available=total_budget-common-8
    # Known exact minimum for a verified empty lower and trivial upper.
    minimum_lower=_output_cost(0,0,max(1,(graph.size+63)//64));minimum_upper=5+max(1,(graph.size+63)//64)
    if available<minimum_lower+minimum_upper:return finish('budget_exhausted','interval_escrow')
    lower=direct_lower(graph,max(minimum_lower,min(available//2,available-minimum_upper)),k=k,numerator=num,denominator=den)
    if not lower.ok:return finish('refused','lower_audit')
    upper=direct_upper(graph,available-lower.total,k=k,numerator=num,denominator=den)
    if not upper.ok or len(lower.witness)>upper.upper:return finish('refused','upper_audit')
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,view.generation,view.context,view.scope_version,fm)
    except _Refuse as e:common+=fm.work;return finish('refused',str(e))
    common+=fm.work;return finish('verified','identity_structural_interval')
