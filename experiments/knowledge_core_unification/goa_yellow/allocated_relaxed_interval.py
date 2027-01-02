"""Cost-aware independent clique seed, upper cover, optional extension.
Current actual graph only; no reuse across calls or certainty of facts.
"""
from dataclasses import dataclass,replace
try:
    from .direct_relaxed_interval import DirectLower,DirectInterval,direct_upper,_output_cost,_audit_lower
    from .relaxed_cover_interval import _allow
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .relaxed_quotient import _parameters,ENTRY
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
except ImportError:
    from direct_relaxed_interval import DirectLower,DirectInterval,direct_upper,_output_cost,_audit_lower
    from relaxed_cover_interval import _allow
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from relaxed_quotient import _parameters,ENTRY
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES
ROUTES=('cost_cap','upper25','upper50','upper75','upper100')
def seed_escrow(s,w):return 7+w+s*(5+10*w)

def _audit_seed(graph,mask,ws,budget):
    m=_Meter(budget,graph.size)
    try:
        m.pay(4,1);m.need(type(mask) is int and 0<=mask<=graph.all_vertices and type(ws) is tuple and len(ws)==mask.bit_count(),'seed_shape')
        todo=mask;ix=len(ws)
        while todo:
            m.pay(2,6);i=todo.bit_length()-1;todo^=1<<i;ix-=1;other=mask^(1<<i)
            m.need(ws[ix]==graph.ids[i] and graph.rows[i]&other==other and not graph.forbidden[i]&other,'seed_not_clique')
        m.need(ix==0,'seed_size');return True,m.work
    except (_Budget,_Refuse):return False,m.work

def seed_clique(graph,budget):
    m=_Meter(budget,graph.size);w=m.words
    if budget<seed_escrow(0,w):return DirectLower(0,(),(),0,0,False)
    mask=0;s=0;candidate=graph.all_vertices
    while candidate:
        if m.work+3+6*w+seed_escrow(s+1,w)>budget:break
        m.pay(3,6);b=candidate&-candidate;i=b.bit_length()-1;mask|=b;candidate&=graph.rows[i];s+=1
    m.pay(3);todo=mask;ws=[]
    while todo:
        m.pay(3,4);b=todo&-todo;i=b.bit_length()-1;todo^=b;ws.append(graph.ids[i])
    ws=tuple(ws);ok,a=_audit_seed(graph,mask,ws,budget-m.work)
    return DirectLower(mask,ws if ok else (),(),m.work,a,ok)

def _extension(graph,seed,budget,k,num,den):
    # This internal seed must be freshly audited by seed_clique in same call.
    # No public acceptance of external verified booleans. Any modified witness
    # receives separate full independent deficit and missing-pair audit.
    m=_Meter(budget,graph.size);w=m.words;mask=seed.mask;S=len(seed.witness);G=0;initial=S
    try:
        m.pay(2,2);todo=graph.all_vertices^mask
        while todo:
            if m.work+4+5*w+(_output_cost(S,G,w) if S>initial else 0)>budget:break
            m.pay(4,5);b=todo&-todo;i=b.bit_length()-1;todo^=b
            if graph.forbidden[i]&mask:continue
            A=_allow(S+1,k,num,den);gap=S-(graph.rows[i]&mask).bit_count()
            if gap>A:continue
            # Reserve enough to accept and audit this candidate before
            # spending a whole selected-row feasibility check.
            escrow=_output_cost(S+1,G+gap,w)
            keep=_output_cost(S,G,w) if S>initial else 0
            if m.work+S*(2+5*w)+2+w+escrow>budget:continue
            old=mask;ok=True
            while old:
                if m.work+2+5*w+keep>budget:raise _Budget
                m.pay(2,5);a=old&-old;j=a.bit_length()-1;old^=a
                if S-(graph.rows[j]&(mask|b)).bit_count()>A:ok=False;break
            if ok:
                m.pay(2,1);mask|=b;S+=1;G+=gap
            # Future scans must always preserve already committed output.
            if S>initial and m.work+4+5*w+_output_cost(S,G,w)>budget:break
    except _Budget:pass
    if S==initial:return replace(seed,work=seed.work+m.work)
    m.pay(2);todo=mask;ws=[];missing=[]
    while todo:
        m.pay(2,4);b=todo&-todo;i=b.bit_length()-1;todo^=b;ws.append(graph.ids[i])
        m.pay(2,6);gaps=mask&~((1<<(i+1))-1)&~graph.rows[i]
        while gaps:
            m.pay(2,4);a=gaps&-gaps;j=a.bit_length()-1;gaps^=a;missing.append((graph.ids[i],graph.ids[j]))
    m.pay(1+S+G);assert len(ws)==S and len(missing)==G
    ws=tuple(ws);missing=tuple(missing);ok,a=_audit_lower(graph,mask,ws,missing,budget-m.work,k,num,den)
    return DirectLower(mask,ws if ok else (),missing if ok else (),seed.work+m.work,seed.audit_work+a,ok)

def full_cover_first_cap(n,w):
    # At most n admitted vertices, at most n outer starts, <=n/2
    # nontrivial class headers. P upper, B upper, one production+audit
    # bound calculation. Includes reserve even if all singleton classes.
    return n*(2+2*w+5+8*w+2+4*w)+(n//2)*(3+4*w)+5+w+2*(4+2*(n//2))

@dataclass(frozen=True)
class AllocationReceipt:
    result: DirectInterval
    route: str
    upper_cap: int
    seed_size: int
    seed_work: int
    selector_work: int

def allocated_graph_interval(graph,budget,*,k=None,numerator=None,denominator=None,route='cost_cap'):
    k,num,den=_parameters(k,numerator,denominator)
    if route not in ROUTES:raise ValueError('route')
    w=max(1,(graph.size+63)//64);min_upper=5+w;selector=24
    def finish(status,reason,lower=None,upper=None,cap=0,seed=None,paid=0):
        r=DirectInterval(status,reason,lower,upper,paid,budget)
        return AllocationReceipt(r,route,cap,len(seed.witness) if seed else 0,seed.total if seed else 0,paid)
    if budget<seed_escrow(0,w)+min_upper+selector:return finish('budget_exhausted','seed_escrow')
    seed=seed_clique(graph,budget-min_upper-selector)
    if not seed.ok:return finish('refused','seed_audit',seed)
    remaining=budget-seed.total-selector
    # Full cover first computation cap is a conservative structural cap,
    # no density guess. If lower is already n, trivial upper suffices.
    if len(seed.witness)==graph.size:cap=min_upper
    elif route=='cost_cap':cap=min(remaining,full_cover_first_cap(graph.size,w))
    else:cap=max(min_upper,remaining*int(route[5:])//100)
    upper=direct_upper(graph,cap,k=k,numerator=num,denominator=den)
    if not upper.ok:return finish('refused','upper_audit',seed,upper,cap,seed,selector)
    # No extension can improve an independently closed interval.
    lower=seed if len(seed.witness)==upper.upper else _extension(graph,seed,remaining-upper.total,k,num,den)
    if not lower.ok or len(lower.witness)>upper.upper:return finish('refused','lower_audit',lower,upper,cap,seed,selector)
    return finish('verified','allocated_structural_interval',lower,upper,cap,seed,selector)

def qualified_allocated_interval(world,view,verification_budget,*,owner,total_budget,k=None,numerator=None,denominator=None,route='cost_cap'):
    from .extraction import verify_current_view
    return _qualified_allocated(world,view,verification_budget,owner,total_budget,k,numerator,denominator,route,verify_current_view)

def _qualified_allocated(world,view,vb,owner,total_budget,k,num,den,route,verify_current_view):
    _parameters(k,num,den)
    if type(total_budget) is not int or total_budget<0 or route not in ROUTES:raise ValueError('budget/route')
    common=0
    def finish(status,reason):return AllocationReceipt(DirectInterval(status,reason,None,None,common,total_budget),route,0,0,0,0)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    common=ENTRY;v=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    common+=v.work_units
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-common
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry')
    rep,_=_from_verified_edges(world,view,owner,remaining);common+=rep.work
    if not rep.ok:return finish(rep.status,rep.reason)
    if total_budget-common<8:return finish('budget_exhausted','pin_escrow')
    z=allocated_graph_interval(rep.graph,total_budget-common-8,k=k,numerator=num,denominator=den,route=route)
    r=z.result
    if r.ok:
        m=_Meter(8,rep.graph.size)
        try:_pin(world,owner,view.generation,view.context,view.scope_version,m)
        except _Refuse as e:r=replace(r,status='refused',reason=str(e))
        common+=m.work
    return replace(z,result=replace(r,common_work=common+r.common_work,budget=total_budget))
