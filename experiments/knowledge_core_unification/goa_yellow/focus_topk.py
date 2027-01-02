"""Bounded structural top-k competing focus objects on current HKB.
Conditional clique cardinality/minimum excluded observation rows is not
truth, confidence, source independence, or a recommendation to retract.
"""
from dataclasses import dataclass,replace
try:
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .relaxed_quotient import ENTRY
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
except ImportError:
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from relaxed_quotient import ENTRY
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES
MODES=('topology','forced_full','forced_source')
CONTRACT='verified-hkb-focused-object-compatibility-cardinality-v1'

@dataclass(frozen=True)
class FocusAlternative:
    object: str
    witness: tuple
    sources: tuple
    cardinality: int
    upper_bound: int
    excluded_rows: int
    minimum_excluded_lower: int
    competing_focus_rows: int
    conditional_optimal: bool

@dataclass(frozen=True)
class FocusResult:
    status: str
    reason: str
    alternatives: tuple
    focus: tuple
    value_count: int
    audited_values: int
    exact_values: int
    ranking_complete: bool
    verification_work: int
    graph_work: int
    inventory_work: int
    solver_work: int
    audit_work: int
    budget: int
    epistemic_kind: str='competing_structural_hypotheses'
    contract: str=CONTRACT
    @property
    def work(self):return self.verification_work+self.graph_work+self.inventory_work+self.solver_work+self.audit_work
    @property
    def ok(self):return bool(self.alternatives) or (self.status=='verified' and self.value_count==0)

@dataclass(frozen=True)
class _Inventory:
    edges: tuple
    objects: dict
    anchors: dict
    source_rows: dict

def _inventory(graph,view,focus,m):
    m.pay(4);m.need(type(focus) is tuple and len(focus)==2 and all(type(x) is str and x for x in focus),'focus_shape')
    matches=[]
    for slot in view.slots:
        m.pay(2)
        if (slot.subject,slot.predicate)==focus:matches.append(slot)
    m.pay(2);m.need(len(matches)==1 and matches[0].functional and matches[0].status=='conflict','focus_not_closed_functional_conflict')
    n=graph.size;m.pay(4+3*n);byid={e.id:e for e in view.edges};edges=tuple(byid[k] for k in graph.ids)
    m.need(len(byid)==n,'view_inventory_size');objects={};anchors={};source_rows={};focal=0
    for i,e in enumerate(edges):
        m.pay(4,4);b=1<<i;source_rows[e.source]=source_rows.get(e.source,0)|b
        if (e.subject,e.predicate)==focus:
            m.pay(4,5);m.need(e.functional,'focus_schema');objects[e.object]=objects.get(e.object,0)|b
            key=e.object,e.source;anchors[key]=anchors.get(key,0)|b;focal|=b
    m.pay(3+n,1+n);m.need(len(objects)>=2 and set(matches[0].edge_ids)=={graph.ids[i] for i in range(n) if focal>>i&1},'focus_coverage')
    # Independently confirm true twin parity within each actual anchor group;
    # all same-source exact proposition duplicates have identical closed rows
    # and hard masks. This permits one forced representative per group.
    for a in anchors.values():
        m.pay(2,3);r=(a&-a).bit_length()-1;closed=graph.rows[r]|(1<<r);hard=graph.forbidden[r];todo=a
        while todo:
            m.pay(2,4);b=todo&-todo;i=b.bit_length()-1;todo^=b
            m.need(graph.rows[i]|b==closed and graph.forbidden[i]==hard,'anchor_true_twin')
    return _Inventory(edges,objects,anchors,source_rows)

def _better(best,candidate):
    # deterministic mask order among ties, not selected as factual preference
    return candidate if (candidate.bit_count(),-candidate)>(best.bit_count(),-best) else best

def _topology(inv,focus,graph,m,best):
    a,p=focus;nonfunc={};func={};bundles={};subjects={};inc={};out={}
    for i,e in enumerate(inv.edges):
        m.pay(5,2);b=1<<i;key=e.source,e.subject
        subjects[key]=subjects.get(key,0)|b
        if e.functional:
            m.pay(3,2);slot=(e.source,e.subject,e.predicate);values=func.setdefault(slot,{})
            values[e.object]=values.get(e.object,0)|b
        else:
            m.pay(2,2);nonfunc[key]=nonfunc.get(key,0)|b
        if e.subject!=e.object:
            m.pay(4,2);arc=(e.source,e.subject,e.object);bundles[arc]=bundles.get(arc,0)|b
    singles={}
    for key in subjects:
        m.pay(2);singles[key]=nonfunc.get(key,0)
    chosen={}
    for (s,x,r),values in func.items():
        winner=0
        for b in values.values():
            m.pay(2,2);winner=_better(winner,b)
        m.pay(2,2);singles[s,x]|=winner;chosen[s,x,r]=winner
    for s,x,y in bundles:
        m.pay(4)
        if (s,y) in singles:
            inc.setdefault((s,y),[]).append(x);out.setdefault((s,x),[]).append(y)
    # Any clique containing distinct propositions is single source. At
    # most three subjects; a two-subject clique has one oriented bundle,
    # three subjects necessarily form a directed 3-cycle. This is pinned
    # HKB pair classifier structure, independently checked by graph search.
    for (obj,s),anchor in inv.anchors.items():
        m.pay(4,5);single=(singles[s,a]^chosen[s,a,p])|anchor
        m.pay(2,2);best[obj]=_better(best[obj],single)
        if obj!=a and (s,obj) in singles:
            m.pay(3,3);best[obj]=_better(best[obj],bundles[s,a,obj]|singles[s,obj])
        for x in inc.get((s,a),()):
            m.pay(3,3);best[obj]=_better(best[obj],bundles[s,x,a]|single)
        if obj!=a:
            for x in out.get((s,obj),()):
                m.pay(4)
                if x!=a and x!=obj and (s,x,a) in bundles:
                    m.pay(2,4);best[obj]=_better(best[obj],bundles[s,a,obj]|bundles[s,obj,x]|bundles[s,x,a])

def _color_order(graph,P,m):
    ordered=[];bounds=[];remaining=P;color=0
    while remaining:
        m.pay(2,2);color+=1;avail=remaining
        while avail:
            m.pay(3,7);b=avail&-avail;i=b.bit_length()-1;remaining^=b;avail&=~b&~graph.rows[i]
            ordered.append(i);bounds.append(color)
    return ordered,bounds

def _forced_max(graph,anchor,P,m,best):
    # Same actual graph, forced representative already selected. Color
    # upper bound on remaining candidates, no induced graph allocation.
    base=anchor
    def visit(R,P,rs):
        nonlocal best
        m.pay(2,2)
        if rs+P.bit_count()<=best.bit_count():return
        if not P:best=_better(best,R);return
        # Necessary degree core for beating incumbent; no pruning of a
        # potential strict improvement. Candidate set shrinks monotonically.
        needed=best.bit_count()+1-rs
        while P and needed>1:
            reject=0;todo=P
            while todo:
                m.pay(2,5);b=todo&-todo;i=b.bit_length()-1;todo^=b
                if (graph.rows[i]&P).bit_count()+1<needed:reject|=b
            m.pay(1,2)
            if not reject:break
            P&=~reject
        if not P:return
        order,bounds=_color_order(graph,P,m)
        for t in range(len(order)-1,-1,-1):
            m.pay(2,2)
            if rs+bounds[t]<=best.bit_count():return
            i=order[t];b=1<<i
            if P&b:
                m.pay(1,3);new=R|b;best=_better(best,new)
                visit(new,P&graph.rows[i],rs+1);P^=b
    try:visit(base,P,base.bit_count())
    except _Budget:return best,False
    return best,True

def _forced_production(inv,graph,m,best,mode):
    for (obj,src),anchor in inv.anchors.items():
        m.pay(3,5);i=(anchor&-anchor).bit_length()-1
        P=graph.rows[i]&~anchor
        if mode=='forced_source':P&=inv.source_rows[src]
        best[obj],complete=_forced_max(graph,anchor,P,m,best[obj])
        if not complete:raise _Budget

def _has_larger(graph,anchor,P,target,m):
    # Independent decision search: descending greedy independent classes
    # bound the candidate subproblem; include/exclude branches recursively.
    # Return true only if explicit >target witness exists. No reliance on
    # production order/core, never report proof until complete traversal.
    def decide(P,need):
        m.pay(2,2)
        if need<=0:return True
        if P.bit_count()<need:return False
        remaining=P;classes=0
        while remaining:
            m.pay(2,2);classes+=1;avail=remaining
            while avail:
                m.pay(2,6);i=avail.bit_length()-1;b=1<<i;remaining^=b;avail&=~b&~graph.rows[i]
            if classes>=need:break
        if classes<need and not remaining:return False
        # deterministic high index branch; universe decreases, exact
        # include with compatible neighbors vs exclude.
        m.pay(2,4);i=P.bit_length()-1;b=1<<i
        return decide(P&graph.rows[i],need-1) or decide(P^b,need)
    return decide(P,target+1-anchor.bit_count())

def _local_audit(graph,inv,obj,mask,m):
    m.pay(4,3);m.need(type(mask) is int and 0<mask<=graph.all_vertices and mask&inv.objects[obj],'missing_focus')
    n=graph.size;todo=mask;ws=[];sources=set();s=mask.bit_count()
    while todo:
        m.pay(5,6);i=todo.bit_length()-1;b=1<<i;todo^=b
        m.need(graph.rows[i]&(mask^b)==(mask^b) and not graph.forbidden[i]&mask,'invalid_clique')
        e=inv.edges[i];ws.append(graph.ids[i]);sources.add(e.source)
    # reverse traversal yields descending row indices, reverse output
    m.pay(3+s+len(sources)*(2+max(1,len(sources).bit_length())))
    return tuple(reversed(ws)),tuple(sorted(sources))

def qualified_focus_topk(world,view,verification_budget,*,owner,total_budget,focus,top_k=3,mode='topology'):
    from .extraction import verify_current_view
    return _qualified_focus(world,view,verification_budget,owner,total_budget,focus,top_k,mode,verify_current_view)

def _qualified_focus(world,view,vb,owner,total_budget,focus,top_k,mode,verify_current_view):
    if type(total_budget) is not int or total_budget<0 or type(top_k) is not int or not 1<=top_k<=16 or mode not in MODES:raise ValueError('budget/topk/mode')
    vw=gw=iw=sw=aw=0;alts=[];nv=na=ne=0;rank=False
    def finish(s,r):return FocusResult(s,r,tuple(alts),focus,nv,na,ne,rank,vw,gw,iw,sw,aw,total_budget)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    iw=ENTRY;v=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    vw=v.work_units
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+v.reason)
    remaining=total_budget-iw-vw
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry')
    rep,_=_from_verified_edges(world,view,owner,remaining);gw=rep.work
    if not rep.ok:return finish(rep.status,rep.reason)
    graph=rep.graph;remaining-=gw
    if remaining<8:return finish('budget_exhausted','pin_escrow')
    m=_Meter(remaining-8,graph.size)
    try:inv=_inventory(graph,view,focus,m);nv=len(inv.objects)
    except (_Budget,_Refuse) as e:
        iw+=m.work;return finish('budget_exhausted' if isinstance(e,_Budget) else 'refused',str(e))
    iw+=m.work;available=remaining-8-m.work
    # Seed every object with all identical focal proposition rows, then
    # bounded solver improvements. Reserve half residual for independently
    # auditing actual witness/conditional upper. No unverified result.
    m=_Meter(available//2,graph.size)
    try:
        m.pay(2+nv);best=dict(inv.objects)
    except _Budget:return finish('budget_exhausted','seed_escrow')
    try:
        if mode=='topology':_topology(inv,focus,graph,m,best)
        else:_forced_production(inv,graph,m,best,mode)
    except _Budget:pass
    sw=m.work;left=available-sw;w=max(1,(graph.size+63)//64)
    unit=5+3*w+nv*(1+w);slots=min(top_k,nv,left//unit);reserve=slots*unit
    if slots==0:return finish('budget_exhausted','output_escrow')
    m=_Meter(left-reserve,graph.size)
    locals_={};exact={}
    try:
        m.pay(3+nv*(3+max(1,nv.bit_length())),nv);ordered=tuple(sorted(best,key=lambda obj:(-best[obj].bit_count(),obj)))
        # First audit requested result witnesses, then others. Exact ranking
        # requires all object lower/upper pairs independently matched.
        for obj in ordered:
            locals_[obj]=_local_audit(graph,inv,obj,best[obj],m)
        na=len(locals_)
    except (_Budget,_Refuse) as e:
        na=len(locals_)
        if isinstance(e,_Refuse):aw=m.work;return finish('refused',str(e))
    if na==nv:
        # Verify all conditional optima by independent decision traversals
        # over every true-twin anchor (no omitted source alternative).
        try:
            for obj in ordered:
                m.pay(2);target=best[obj].bit_count();proved=True
                for (value,src),anchor in inv.anchors.items():
                    m.pay(2)
                    if value!=obj:continue
                    m.pay(2,4);i=(anchor&-anchor).bit_length()-1;P=graph.rows[i]&~anchor
                    if _has_larger(graph,anchor,P,target,m):proved=False;break
                if proved:exact[obj]=True
        except _Budget:pass
    ne=len(exact);rank=na==nv and ne==nv
    # Output materialization charged and only already locally audited.
    out=_Meter(reserve,graph.size)
    for obj in ordered if na else ():
        if len(alts)>=slots:break
        if obj not in locals_:continue
        try:out.pay(5,3)
        except _Budget:rank=False;break
        ws,sources=locals_[obj];L=len(ws);U=L if obj in exact else graph.size
        # all focal rows counted once in inventory; no omitted object ties
        # hidden. Compute competing focal rows with charged scalar/bit ops.
        try:
            out.pay(nv, nv);competing=sum(b.bit_count() for x,b in inv.objects.items() if x!=obj)
        except _Budget:rank=False;break
        alts.append(FocusAlternative(obj,ws,sources,L,U,graph.size-L,graph.size-U,competing,obj in exact))
    aw=m.work+out.work
    if len(alts)<min(top_k,nv):rank=False
    fm=_Meter(8,graph.size)
    try:_pin(world,owner,view.generation,view.context,view.scope_version,fm)
    except _Refuse as e:iw+=fm.work;alts.clear();rank=False;return finish('refused',str(e))
    iw+=fm.work
    return finish('verified' if rank else 'partial', 'conditional_rank_complete' if rank else 'bounded_partial_alternatives')
