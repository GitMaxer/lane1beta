"""Exact bounded structural alternatives by object AND exact source-set.
Source labels are identifiers, not actual statistical independence or truth.
"""
from dataclasses import dataclass,replace
try:
    from .focus_topk import _inventory,_better,_forced_max,_has_larger,_local_audit,ENTRY
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
except ImportError:
    from focus_topk import _inventory,_better,_forced_max,_has_larger,_local_audit,ENTRY
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES
MODES=('topology_heap','topology_dp','forced_source_heap')
CONTRACT='verified-hkb-focused-object-source-set-cardinality-v1'

@dataclass(frozen=True)
class SourceAlternative:
    object: str
    sources: tuple
    witness: tuple
    cardinality: int
    upper_bound: int
    excluded_rows: int
    minimum_excluded_lower: int
    conditional_optimal: bool

@dataclass(frozen=True)
class SourceSetResult:
    status: str
    reason: str
    focus: tuple
    alternatives: tuple
    total_signatures: int
    singleton_count: int
    singleton_bounds_verified: int
    multi_objects_verified: int
    multi_frontier_upper: tuple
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
    def ok(self):return bool(self.alternatives)

@dataclass(frozen=True)
class _SourceGroups:
    names: tuple
    counts: tuple
    masks: tuple
    total: int

def _groups(graph,inv,m):
    grouped={};total_signatures=0
    for (obj,src),anchor in inv.anchors.items():
        m.pay(4,6);i=(anchor&-anchor).bit_length()-1
        # Independently validate the cross-source topology against actual
        # current graph: every cross-source positive neighbor of a focal
        # anchor is exactly another observation of its same proposition.
        actual=graph.rows[i]&~inv.source_rows[src];expected=inv.objects[obj]&~inv.source_rows[src]
        m.need(actual==expected,'cross_source_classifier_mismatch')
        grouped.setdefault(obj,[]).append((src,anchor))
    out={}
    for obj,items in grouped.items():
        t=len(items);m.pay(4+t*(4+max(1,t.bit_length())),t+2)
        ordered=tuple(sorted(items));names=tuple(s for s,_ in ordered);masks=tuple(a for _,a in ordered);counts=tuple(a.bit_count() for a in masks)
        out[obj]=_SourceGroups(names,counts,masks,sum(counts));total_signatures+=(1<<t)-1
    return out,total_signatures

def _topology_single(inv,focus,m,best):
    a,p=focus;nonfunc={};func={};bundles={};subjects={};inc={};out={}
    for i,e in enumerate(inv.edges):
        m.pay(5,2);b=1<<i;key=e.source,e.subject;subjects[key]=subjects.get(key,0)|b
        if e.functional:
            m.pay(3,2);slot=(e.source,e.subject,e.predicate);values=func.setdefault(slot,{})
            values[e.object]=values.get(e.object,0)|b
        else:m.pay(2,2);nonfunc[key]=nonfunc.get(key,0)|b
        if e.subject!=e.object:
            m.pay(4,2);arc=(e.source,e.subject,e.object);bundles[arc]=bundles.get(arc,0)|b
    singles={}
    for key in subjects:m.pay(2);singles[key]=nonfunc.get(key,0)
    chosen={}
    for (s,x,r),values in func.items():
        winner=0
        for b in values.values():m.pay(2,2);winner=_better(winner,b)
        m.pay(2,2);singles[s,x]|=winner;chosen[s,x,r]=winner
    for s,x,y in bundles:
        m.pay(4)
        if (s,y) in singles:inc.setdefault((s,y),[]).append(x);out.setdefault((s,x),[]).append(y)
    for (obj,s),anchor in inv.anchors.items():
        key=obj,s;m.pay(4,5);single=(singles[s,a]^chosen[s,a,p])|anchor
        m.pay(2,2);best[key]=_better(best[key],single)
        if obj!=a and (s,obj) in singles:
            m.pay(3,3);best[key]=_better(best[key],bundles[s,a,obj]|singles[s,obj])
        for x in inc.get((s,a),()):
            m.pay(3,3);best[key]=_better(best[key],bundles[s,x,a]|single)
        if obj!=a:
            for x in out.get((s,obj),()):
                m.pay(4)
                if x!=a and x!=obj and (s,x,a) in bundles:
                    m.pay(2,4);best[key]=_better(best[key],bundles[s,a,obj]|bundles[s,obj,x]|bundles[s,x,a])

def _lex_less(a,b,m):
    m.pay(2,5)
    d=a^b
    if not d:return False
    bit=d&-d
    # At first differing source index, set containing it is lex earlier
    # unless the other set is an exhausted prefix.
    return bool(b&~(bit-1)) if a&bit else not bool(a&~(bit-1))

def _before(a,b,m):
    # items score, selected-source bitmask; score descending then lex tuple
    m.pay(1)
    if a[0]!=b[0]:return a[0]>b[0]
    return _lex_less(a[1],b[1],m)

class _Heap:
    def __init__(self,m):self.a=[];self.m=m
    def push(self,x):
        self.m.pay(2);a=self.a;a.append(x);i=len(a)-1
        while i:
            self.m.pay(2);p=(i-1)//2
            if not _before(a[i],a[p],self.m):break
            self.m.pay(1);a[i],a[p]=a[p],a[i];i=p
    def pop(self):
        self.m.pay(3);a=self.a;result=a[0];x=a.pop()
        if a:
            a[0]=x;i=0
            while True:
                self.m.pay(3);j=2*i+1
                if j>=len(a):break
                if j+1<len(a) and _before(a[j+1],a[j],self.m):j+=1
                if not _before(a[j],a[i],self.m):break
                self.m.pay(1);a[i],a[j]=a[j],a[i];i=j
        return result

def _heap_multi(counts,k,m):
    # Unique omission tree: from a selected set, omit indices strictly
    # greater than its previous omitted index. Positive weights guarantee
    # every child lower score, so popped sequence exact prefix even on tie.
    s=len(counts)
    if s<2:return (),True,0
    m.pay(3+s,1);total=sum(counts);heap=_Heap(m);full=(1<<s)-1;out=[]
    try:
        heap.push((total,full,-1))
        while heap.a and len(out)<k:
            score,mask,last=heap.pop();m.pay(2,1);out.append((score,mask))
            if len(out)==k:return tuple(out),True,score
            if mask.bit_count()>2:
                for i in range(last+1,s):
                    m.pay(2,2);heap.push((score-counts[i],mask^(1<<i),i))
        return tuple(out),True,0
    except _Budget:return tuple(out),False,total

def _merge(lists,k,m):
    # Merge already sorted streams; positivity excludes prefix ties at
    # equal score, so adding a common later source preserves stream rank.
    m.pay(2+len(lists));idx=[0]*len(lists);out=[]
    while len(out)<k:
        winner=-1
        for j,L in enumerate(lists):
            m.pay(2)
            if idx[j]<len(L) and (winner<0 or _before(L[idx[j]],lists[winner][idx[winner]],m)):winner=j
        if winner<0:break
        m.pay(2);out.append(lists[winner][idx[winner]]);idx[winner]+=1
    return out

def _dp_multi(counts,k,m):
    s=len(counts)
    if s<2:return (),True,0
    m.pay(2+s);one=[];many=[];total=sum(counts)
    try:
        for i,c in enumerate(counts):
            m.pay(2,1);bit=1<<i
            ext_many=[];ext_one=[]
            for score,mask in many:m.pay(2,1);ext_many.append((score+c,mask|bit))
            for score,mask in one:m.pay(2,1);ext_one.append((score+c,mask|bit))
            new_many=_merge((many,ext_many,ext_one),k,m);new_one=_merge((one,[(c,bit)]),k,m)
            many,one=new_many,new_one
        return tuple(many),True,many[-1][0] if len(many)==k else 0
    except _Budget:return tuple(many),False,total

def _source_tuple(groups,mask,m):
    count=mask.bit_count();m.pay(2+count,3*count);out=[];todo=mask
    while todo:
        b=todo&-todo;i=b.bit_length()-1;todo^=b;out.append(groups.names[i])
    return tuple(out)
def _source_witness(groups,mask,m):
    result=0;todo=mask
    while todo:
        m.pay(2,4);b=todo&-todo;i=b.bit_length()-1;todo^=b;result|=groups.masks[i]
    return result

def qualified_source_set_topk(world,view,verification_budget,*,owner,total_budget,focus,top_k=5,mode='topology_heap'):
    from .extraction import verify_current_view
    return _qualified_source_sets(world,view,verification_budget,owner,total_budget,focus,top_k,mode,verify_current_view)

def _qualified_source_sets(world,view,vb,owner,total_budget,focus,top_k,mode,verify_current_view):
    if type(total_budget) is not int or total_budget<0 or type(top_k) is not int or not 1<=top_k<=16 or mode not in MODES:raise ValueError('budget/topk/mode')
    vw=gw=iw=sw=aw=0;alts=[];total=ns=ps=pm=0;frontier=();rank=False
    def finish(s,r):return SourceSetResult(s,r,focus,tuple(alts),total,ns,ps,pm,frontier,rank,vw,gw,iw,sw,aw,total_budget)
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
    try:
        inv=_inventory(graph,view,focus,m);groups,total=_groups(graph,inv,m);ns=len(inv.anchors)
    except (_Budget,_Refuse) as e:
        iw+=m.work;return finish('budget_exhausted' if isinstance(e,_Budget) else 'refused',str(e))
    iw+=m.work;available=remaining-8-m.work
    m=_Meter(available//2,graph.size)
    try:
        m.pay(2+ns+4*len(groups),len(groups))
        best=dict(inv.anchors);multi={obj:((g.total,(1<<len(g.names))-1),) if len(g.names)>=2 else () for obj,g in groups.items()}
        done={obj:len(g.names)<2 for obj,g in groups.items()};front={obj:g.total if len(g.names)>=2 else 0 for obj,g in groups.items()}
    except _Budget:return finish('budget_exhausted','seed_escrow')
    try:
        if mode.startswith('topology'):_topology_single(inv,focus,m,best)
        else:
            for key,anchor in inv.anchors.items():
                m.pay(3,5);obj,src=key;i=(anchor&-anchor).bit_length()-1;P=graph.rows[i]&~anchor&inv.source_rows[src]
                best[key],complete=_forced_max(graph,anchor,P,m,best[key])
                if not complete:raise _Budget
        for obj,g in groups.items():
            m.pay(2)
            out,ok,ub=(_dp_multi if mode=='topology_dp' else _heap_multi)(g.counts,top_k,m)
            if out:
                if ok:multi[obj]=out
                else:
                    # Preserve known full-source root if DP stopped in
                    # prefix. All remaining candidates are valid subsets.
                    m.pay(2+len(out));root=multi[obj][0] if multi[obj] else None
                    multi[obj]=tuple(([root] if root else [])+[x for x in out if x!=root])[:top_k]
            done[obj]=ok;front[obj]=ub
            if not ok:break
    except _Budget:pass
    sw=m.work;left=available-sw
    selection=_Meter(left//3,graph.size);candidates=[];local=[];exact_single=set();multi_verified=set()
    # Bounded insertion into a k-sized frontier; compare compact source
    # masks without constructing huge source tuples or witnesses.
    def insert(c):
        score,obj,srcmask,mask=c;at=len(candidates)
        for j,old in enumerate(candidates):
            selection.pay(3)
            if score>old[0] or (score==old[0] and (obj<old[1] or (obj==old[1] and _lex_less(srcmask,old[2],selection)))):
                at=j;break
        if at<top_k:
            selection.pay(2+len(candidates)-at);candidates.insert(at,c)
            if len(candidates)>top_k:candidates.pop()
    full_candidates=False
    try:
        # source-index maps are only query local, charged once.
        index={}
        for obj,g in groups.items():
            selection.pay(2+3*len(g.names));index[obj]={name:i for i,name in enumerate(g.names)}
        for (obj,src),mask in best.items():
            selection.pay(3,2);insert((mask.bit_count(),obj,1<<index[obj][src],mask))
        for obj,items in multi.items():
            for score,srcmask in items:
                selection.pay(2);insert((score,obj,srcmask,None))
        full_candidates=True
    except _Budget:pass
    m=_Meter(left-selection.work,graph.size)
    try:
        for score,obj,srcmask,mask in candidates:
            g=groups[obj];names=_source_tuple(g,srcmask,m)
            ismulti=mask is None
            if ismulti:mask=_source_witness(g,srcmask,m)
            ws,sources=_local_audit(graph,inv,obj,mask,m)
            m.pay(6+len(sources));m.need(sources==names and len(ws)==score,'source_signature')
            if ismulti:
                expected=0
                for src in sources:m.pay(2,1);expected+=inv.anchors[obj,src].bit_count()
                m.need(expected==score,'multi_conditional_count')
            m.pay(5,1);local.append((obj,sources,ws,score,ismulti))
    except (_Budget,_Refuse) as e:
        if isinstance(e,_Refuse):aw=selection.work+m.work;return finish('refused',str(e))
    # Materialization of each stored local record prepaid. Independent
    # singleton upper decisions and alternate exact multi enumerator.
    if full_candidates and len(local)==min(top_k,total):
        try:
            for key,anchor in inv.anchors.items():
                obj,src=key;m.pay(3,5);i=(anchor&-anchor).bit_length()-1;P=graph.rows[i]&~anchor&inv.source_rows[src];target=best[key].bit_count()
                if not _has_larger(graph,anchor,P,target,m):m.pay(1);exact_single.add(key)
            for obj,g in groups.items():
                m.pay(2)
                if not done[obj]:continue
                audit_out,ok,_=(_heap_multi if mode=='topology_dp' else _dp_multi)(g.counts,top_k,m)
                if ok:
                    m.pay(2+len(audit_out),len(audit_out));m.need(audit_out==multi[obj],'multi_topk_mismatch');multi_verified.add(obj)
        except (_Budget,_Refuse) as e:
            if isinstance(e,_Refuse):aw=selection.work+m.work;return finish('refused',str(e))
    ps=len(exact_single);pm=len(multi_verified);rank=full_candidates and len(local)==min(top_k,total) and ps==ns and pm==len(groups)
    # Frontier recorded during candidate initialization/production. For an
    # unverified producer either total focal rows (safe) or completed
    # producer prefix upper; expose conservative total until verified.
    # Tuple construction charged in the original group initialization.
    frontier=tuple((obj,front[obj] if obj in multi_verified else (g.total if len(g.names)>=2 else 0)) for obj,g in groups.items())
    for obj,sources,ws,score,srcmask in local:
        exact=bool(srcmask) or (obj,sources[0]) in exact_single
        U=score if exact else inv.source_rows[sources[0]].bit_count()
        alts.append(SourceAlternative(obj,sources,ws,score,U,graph.size-score,graph.size-U,exact))
    aw=selection.work+m.work;fm=_Meter(8,graph.size)
    try:_pin(world,owner,view.generation,view.context,view.scope_version,fm)
    except _Refuse as e:iw+=fm.work;alts.clear();rank=False;return finish('refused',str(e))
    iw+=fm.work
    return finish('verified' if rank else 'partial','source_set_rank_complete' if rank else 'bounded_partial_alternatives')
