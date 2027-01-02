"""Objective-safe top-k singleton pruning against feasible multisource rank.
Independent audit of every omitted anchor, exact tie ordering, current HKB.
"""
from dataclasses import dataclass,replace
try:
    from .source_set_topk import (SourceSetResult,SourceAlternative,_groups,_heap_multi,_dp_multi,_lex_less,_source_tuple,_source_witness)
    from .focus_topk import _inventory,_better,_forced_max,_has_larger,_local_audit,ENTRY
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
except ImportError:
    from source_set_topk import (SourceSetResult,SourceAlternative,_groups,_heap_multi,_dp_multi,_lex_less,_source_tuple,_source_witness)
    from focus_topk import _inventory,_better,_forced_max,_has_larger,_local_audit,ENTRY
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES
MODES=('threshold_forced','threshold_topology')

@dataclass(frozen=True)
class ThresholdResult:
    result: SourceSetResult
    preflight_skips: int
    seed_exact: int
    searched: int
    omission_proofs: int
    selected_exact: int
    decision_calls: int
    @property
    def work(self):return self.result.work

def _earlier(a,b,m):
    # rank (score,object,source mask,actual witness mask|None)
    m.pay(3)
    return a[0]>b[0] or (a[0]==b[0] and (a[1]<b[1] or (a[1]==b[1] and _lex_less(a[2],b[2],m))))

def _insert(front,c,k,m):
    at=len(front)
    for j,old in enumerate(front):
        if _earlier(c,old,m):at=j;break
    if at<k:
        m.pay(2+len(front)-at);front.insert(at,c)
        if len(front)>k:front.pop()

def _source_indices(groups,m):
    out={}
    for obj,g in groups.items():
        m.pay(2+3*len(g.names));out[obj]={name:i for i,name in enumerate(g.names)}
    return out

def _rank_candidates(best,multi,index,k,m):
    front=[]
    complete=False
    try:
        for (obj,src),mask in best.items():
            m.pay(3,2);_insert(front,(mask.bit_count(),obj,1<<index[obj][src],mask),k,m)
        for obj,items in multi.items():
            for score,srcmask in items:m.pay(2);_insert(front,(score,obj,srcmask,None),k,m)
        complete=True
    except _Budget:pass
    return front,complete

def _candidate_bound(graph,inv,key,anchor,m):
    obj,src=key;m.pay(3,6);i=(anchor&-anchor).bit_length()-1;P=graph.rows[i]&~anchor&inv.source_rows[src]
    return anchor.bit_count()+P.bit_count(),P

def _targeted_topology(inv,focus,active,m,best,attempts):
    a,p=focus;m.pay(2+len(active));active_sources={src for _,src in active}
    nonfunc={};func={};bundles={};subjects={};inc={};out={}
    for i,e in enumerate(inv.edges):
        m.pay(1)
        if e.source not in active_sources:continue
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
    for obj,s in active:
        attempts[0]+=1;key=obj,s;anchor=inv.anchors[key];m.pay(4,5);single=(singles[s,a]^chosen[s,a,p])|anchor
        m.pay(2,2);best[key]=_better(best[key],single)
        if obj!=a and (s,obj) in singles:m.pay(3,3);best[key]=_better(best[key],bundles[s,a,obj]|singles[s,obj])
        for x in inc.get((s,a),()):m.pay(3,3);best[key]=_better(best[key],bundles[s,x,a]|single)
        if obj!=a:
            for x in out.get((s,obj),()):
                m.pay(4)
                if x!=a and x!=obj and (s,x,a) in bundles:m.pay(2,4);best[key]=_better(best[key],bundles[s,a,obj]|bundles[s,obj,x]|bundles[s,x,a])

def qualified_threshold_topk(world,view,verification_budget,*,owner,total_budget,focus,top_k=5,mode='threshold_topology'):
    from .extraction import verify_current_view
    return _qualified_threshold(world,view,verification_budget,owner,total_budget,focus,top_k,mode,verify_current_view)

def _qualified_threshold(world,view,vb,owner,total_budget,focus,top_k,mode,verify_current_view):
    if type(total_budget) is not int or total_budget<0 or type(top_k) is not int or not 1<=top_k<=16 or mode not in MODES:raise ValueError('budget/topk/mode')
    vw=gw=iw=sw=aw=0;alts=[];total=ns=ps=pm=0;frontier=();rank=False;skips=seedexact=searched=omissions=selected_exact=decisions=0
    def finish(s,r):
        z=SourceSetResult(s,r,focus,tuple(alts),total,ns,ps,pm,frontier,rank,vw,gw,iw,sw,aw,total_budget)
        return ThresholdResult(z,skips,seedexact,searched,omissions,selected_exact,decisions)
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
        inv=_inventory(graph,view,focus,m);groups,total=_groups(graph,inv,m);ns=len(inv.anchors);index=_source_indices(groups,m)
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
        # Multi source first: feasible strong lower ranks often make
        # expensive singleton reasoning irrelevant to caller's objective.
        for obj,g in groups.items():
            m.pay(2);out,ok,ub=_heap_multi(g.counts,top_k,m)
            if out:multi[obj]=out
            done[obj]=ok;front[obj]=ub
            if not ok:raise _Budget
        preliminary,complete=_rank_candidates(best,multi,index,top_k,m)
        if not complete:raise _Budget
        threshold=preliminary[-1] if len(preliminary)==top_k else None;active=[]
        for key,anchor in inv.anchors.items():
            obj,src=key;bound,P=_candidate_bound(graph,inv,key,anchor,m)
            m.pay(2,2);candidate=(bound,obj,1<<index[obj][src],anchor)
            if bound==anchor.bit_count():seedexact+=1;continue
            if threshold is not None and _earlier(threshold,candidate,m):
                skips+=1;continue
            m.pay(2);active.append(key)
        if active:
            if mode=='threshold_topology':
                attempts=[0]
                try:_targeted_topology(inv,focus,active,m,best,attempts)
                finally:searched=attempts[0]
            else:
                for key in active:
                    searched+=1;anchor=inv.anchors[key];_,P=_candidate_bound(graph,inv,key,anchor,m)
                    best[key],complete=_forced_max(graph,anchor,P,m,best[key])
                    if not complete:raise _Budget
    except _Budget:pass
    sw=m.work;left=available-sw
    selection=_Meter(left//3,graph.size);candidates,full_candidates=_rank_candidates(best,multi,index,top_k,selection)
    m=_Meter(left-selection.work,graph.size);local=[];selected={};exact=set();multi_verified=set()
    try:
        for score,obj,srcmask,mask in candidates:
            g=groups[obj];names=_source_tuple(g,srcmask,m);ismulti=mask is None
            if ismulti:mask=_source_witness(g,srcmask,m)
            ws,sources=_local_audit(graph,inv,obj,mask,m)
            m.pay(6+len(sources));m.need(sources==names and len(ws)==score,'source_signature')
            if ismulti:
                expected=0
                for src in sources:m.pay(2,1);expected+=inv.anchors[obj,src].bit_count()
                m.need(expected==score,'multi_conditional_count')
            else:m.pay(2);selected[obj,sources[0]]=score
            m.pay(5,1);local.append((obj,sources,ws,score,ismulti,srcmask))
    except (_Budget,_Refuse) as e:
        if isinstance(e,_Refuse):aw=selection.work+m.work;return finish('refused',str(e))
    # Every singleton signature independently checked. Omitted candidates
    # only need upper rank strictly later than final kth, not exact global
    # conditional maxima. Selected ones require exact conditional bound.
    if full_candidates and len(local)==min(top_k,total):
        threshold=local[-1];threshold_rank=(threshold[3],threshold[0],threshold[5],None)
        try:
            for key,anchor in inv.anchors.items():
                obj,src=key
                # Independently recompute from closed representative
                # neighborhood rather than production anchor+open split.
                m.pay(4,7);i=(anchor&-anchor).bit_length()-1;closed=(graph.rows[i]|(1<<i))&inv.source_rows[src]
                bound=closed.bit_count();P=closed&~anchor
                if key in selected:
                    target=selected[key]
                    if bound<=target:proved=True
                    else:decisions+=1;proved=not _has_larger(graph,anchor,P,target,m)
                    if proved:m.pay(1);exact.add(key);selected_exact+=1;ps+=1
                else:
                    # If equal score and lex signature earlier than kth,
                    # must prove strict lower (< kth score). Otherwise a
                    # tie is allowed but cannot outrank. Source bitmask
                    # lex is compared only within same object.
                    m.pay(2,1);same_score=(threshold_rank[0],obj,1<<index[obj][src],None)
                    tie_earlier=_earlier(same_score,threshold_rank,m)
                    target=threshold_rank[0]-int(tie_earlier)
                    if bound<=target:proved=True
                    else:decisions+=1;proved=not _has_larger(graph,anchor,P,target,m)
                    if proved:omissions+=1;ps+=1
            for obj,g in groups.items():
                m.pay(2)
                if not done[obj]:continue
                audit_out,ok,_=_dp_multi(g.counts,top_k,m)
                if ok:
                    m.pay(2+len(audit_out),len(audit_out));m.need(audit_out==multi[obj],'multi_topk_mismatch');multi_verified.add(obj)
        except (_Budget,_Refuse) as e:
            if isinstance(e,_Refuse):aw=selection.work+m.work;return finish('refused',str(e))
    pm=len(multi_verified);rank=full_candidates and len(local)==min(top_k,total) and ps==ns and pm==len(groups)
    frontier=tuple((obj,front[obj] if obj in multi_verified else (g.total if len(g.names)>=2 else 0)) for obj,g in groups.items())
    for obj,sources,ws,score,ismulti,_ in local:
        proven=ismulti or (obj,sources[0]) in exact;U=score if proven else inv.source_rows[sources[0]].bit_count()
        alts.append(SourceAlternative(obj,sources,ws,score,U,graph.size-score,graph.size-U,proven))
    aw=selection.work+m.work;fm=_Meter(8,graph.size)
    try:_pin(world,owner,view.generation,view.context,view.scope_version,fm)
    except _Refuse as e:iw+=fm.work;alts.clear();rank=False;return finish('refused',str(e))
    iw+=fm.work
    return finish('verified' if rank else 'partial','threshold_rank_complete' if rank else 'bounded_partial_alternatives')
