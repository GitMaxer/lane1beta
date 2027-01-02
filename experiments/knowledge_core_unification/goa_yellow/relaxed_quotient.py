"""Exact integer count quotient of verified compatible true-twin observations.

Only current HKB same-source identical-proposition groups are proposed.
Independent current reread and full graph expansion parity mandatory.
Counts are 0..multiplicity, NOT arbitrary saturation. Hard forbidden groups
cannot co-select. Relaxed outputs always hypotheses with actual missing pairs,
no semantic proof or inferred compatibility. Generic structural partition seam
also requires exact true-twin full row parity.
"""
from dataclasses import dataclass,replace
from typing import Any
try:
    from .operators import SearchResult,MAX_VERTICES
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .proposition_diversity import _actual_entries
    from .budget_audit import audit_search_result
except ImportError:
    from operators import SearchResult,MAX_VERTICES
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from proposition_diversity import _actual_entries
    from budget_audit import audit_search_result

MODES=('count_seeded','count_pruned')
CONTRACT='verified-positive-true-twin-count-quotient-v1'
ENTRY=8

@dataclass(frozen=True)
class Quotient:
    ids: tuple[str,...]
    groups: tuple[tuple[int,...],...]
    labels: tuple
    masks: tuple[int,...]
    rows: tuple[int,...]
    forbidden: tuple[int,...]
    @property
    def size(self):return len(self.groups)
    @property
    def multiplicities(self):return tuple(len(g) for g in self.groups)

@dataclass(frozen=True)
class QuotientParity:
    status: str
    reason: str
    work: int
    @property
    def ok(self):return self.status=='verified'

@dataclass(frozen=True)
class CountSolve:
    status: str
    reason: str
    search: SearchResult|None
    counts: tuple[int,...]
    solver_work: int
    reconstruction_work: int
    audit_work: int
    nodes: int
    seed_size: int
    capacity_reductions: int
    saturation_steps: int
    @property
    def work(self):return self.solver_work+self.reconstruction_work+self.audit_work
    @property
    def ok(self):return self.status=='verified' and self.search is not None

@dataclass(frozen=True)
class QuotientResult:
    owner: str
    generation: str
    scope: str
    scope_version: str
    mode: str
    status: str
    reason: str
    verification: Any
    graph_work: int
    group_work: int
    parity: QuotientParity|None
    quotient: Quotient|None
    solve: CountSolve|None
    budget: int
    epistemic_kind: str='hypothesis'
    contract: str=CONTRACT
    @property
    def verification_work(self):return self.verification.work_units if self.verification is not None else 0
    @property
    def work(self):return self.verification_work+self.graph_work+self.group_work+(self.parity.work if self.parity is not None else 0)+(self.solve.work if self.solve is not None else 0)
    @property
    def ok(self):return self.status=='verified' and self.solve is not None and self.solve.ok
    @property
    def independently_optimal(self):return self.ok and self.quotient is not None and len(self.solve.search.witness)==len(self.quotient.ids)


def _partition_masks(graph,groups,m):
    n=graph.size;m.pay(3);m.need(type(groups) is tuple and len(groups)<=n,'group_shape')
    masks=[];seen=0;last_min=-1
    for g in groups:
        m.pay(3);m.need(type(g) is tuple and 1<=len(g)<=n,'group_tuple')
        mask=0;last=-1
        for i in g:
            m.pay(2,3);m.need(type(i) is int and last<i<n,'group_index_order');bit=1<<i
            m.need(not seen&bit,'group_overlap');seen|=bit;mask|=bit;last=i
        m.need(g[0]>last_min,'group_order');last_min=g[0];masks.append(mask)
    m.pay(2+len(masks),1);m.need(seen==graph.all_vertices,'group_omission')
    return tuple(masks)


def _make_quotient(graph,groups,labels,m):
    masks=_partition_masks(graph,groups,m);rows=[];hard=[]
    m.pay(2);m.need(type(labels) is tuple and len(labels)==len(groups),'label_shape')
    for i,g in enumerate(groups):
        m.pay(3,3);r=graph.rows[g[0]];f=graph.forbidden[g[0]]
        m.need((r|(1<<g[0]))&masks[i]==masks[i] and not f&masks[i],'nonpositive_or_forbidden_twin_group')
        pos=bad=0
        for j,mask in enumerate(masks):
            m.pay(2)
            if i==j:continue
            m.pay(2,4);a=r&mask;b=f&mask
            m.need(a in (0,mask) and b in (0,mask) and not(a and b),'nonuniform_group_relation')
            if a:m.pay(0,2);pos|=1<<j
            if b:m.pay(0,2);bad|=1<<j
        rows.append(pos);hard.append(bad)
    m.pay(3+2*len(groups));return Quotient(graph.ids,groups,labels,masks,tuple(rows),tuple(hard))


def _verify_expansion(graph,q,m):
    """Independently check every expanded positive AND forbidden full row."""
    m.pay(5+graph.size);m.need(type(q) is Quotient and q.ids==graph.ids,'quotient_id_pin')
    masks=_partition_masks(graph,q.groups,m);k=len(masks)
    m.pay(4+k);m.need(q.masks==masks and type(q.labels) is tuple and len(q.labels)==k and
                      type(q.rows) is tuple and type(q.forbidden) is tuple and len(q.rows)==len(q.forbidden)==k,'quotient_shape')
    m.pay(2,2);allg=(1<<k)-1
    for i,g in enumerate(q.groups):
        m.pay(4,4);r=q.rows[i];f=q.forbidden[i]
        m.need(type(r) is int and type(f) is int and 0<=r<=allg and 0<=f<=allg and
               not ((r|f)&(1<<i)) and not r&f,'quotient_relation_shape')
        expected=masks[i];bad=0
        while r:
            m.pay(2,5);bit=r&-r;j=bit.bit_length()-1;r^=bit;expected|=masks[j]
        while f:
            m.pay(2,5);bit=f&-f;j=bit.bit_length()-1;f^=bit;bad|=masks[j]
        for v in g:
            m.pay(2,3);m.need(graph.rows[v]==expected^(1<<v) and graph.forbidden[v]==bad,'full_row_twin_parity')
    return True


def verify_quotient_graph(graph,q,*,budget:int)->QuotientParity:
    m=_Meter(budget,graph.size)
    try:_verify_expansion(graph,q,m);return QuotientParity('verified','all_full_rows',m.work)
    except _Budget:return QuotientParity('budget_exhausted','parity_budget',m.work)
    except _Refuse as e:return QuotientParity('refused',str(e),m.work)


def _groups_from_view(graph,view,m):
    m.pay(2+2*graph.size);lookup={key:i for i,key in enumerate(graph.ids)};groups={}
    for e in view.edges:
        m.pay(5);m.need(e.id in lookup and e.context==view.context and e.version==view.generation and
               e.scope_version==view.scope_version and e.polarity==1 and e.status=='observation','current_group_ref')
        key=e.source,(e.subject,e.predicate,e.object);groups.setdefault(key,[]).append(lookup[e.id])
    n=graph.size;m.pay(3+n*(5+2*max(1,n.bit_length())))
    ordered=sorted(((tuple(sorted(v)),k) for k,v in groups.items()),key=lambda z:z[0][0])
    return tuple(g for g,k in ordered),tuple(k for g,k in ordered)


def _audit_actual_groups(world,view,owner,graph,q,budget):
    m=_Meter(budget,graph.size)
    try:
        _pin(world,owner,view.generation,view.context,view.scope_version,m)
        actual,_=_actual_entries(world,view,m);n=len(actual)
        m.pay(3+2*graph.size+n*(3+max(1,n.bit_length())))
        lookup={key:i for i,key in enumerate(graph.ids)};ordered=sorted(actual,key=lambda e:(e.source,e.proposition,e.id))
        groups=[];key=None;members=[]
        for e in ordered:
            m.pay(4);k=e.source,e.proposition;m.need(e.id in lookup,'audit_group_foreign_id')
            if k!=key:
                if key is not None:m.pay(1+len(members));groups.append((tuple(members),key))
                key=k;members=[]
            members.append(lookup[e.id])
        if key is not None:m.pay(1+len(members));groups.append((tuple(members),key))
        m.pay(3+len(groups)*(3+max(1,len(groups).bit_length())));groups.sort(key=lambda z:z[0][0])
        m.need(tuple(g for g,k in groups)==q.groups and tuple(k for g,k in groups)==q.labels,'actual_duplicate_partition_mismatch')
        _verify_expansion(graph,q,m);_pin(world,owner,view.generation,view.context,view.scope_version,m)
        return QuotientParity('verified','actual_groups_all_full_rows',m.work)
    except _Budget:return QuotientParity('budget_exhausted','parity_budget',m.work)
    except _Refuse as e:return QuotientParity('refused',str(e),m.work)


def _parameters(k,numerator,denominator):
    if k is not None:
        if type(k) is not int or not 1<=k<=MAX_VERTICES or numerator is not None or denominator is not None:raise ValueError('k-plex parameters')
        return k,None,None
    if type(numerator) is not int or type(denominator) is not int or not 1<=numerator<=denominator<=1_000_000:raise ValueError('QC parameters')
    return None,numerator,denominator


def _charges(n,q,s,g):
    w=max(1,(n+63)//64)
    reconstruct=5+2*q+s*(5+12*w)+g*(3+4*w)
    audit=28+2*n+s*(7+10*w)+g*(5+3*w)
    count_audit=6+s+2*q+2*n
    return reconstruct,audit,count_audit


def _reconstruct(graph,q,x,s,g,budget):
    m=_Meter(budget,graph.size);m.pay(2+q.size);mask=0
    for i,count in enumerate(x):
        m.pay(1);m.need(type(count) is int and 0<=count<=len(q.groups[i]),'count_bounds')
        m.pay(count,2*count)
        for v in q.groups[i][:count]:mask|=1<<v
    m.pay(1+s,4*s);idx=[];todo=mask
    while todo:
        bit=todo&-todo;v=bit.bit_length()-1;todo^=bit;idx.append(v)
    m.need(len(idx)==s,'count_size');missing=[]
    for v in idx:
        m.pay(2,6);gaps=mask&~((1<<(v+1))-1)&~graph.rows[v]
        while gaps:
            m.pay(2,4);bit=gaps&-gaps;j=bit.bit_length()-1;gaps^=bit;missing.append((graph.ids[v],graph.ids[j]))
    m.pay(2+s+g);m.need(len(missing)==g,'count_missing_pairs')
    return tuple(graph.ids[i] for i in idx),tuple(missing),m.work


def _count_audit(graph,q,x,witness,budget):
    m=_Meter(budget,graph.size);m.pay(2+len(witness));seen=set(witness)
    m.pay(2);m.need(type(x) is tuple and len(x)==q.size and len(seen)==len(witness),'count_receipt_shape');total=0
    for group,count in zip(q.groups,x):
        m.pay(2);m.need(type(count) is int and 0<=count<=len(group),'count_bounds');total+=count
        for j,v in enumerate(group):
            m.pay(2);m.need((graph.ids[v] in seen)==(j<count),'count_witness_reconstruction')
    m.pay(2);m.need(total==len(witness),'count_witness_size')
    return m.work


def _solve_counts(graph,q,budget,*,k=None,numerator=None,denominator=None,mode='count_pruned'):
    k,num,den=_parameters(k,numerator,denominator)
    if mode not in MODES or type(budget) is not int or budget<0:raise ValueError('mode or budget')
    n=graph.size;t=q.size;escrow=sum(_charges(n,t,0,0))
    if escrow>budget:return CountSolve('budget_exhausted','initial_output_audit_escrow',None,(),0,0,0,0,0,0,0)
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
        m.pay(1+t);cl=list(caps)
        while True:
            m.pay(3+2*t);cap=size+sum(cl);target=bestsize+1
            if cap<target or cap<size:return None
            avail=[a+b for a,b in zip(x,cl)];threshold=minimum(target);selected=[];todo=sel
            while todo:
                m.pay(4,5);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
                d=x[i]-1+sum_mask(q.rows[i],avail)
                if d<threshold:return None
                localcap=d+k if k is not None else (d*den)//num+1
                cap=min(cap,localcap);miss=sum_mask(nonadj[i]&sel,x);selected.append((i,miss))
            if cap<target or cap<size:return None
            allowed=allowance(cap)
            for i,miss in selected:
                m.pay(2)
                if miss>allowed:return None
            changed=False
            for j,old in enumerate(cl):
                m.pay(2)
                if not old:continue
                m.pay(2,2)
                new=old
                if q.forbidden[j]&sel:new=0
                else:
                    d=old-1+sum_mask(q.rows[j],avail)
                    miss=sum_mask(nonadj[j]&sel,x)
                    if d<threshold or miss>allowed:new=0
                    else:
                        for i,di in selected:
                            m.pay(1,2)
                            if nonadj[j]&(1<<i):new=min(new,allowed-di)
                if new<old:
                    m.pay(2);cl[j]=new;reductions+=old-new;changed=True
            if not changed:
                m.pay(1+t);return tuple(cl)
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
    if not audit.ok:return CountSolve('refused','actual_witness_audit:'+audit.reason,None,(),solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,saturations)
    if audit.work!=A:raise AssertionError('actual witness audit charge mismatch')
    return CountSolve('verified','actual_hypothesis_counts',search,best,solver_work,reconstruction,count_audit+audit.work,nodes,seedsize,reductions,saturations)


def solve_verified_true_twins(graph,groups,*,budget:int,k=None,numerator=None,denominator=None,mode='count_pruned'):
    """Detached structural test seam, not HKB authority. Full row parity first."""
    if type(budget) is not int or budget<0:raise ValueError('budget')
    m=_Meter(budget,graph.size);q=None
    try:
        m.pay(1);m.need(type(groups) is tuple and len(groups)<=graph.size,'group_shape')
        m.pay(1+len(groups));q=_make_quotient(graph,groups,tuple(None for _ in groups),m)
        _verify_expansion(graph,q,m)
    except _Budget:return None,QuotientParity('budget_exhausted','partition_budget',m.work),None
    except _Refuse as e:return None,QuotientParity('refused',str(e),m.work),None
    parity=QuotientParity('verified','all_full_rows',m.work)
    result=_solve_counts(graph,q,budget-m.work,k=k,numerator=numerator,denominator=denominator,mode=mode)
    return q,parity,result


def qualified_relaxed_quotient(world,view,verification_budget,*,owner:str,total_budget:int,k=None,numerator=None,denominator=None,mode='count_pruned')->QuotientResult:
    from .extraction import verify_current_view
    return _qualified_relaxed_quotient(world,view,verification_budget,owner,total_budget,k,numerator,denominator,mode,verify_current_view)


def _qualified_relaxed_quotient(world,view,vb,owner,total_budget,k,numerator,denominator,mode,verify_current_view):
    _parameters(k,numerator,denominator)
    if mode not in MODES or type(total_budget) is not int or total_budget<0:raise ValueError('mode or budget')
    verified=None;graph_work=0;group_work=0;parity=None;q=None;solve=None
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason):
        return QuotientResult(owner,gen,scope,sv,mode,status,reason,verified,graph_work,group_work,parity,q if parity is not None and parity.ok else None,solve,total_budget)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    group_work=ENTRY;verified=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-ENTRY)),owner=owner)
    if not verified.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+verified.reason)
    remaining=total_budget-ENTRY-verified.work_units
    if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry_budget')
    rep,_=_from_verified_edges(world,view,owner,remaining);graph_work=rep.work
    if not rep.ok:return finish(rep.status,'graph:'+rep.reason)
    graph=rep.graph;remaining-=graph_work;m=_Meter(remaining,graph.size)
    try:
        _pin(world,owner,gen,scope,sv,m);groups,labels=_groups_from_view(graph,view,m);q=_make_quotient(graph,groups,labels,m);group_work=ENTRY+m.work
    except _Budget:
        group_work=ENTRY+m.work;return finish('budget_exhausted','group_construction_budget')
    except _Refuse as e:
        group_work=ENTRY+m.work;return finish('refused',str(e))
    remaining-=m.work;parity=_audit_actual_groups(world,view,owner,graph,q,remaining)
    if not parity.ok:return finish(parity.status,parity.reason)
    remaining-=parity.work
    if remaining<8:return finish('budget_exhausted','final_pin_reserve')
    solve=_solve_counts(graph,q,remaining-8,k=k,numerator=numerator,denominator=denominator,mode=mode)
    if solve.ok:
        final=_Meter(8,graph.size)
        try:_pin(world,owner,gen,scope,sv,final)
        except _Refuse as e:
            group_work+=final.work;solve=replace(solve,status='refused',reason=str(e),search=None,counts=())
            return finish('refused',str(e))
        group_work+=final.work
    return finish('verified' if solve.ok else solve.status,solve.reason)
