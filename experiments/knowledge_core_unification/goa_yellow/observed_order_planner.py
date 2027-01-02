"""Explicit caller-authorized finite width≤2 structural order planning.

Exact subset DP ≤64 states, separately verified fill/recurrence and
decomposition. Structural bound is not actual logical/CPU work or truth.
Optional independently qualified observed arc closure restricts local count
domains without removing any fully observed compatible assignment.
"""
from dataclasses import dataclass
from .observed_conjunctive import (PatternIntent,PatternCost,_current,_slots,_project,_independent_project,
    _search,_Meter,_Limit,_Invalid)
from .observed_treewidth import (TreewidthBudget,SeparatorMessage,_derive,_verify_decomposition,
    _bucket_count,_bag_replay)
from .observed_factorized import _selected,_independent_selected
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class PlannedTreewidthIntent:
    pattern:PatternIntent
    authorization:str
    criterion:str='declared_bound'
    include_tables:bool=False
    selected_assignments:tuple[tuple[str,...],...]=()
    expand_all:bool=False
    plan_only:bool=False
    def __post_init__(self):
        if type(self.pattern)is not PatternIntent or self.authorization!='any_width2_order' or self.criterion not in ('declared_bound','arc_bound') or not 2<=len(self.pattern.variables)<=6 or any(type(x)is not bool for x in (self.include_tables,self.expand_all,self.plan_only)) or type(self.selected_assignments)is not tuple or len(self.selected_assignments)>1024 or self.expand_all and self.selected_assignments or self.plan_only and (self.include_tables or self.expand_all or self.selected_assignments):
            raise ValueError('explicit finite order-choice authorization and count objective required')
        n=len(self.pattern.variables)
        if any(type(x)is not tuple or len(x)!=n or any(type(v)is not str or not v or len(v)>1024 for v in x) for x in self.selected_assignments) or len(set(self.selected_assignments))!=len(self.selected_assignments):
            raise ValueError('explicit bounded named assignments required')

@dataclass(frozen=True)
class OrderPlannerBudget:
    tree:TreewidthBudget=TreewidthBudget()
    max_states:int=64
    max_transitions:int=192
    def __post_init__(self):
        if type(self.tree)is not TreewidthBudget or type(self.max_states)is not int or not 0<=self.max_states<=64 or type(self.max_transitions)is not int or not 0<=self.max_transitions<=192:
            raise ValueError('explicit bounded subset planner limits required')

@dataclass(frozen=True)
class OrderState:
    mask:int
    remaining_structural_bound:int|None
    next_variable:str|None
    legal_next_count:int

@dataclass(frozen=True)
class OrderCertificate:
    method:str
    criterion:str
    feasible:bool
    order:tuple[str,...]
    structural_bound:int|None
    bag_assignment_bound:int|None
    message_cell_bound:int|None
    states:tuple[OrderState,...]
    transitions:int
    exact_minimum_bound_verified:bool

@dataclass(frozen=True)
class PlannedCountResult:
    owner:str
    generation:str
    context:str
    scope_version:str
    status:str
    reason:str
    plan:OrderCertificate|None
    effective_domains:tuple[tuple[str,tuple[str,...]],...]
    decomposition:tuple
    pattern_count:int|None
    tables:tuple
    selected:tuple
    expanded_patterns:tuple
    slots:tuple
    current_edges:tuple
    plan_independently_verified:bool
    arc_domains_independently_verified:bool
    count_independently_verified:bool
    tables_independently_verified:bool
    selection_independently_verified:bool
    expansion_independently_verified:bool
    current_pin_verified:bool
    planning_work:int
    planning_verification_work:int
    arc_work:int
    arc_verification_work:int
    message_cells:int
    cost:PatternCost
    global_fact_completeness:bool=False
    logical_proof:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _graph(i,names,m):
    pos={x:j for j,x in enumerate(names)};adj=[0]*len(names)
    m.pay('identity',len(names)+len(i.atoms))
    for a in i.atoms:
        x,y=pos[a.left],pos[a.right]
        if x!=y:adj[x]|=1<<y;adj[y]|=1<<x
    seen=1;front=1
    while front:
        m.pay('identity',4);bit=front&-front;front^=bit;friends=adj[bit.bit_length()-1]&~seen;seen|=friends;front|=friends
    if seen!=(1<<len(names))-1:raise _Invalid('disconnected_pattern_unsupported')
    return tuple(adj)

def _neighbors(adj,mask,x,m,k):
    """Remaining graph fill by original paths through eliminated subset."""
    full=(1<<len(adj))-1;remaining=full^mask;xb=1<<x
    m.pay(k,4);neighbors=adj[x]&remaining&~xb;front=adj[x]&mask;seen=front
    while front:
        m.pay(k,7);bit=front&-front;front^=bit;v=bit.bit_length()-1
        neighbors|=adj[v]&remaining&~xb
        new=adj[v]&mask&~seen;seen|=new;front|=new
    m.pay(k,len(adj));return tuple(j for j in range(len(adj)) if neighbors&(1<<j))

def _independent_fill(i,names,mask,m,k):
    """Separate exact clique-fill simulation, canonical eliminated subset order.
    Eliminating subset by any order has the same remaining adjacency.
    """
    pos={x:j for j,x in enumerate(names)};edges=set()
    m.pay(k,len(names)+len(i.atoms))
    for a in i.atoms:
        x,y=pos[a.left],pos[a.right]
        if x!=y:edges.add(tuple(sorted((x,y))))
    for x in range(len(names)):
        m.pay(k)
        if not mask&(1<<x):continue
        neigh=set();m.pay(k,len(edges))
        for a,b in edges:
            if a==x:neigh.add(b)
            elif b==x:neigh.add(a)
        m.pay(k,len(edges));edges={e for e in edges if x not in e}
        n=tuple(sorted(neigh));m.pay(k,len(n)*(1+len(n).bit_length())+len(n)*(len(n)-1)//2)
        for j,y in enumerate(n):
            for z in n[j+1:]:edges.add((y,z))
    remaining={x for x in range(len(names)) if not mask&(1<<x)}
    adj={x:set() for x in remaining};m.pay(k,len(remaining)+len(edges))
    for x,y in edges:adj[x].add(y);adj[y].add(x)
    m.pay(k,sum(len(v)*(1+len(v).bit_length()) for v in adj.values()))
    return {x:tuple(sorted(v)) for x,v in adj.items()}

def _bound(x,neighbors,sizes,m,k):
    m.pay(k,1+len(neighbors));sep=1
    for y in neighbors:sep*=sizes[y]
    bag=sizes[x]*sep
    return bag+sep,bag,sep

def _dp(i,names,adj,sizes,b,m,independent=False):
    n=len(names);full=(1<<n)-1;k='independent_join' if independent else 'join'
    if full+1>b.max_states:raise _Limit('planner_state_limit')
    table={};transitions=0
    for mask in range(full,-1,-1):
        m.pay(k);best=None;legal=0
        if mask==full:
            table[mask]=OrderState(mask,0,None,0);continue
        fill=_independent_fill(i,names,mask,m,k) if independent else None
        for x in range(n):
            if mask&(1<<x):continue
            if transitions>=b.max_transitions:raise _Limit('planner_transition_limit')
            transitions+=1;m.pay(k)
            neigh=fill[x] if independent else _neighbors(adj,mask,x,m,k)
            if len(neigh)>2:continue
            legal+=1;cost,_,_=_bound(x,neigh,sizes,m,k);tail=table[mask|(1<<x)].remaining_structural_bound
            if tail is None:continue
            candidate=(cost+tail,x);m.pay(k)
            if best is None or candidate<best:best=candidate
        table[mask]=OrderState(mask,best[0] if best is not None else None,names[best[1]] if best is not None else None,legal)
    m.pay(k,len(table))
    states=tuple(table[j] for j in range(full+1));return states,transitions

def _greedy(i,names,adj,sizes,b,m,method,independent=False):
    n=len(names);full=(1<<n)-1;k='independent_join' if independent else 'join';mask=0;rows=[];transitions=0
    while mask!=full:
        if len(rows)+2>b.max_states:raise _Limit('planner_state_limit')
        fill=_independent_fill(i,names,mask,m,k) if independent else None;best=None;legal=0
        for x in range(n):
            if mask&(1<<x):continue
            if transitions>=b.max_transitions:raise _Limit('planner_transition_limit')
            transitions+=1;m.pay(k);neigh=fill[x] if independent else _neighbors(adj,mask,x,m,k)
            if len(neigh)>2:continue
            legal+=1;cost,_,_=_bound(x,neigh,sizes,m,k);fill_weight=0
            if len(neigh)==2:
                a,z=neigh;existing=z in (fill[a] if independent else _neighbors(adj,mask,a,m,k));m.pay(k)
                if not existing:fill_weight=sizes[a]*sizes[z]
            candidate=(cost,fill_weight,len(neigh),x) if method=='min_bag' else (fill_weight,cost,len(neigh),x)
            if best is None or candidate<best[0]:best=(candidate,x,cost)
        if best is None:
            rows.append((mask,None,None,legal));return tuple(OrderState(s,None,y,l) for s,y,_,l in rows),transitions
        _,x,cost=best;rows.append((mask,names[x],cost,legal));mask|=1<<x
    rows.append((full,None,0,0));tail=0;out=[]
    for mask,x,cost,legal in reversed(rows):
        m.pay(k);tail+=cost;out.append(OrderState(mask,tail,x,legal))
    return tuple(sorted(out,key=lambda s:s.mask)),transitions

def _plan(i,names,adj,sizes,b,m,method,criterion,independent=False):
    states,transitions=(_dp(i,names,adj,sizes,b,m,independent) if method=='subset_dp' else
                        _greedy(i,names,adj,sizes,b,m,method,independent))
    k='independent_join' if independent else 'join';by={x.mask:x for x in states};m.pay(k,len(states));root=by[0]
    if root.remaining_structural_bound is None:
        return OrderCertificate(method,criterion,False,(),None,None,None,states,transitions,method=='subset_dp' and independent)
    pos={x:j for j,x in enumerate(names)};order=[];mask=0;full=(1<<len(names))-1;bag_sum=msg_sum=0
    while mask!=full:
        m.pay(k);state=by[mask];x=pos[state.next_variable]
        if mask&(1<<x):raise _Invalid('planner_repeated_variable')
        if independent:neigh=_independent_fill(i,names,mask,m,k)[x]
        else:neigh=_neighbors(adj,mask,x,m,k)
        if len(neigh)>2:raise _Invalid('planner_width_mismatch')
        _,bag,msg=_bound(x,neigh,sizes,m,k);bag_sum+=bag;msg_sum+=msg;order.append(names[x]);mask|=1<<x
    if bag_sum+msg_sum!=root.remaining_structural_bound:raise _Invalid('planner_bound_sum_mismatch')
    return OrderCertificate(method,criterion,True,tuple(order),root.remaining_structural_bound,bag_sum,msg_sum,states,transitions,method=='subset_dp' and independent)

def _arc_producer(i,rels,domains,m):
    current={x:set(v) for x,v in domains.items()};m.pay('semijoin',sum(map(len,current.values())))
    while True:
        m.pay('semijoin',sum(map(len,current.values())));next_={x:set(v) for x,v in current.items()}
        for a,pairs in zip(i.atoms,rels):
            L=current[a.left];R=current[a.right];ls=set();rs=set();m.pay('semijoin',len(pairs)+len(L)+len(R))
            for x,y in pairs:
                if x in L and y in R:ls.add(x);rs.add(y)
            next_[a.left].intersection_update(ls);next_[a.right].intersection_update(rs)
        m.pay('semijoin',sum(map(len,current.values())))
        if next_==current:return current
        current=next_

def _arc_independent(i,rels,domains,m):
    current={x:set(v) for x,v in domains.items()};m.pay('independent_projection',sum(map(len,current.values())))
    changed=True
    while changed:
        changed=False
        for a,pairs in reversed(tuple(zip(i.atoms,rels))):
            L=current[a.left];R=current[a.right];m.pay('independent_projection',len(pairs)+len(L)+len(R))
            allowed=[(x,y) for x,y in pairs if x in L and y in R]
            m.pay('independent_projection',2*len(allowed))
            ls={x for x,_ in allowed};rs={y for _,y in allowed}
            new_l=L&ls;new_r=R&rs
            if a.left==a.right:new_l=new_l&new_r;new_r=new_l
            if len(new_l)!=len(L) or len(new_r)!=len(R):changed=True
            current[a.left]=new_l;current[a.right]=new_r
    return current

def _restrict(i,rels,domains,m,k):
    out=[]
    for a,pairs in zip(i.atoms,rels):
        m.pay(k,len(pairs));out.append({(x,y):ids for (x,y),ids in pairs.items() if x in domains[a.left] and y in domains[a.right]})
    return tuple(out)

def read_planned_treewidth_count(binding,world,intent,*,budget,method='subset_dp',limits=OrderPlannerBudget()):
    if type(intent)is not PlannedTreewidthIntent or type(limits)is not OrderPlannerBudget or method not in ('subset_dp','min_bag','min_fill') or type(budget)is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit bounded authorized order planning required')
    i=intent.pattern;names=tuple(v.name for v in i.variables);m=_Meter(budget);reserve=False
    plan=None;domains=();bags=();count=None;tables=();selected=();expanded=();slots=();edges=();cells=0
    plan_ok=arc_ok=count_ok=tables_ok=selected_ok=expansion_ok=False
    planning=pverify=arc=averify=0
    def finish(status,reason):
        nonlocal reserve,plan_ok,arc_ok,count_ok,tables_ok,selected_ok,expansion_ok
        current=False
        if reserve:
            m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,world,i)
        if not current:
            if plan_ok:status,reason='refused','final_current_pin_mismatch'
            plan_ok=arc_ok=count_ok=tables_ok=selected_ok=expansion_ok=False
        return PlannedCountResult(i.owner,i.generation,i.context,i.scope_version,status,reason,plan if plan_ok else None,domains if plan_ok else (),
            bags if plan_ok else (),count if count_ok else None,tables if count_ok and tables_ok else (),selected if count_ok and selected_ok else (),
            expanded if count_ok and expansion_ok else (),slots if count_ok else (),edges if count_ok else (),
            plan_ok,arc_ok and plan_ok,count_ok,tables_ok,selected_ok,expansion_ok,current,planning,pverify,arc,averify,cells if count_ok else 0,PatternCost(**m.c))
    try:
        m.pay('identity',4)
        if not _current(binding,world,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        adj=_graph(i,names,m)
        m.pay('identity',sum(len(v.subjects)*(2+len(v.subjects).bit_length()) for v in i.variables))
        original={v.name:tuple(sorted(v.subjects)) for v in i.variables};original_sets={x:set(v) for x,v in original.items()}
        if len(intent.selected_assignments)>limits.tree.max_selected:raise _Limit('selected_limit')
        for assignment in intent.selected_assignments:
            m.pay('identity',len(names))
            if any(x not in original_sets[v] for x,v in zip(assignment,names)):raise _Invalid('selected_assignment_outside_declared_domain')
        views,variables,roles=_slots(binding,world,i,limits.tree.pattern,m)
        relations,slots,edges=_project(i,views,variables,roles,m)
        other,check_slots=_independent_project(i,views,variables,roles,m)
        m.pay('independent_projection',len(slots)+sum(map(len,relations))+sum(len(v.edges) for v in views))
        if relations!=other or slots!=check_slots or edges!=tuple(e for v in views for e in v.edges):
            raise _Invalid('independent_relation_projection_mismatch')
        pruned=relations;ref_pruned=other;effective=original
        if intent.criterion=='arc_bound':
            start=m.work
            try:
                feasible=_arc_producer(i,relations,original,m)
                pruned=_restrict(i,relations,feasible,m,'semijoin')
            finally:arc=m.work-start
            start=m.work
            try:
                ref_feasible=_arc_independent(i,other,original,m);ref_pruned=_restrict(i,other,ref_feasible,m,'independent_projection')
                m.pay('independent_projection',sum(map(len,feasible.values()))+sum(map(len,pruned)))
                if feasible!=ref_feasible or pruned!=ref_pruned:raise _Invalid('independent_arc_closure_mismatch')
            finally:averify=m.work-start
            m.pay('semijoin',sum(len(v)*(1+len(v).bit_length()) for v in feasible.values()))
            effective={x:tuple(sorted(v)) for x,v in feasible.items()};arc_ok=True
        m.pay('identity',len(names));domains=tuple((x,effective[x]) for x in names);sizes=tuple(len(effective[x]) for x in names)
        start=m.work
        try:issued=_plan(i,names,adj,sizes,limits,m,method,intent.criterion,False)
        finally:planning=m.work-start
        start=m.work
        try:
            verified=_plan(i,names,adj,sizes,limits,m,method,intent.criterion,True);m.pay('independent_join',len(verified.states)+len(verified.order))
            if (issued.feasible,issued.order,issued.structural_bound,issued.bag_assignment_bound,issued.message_cell_bound,issued.states,issued.transitions)!=(verified.feasible,verified.order,verified.structural_bound,verified.bag_assignment_bound,verified.message_cell_bound,verified.states,verified.transitions):
                raise _Invalid('independent_order_bound_recurrence_mismatch')
            if verified.feasible:
                bags=_derive(i,verified.order,m)
                if not _verify_decomposition(i,verified.order,bags,m):raise _Invalid('independent_planned_decomposition_mismatch')
        finally:pverify=m.work-start
        plan=verified;plan_ok=True
        if not plan.feasible:return finish('no_width2_order' if method=='subset_dp' else 'greedy_order_unavailable','structural_order_only_no_count')
        if intent.plan_only:return finish('complete_structural_plan','verified_structural_bound_not_measured_work')
        order=plan.order;count,producer,cells=_bucket_count(i,order,bags,pruned,effective,limits.tree,m)
        ref,check,ref_cells=_bag_replay(i,order,bags,ref_pruned,effective,limits.tree,m)
        m.pay('independent_join',1+len(bags)+sum(len(t)*(1+len(bag.separator)) for t,bag in zip(producer,bags)))
        if count!=ref or producer!=check or cells!=ref_cells or cells>plan.message_cell_bound:raise _Invalid('independent_planned_count_or_table_mismatch')
        if count>limits.tree.max_count:raise _Limit('count_limit')
        count_ok=True
        if intent.include_tables:
            if cells>limits.tree.max_output_cells:return finish('count_complete_tables_deferred','table_output_limit')
            out=[]
            for j,(bag,table) in enumerate(zip(bags,producer)):
                m.pay('witness',len(table)*(1+len(bag.separator)+len(table).bit_length()))
                entry=SeparatorMessage(j,bag.separator,tuple(sorted(table.items())))
                m.pay('witness',len(check[j])*(1+len(bag.separator)+len(check[j]).bit_length()))
                if entry.entries!=tuple(sorted(check[j].items())):raise _Invalid('independent_output_table_mismatch')
                out.append(entry)
            tables=tuple(out);tables_ok=True
        if intent.selected_assignments or intent.expand_all:
            m.pay('witness',2*len(slots));by={(s.atom,s.subject):s for s in slots};ref_by={(s.atom,s.subject):s for s in check_slots}
        if intent.selected_assignments:
            out=[]
            for t in intent.selected_assignments:
                p=_selected(i,t,relations,by,names,m,'witness')
                if p!=_independent_selected(i,t,other,ref_by,names,m):raise _Invalid('independent_selected_witness_mismatch')
                out.append(p)
            selected=tuple(out);selected_ok=True
        if intent.expand_all:
            if count>limits.tree.pattern.max_patterns:return finish('count_complete_expansion_deferred','pattern_output_limit')
            assignments=_search(i,relations,m,limits.tree.pattern,'hash_mrv');m.pay('witness',len(assignments))
            if len(assignments)!=count or len(set(assignments))!=count:raise _Invalid('expansion_cardinality_or_duplicate')
            out=[]
            for t in assignments:
                p=_selected(i,t,relations,by,names,m,'witness')
                if p!=_independent_selected(i,t,other,ref_by,names,m) or p.observed is None:raise _Invalid('independent_expanded_witness_mismatch')
                out.append(p.observed)
            m.pay('witness',len(out)*len(names)*(1+len(out).bit_length()));expanded=tuple(sorted(out,key=lambda p:p.subjects));expansion_ok=True
        return finish('complete_planned_observed_count','exact_finite_observed_compatibility_only')
    except _Limit as e:
        return finish('count_complete_other_output_deferred' if count_ok else 'plan_complete_count_deferred' if plan_ok else 'deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        plan_ok=arc_ok=count_ok=tables_ok=selected_ok=expansion_ok=False
        return finish('refused',str(e))
