"""Exact allowed source-label edges and essential occurrences in max matching.

One selected finite observed pattern; current actual HKB row provenance.
Each allowed edge is feasible in some maximum allocation, not necessarily
together with other allowed edges. Neither empirical independence nor truth.
"""
from dataclasses import dataclass
from .observed_conjunctive import PatternBudget,PatternCost,_Meter,_Limit,_Invalid,_current
from .observed_distinct_sources import DistinctSourceIntent
from .observed_source_capacity import qualify_source_capacity,SourceCapacityResult,_kuhn
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class AllowedSource:
    source_group:str
    edge_ids:tuple[str,...]

@dataclass(frozen=True)
class OccurrenceStability:
    atom:int
    essential:bool  # matched in every maximum source-label allocation
    allowed:tuple[AllowedSource,...]

@dataclass(frozen=True)
class SourceStabilityResult:
    request:DistinctSourceIntent
    method:str
    status:str
    reason:str
    allocation:SourceCapacityResult|None
    occurrences:tuple[OccurrenceStability,...]
    qualified:bool
    current_pin_verified:bool
    stability_independently_verified:bool
    cost:PatternCost
    global_fact_completeness:bool=False
    logical_proof:bool=False
    empirical_independence:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    jointly_feasible_allowed_edges:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _support(q,base,m):
    i=q.pattern;values={v.name:x for v,x in zip(i.variables,q.subjects)}
    m.pay('index',len(values)+len(base.current_edges)+len(base.slots))
    by={e.id:e for e in base.current_edges};table=[]
    if len(base.slots)!=len(i.atoms):raise _Invalid('incomplete_selected_occurrence_slots')
    for j,(a,s) in enumerate(zip(i.atoms,base.slots)):
        m.pay('index',len(s.eligible_edge_ids)+1)
        if s.atom!=j or s.subject!=values[a.left] or s.status not in ('observed','observed_multi_branch'):raise _Invalid('nonqualified_occurrence')
        support={}
        for fid in s.eligible_edge_ids:
            e=by[fid]
            if (e.subject,e.predicate,e.object)!=(values[a.left],a.role,values[a.right]) or a.source_group is not None and e.source!=a.source_group:raise _Invalid('foreign_eligible_source_edge')
            support.setdefault(e.source,[]).append(fid)
        table.append({g:tuple(ids) for g,ids in support.items()})
    return tuple(table)

def _independent_support(q,base,m):
    i=q.pattern;position={v.name:j for j,v in enumerate(i.variables)};raw={}
    m.pay('independent_index',len(position)+len(base.current_edges)+len(base.slots))
    for e in base.current_edges:raw.setdefault((e.subject,e.predicate),[]).append(e)
    table=[]
    for j,a in enumerate(i.atoms):
        x,y=q.subjects[position[a.left]],q.subjects[position[a.right]];edges=raw.get((x,a.role),())
        m.pay('independent_index',len(edges)+1);s=base.slots[j]
        if tuple(e.id for e in edges)!=s.all_edge_ids or not edges:raise _Invalid('independent_occurrence_slot_mismatch')
        vals={e.object for e in edges}
        if (edges[0].functional or i.strict_singleton) and len(vals)>1:raise _Invalid('unqualified_conflicting_occurrence')
        groups={}
        for e in edges:
            if e.object==y and (a.source_group is None or e.source==a.source_group):groups.setdefault(e.source,[]).append(e.id)
        table.append({g:tuple(z) for g,z in groups.items()})
    return tuple(table)

def _walk(adj,seeds,m,unit='join'):
    m.pay(unit,len(seeds));reached=set(seeds);pending=list(reached)
    while pending:
        v=pending.pop();m.pay(unit,1+len(adj[v]))
        for u in adj[v]:
            if u not in reached:reached.add(u);pending.append(u)
    return reached

def _alternating(groups,base,m):
    # Contract matched right vertices into their matched left endpoint;
    # transitions to unmatched labels become terminal markers.  ≤8 left nodes.
    n=len(groups);L={c.atom:c.source_group for c in base.matched};R={g:a for a,g in L.items()}
    f=[set() for _ in range(n)];rev=[set() for _ in range(n)];free_right_start=set()
    m.pay('index',n+len(L)+len(R))
    for a,gset in enumerate(groups):
        for g in gset:
            m.pay('index')
            if L.get(a)==g:continue
            if g in R:
                b=R[g];f[a].add(b);rev[b].add(a)
            else:free_right_start.add(a)
    m.pay('join',n);from_free=_walk(f,tuple(a for a in range(n) if a not in L),m)
    to_free=_walk(rev,free_right_start,m)
    # Kosaraju SCCs in the contracted alternating graph.
    seen=set();order=[]
    def visit(a):
        if a in seen:return
        seen.add(a);m.pay('join',1+len(f[a]))
        for b in f[a]:visit(b)
        order.append(a)
    for a in range(n):visit(a)
    component={}
    def assign(a,c):
        if a in component:return
        component[a]=c;m.pay('join',1+len(rev[a]))
        for b in rev[a]:assign(b,c)
    for a in reversed(order):assign(a,a)
    out=[]
    for a,gset in enumerate(groups):
        allowed=set()
        for g in gset:
            m.pay('join')
            if L.get(a)==g or a in from_free or g not in R or R[g] in to_free or component[a]==component[R[g]]:allowed.add(g)
        out.append((a not in from_free,allowed))
    return tuple(out)

def _forced(groups,base,m,classes=False):
    # Force one edge then solve exact residual allocation; remove one atom
    # to determine essentiality. Optional identical-label incidence classes:
    # labels with equal complete neighborhoods are interchangeable only for
    # matching feasibility, not row/source provenance.
    n=len(groups);C=base.capacity;inventory={}
    if classes:
        for a,gset in enumerate(groups):
            for g in gset:m.pay('index');inventory[g]=inventory.get(g,0)|(1<<a)
    # _kuhn only uses keys; preserve exact each group's/row's identity output.
    results=[]
    for a,gset in enumerate(groups):
        m.pay('join',n)
        removed=tuple({} if j==a else gset2 for j,gset2 in enumerate(groups))
        essential=len(_kuhn(removed,m))<C;allowed=set();cache={}
        for g in gset:
            m.pay('join');key=inventory[g] if classes else g
            if key not in cache:
                residual=[]
                for j,other in enumerate(removed):
                    m.pay('index',1+len(other));residual.append({h:z for h,z in other.items() if h!=g})
                cache[key]=1+len(_kuhn(tuple(residual),m))==C
            if cache[key]:allowed.add(g)
        results.append((essential,allowed))
    return tuple(results)

def _independent_replay(groups,base,m):
    # Uncontracted directed bipartite graph, separately reconstructed from
    # all selected current slot rows. No producer SCC, forced cache or key
    # equivalence is used. Compute path membership directly.
    n=len(groups);L={c.atom:c.source_group for c in base.matched};R={g:a for a,g in L.items()}
    F={};B={}
    m.pay('independent_index',n+len(L)+len(R))
    for a,gset in enumerate(groups):
        u=(0,a);F.setdefault(u,[]);B.setdefault(u,[])
        for g in gset:
            m.pay('independent_index');v=(1,g);F.setdefault(v,[]);B.setdefault(v,[])
            src,dst=(v,u) if L.get(a)==g else (u,v)
            F[src].append(dst);B[dst].append(src)
    m.pay('independent_index',len(F))
    m.pay('independent_index',n);free_left=tuple((0,a) for a in range(n) if a not in L)
    free_right=tuple(v for v in F if v[0]==1 and v[1] not in R)
    from_free=_walk(F,free_left,m,'independent_join');to_free=_walk(B,free_right,m,'independent_join')
    out=[]
    for a,gset in enumerate(groups):
        u=(0,a);ancestors=None;allowed=set()
        for g in gset:
            m.pay('independent_join');v=(1,g)
            if L.get(a)==g or u in from_free or v in to_free:allowed.add(g)
            else:
                if ancestors is None:ancestors=_walk(B,(u,),m,'independent_join')
                if v in ancestors:allowed.add(g)
        out.append((u not in from_free,allowed))
    return tuple(out)

def qualify_source_stability(binding,w,request,*,budget,method='alternating',limits=PatternBudget(),slot_intake='generic'):
    if type(slot_intake)is not str or slot_intake not in ('generic','compact_depth_one'):raise ValueError('explicit finite slot intake mode')
    if type(request)is not DistinctSourceIntent or type(limits)is not PatternBudget or type(method)is not str or method not in ('alternating','forced','forced_classes') or type(budget)is not int or not 0<=budget<=MAX_WORK:raise ValueError('explicit bounded observed allocation stability query required')
    i=request.pattern;m=_Meter(budget);reserve=False
    def finish(status,reason,base=None,occurrences=()):
        nonlocal reserve
        current=False
        if reserve:m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,w,i)
        if not current:
            status='deferred' if status=='deferred' else 'refused';base=None;occurrences=()
        verified=current and status=='exact_source_allocation_stability'
        qualified=verified or current and status=='unqualified_observed_pattern'
        if not qualified:base=None;occurrences=()
        return SourceStabilityResult(request,method,status,reason,base,occurrences,qualified,current,verified,PatternCost(**m.c))
    try:
        m.pay('identity',4)
        if not _current(binding,w,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        base=qualify_source_capacity(binding,w,request,budget=m.rem,method='kuhn',limits=limits,slot_intake=slot_intake) if slot_intake!='generic' else qualify_source_capacity(binding,w,request,budget=m.rem,method='kuhn',limits=limits)
        for k,v in vars(base.cost).items():m.pay(k,v)
        if type(base)is not SourceCapacityResult or base.request!=request or not base.current_pin_verified:
            return finish('deferred' if base.status=='deferred' else 'refused','unqualified_current_capacity')
        if base.status=='unqualified_observed_pattern':return finish(base.status,base.reason,base)
        if not base.capacity_independently_verified:return finish(base.status,base.reason)
        groups=_support(request,base,m);other=_independent_support(request,base,m)
        m.pay('independent_index',sum(len(g) for g in other)+sum(len(ids) for g in other for ids in g.values()))
        if groups!=other:raise _Invalid('independent_complete_group_rows_mismatch')
        result=_alternating(groups,base,m) if method=='alternating' else _forced(groups,base,m,method=='forced_classes')
        replay=_independent_replay(other,base,m)
        m.pay('independent_join',len(replay)+sum(len(g) for _,g in replay))
        if result!=replay:raise _Invalid('independent_allowed_edge_or_essential_mismatch')
        out=[]
        for a,(essential,allowed) in enumerate(result):
            m.pay('witness',len(allowed)*(1+len(allowed).bit_length()))
            refs=[]
            for g in sorted(allowed):
                ids=groups[a][g];m.pay('witness',1+len(ids));refs.append(AllowedSource(g,ids))
                m.pay('witness',len(ids))
                if ids!=other[a][g]:raise _Invalid('independent_allowed_source_rows_mismatch')
            out.append(OccurrenceStability(a,essential,tuple(refs)))
        return finish('exact_source_allocation_stability','individually_feasible_edges_and_essential_occurrences_only',base,tuple(out))
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
