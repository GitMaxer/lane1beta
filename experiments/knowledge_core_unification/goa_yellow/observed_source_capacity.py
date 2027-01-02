"""Exact maximum distinct *source-label* capacity of one observed pattern.

Kőnig certificate: injective actual row allocation and vertex cover of equal
size. Capacity is a conditional combinatorial diagnostic, not source
independence, completeness of HKB, proof, identity, or a proposed HKB write.
"""
from dataclasses import dataclass,replace
from collections import deque
from .observed_conjunctive import (PatternBudget,PatternCost,_Meter,_Limit,_Invalid,
    _current,_slots,_project,_independent_project)
from .observed_distinct_sources import (DistinctSourceIntent,SourceChoice,_choices,_independent_choices)
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class SourceVertexCover:
    atoms:tuple[int,...]
    source_groups:tuple[str,...]

@dataclass(frozen=True)
class SourceCapacityResult:
    request:DistinctSourceIntent
    method:str
    status:str
    reason:str
    matched:tuple[SourceChoice,...]
    cover:SourceVertexCover|None
    capacity:int|None
    shortage:int|None
    unmatched_atoms:tuple[int,...]
    slots:tuple
    current_edges:tuple
    qualified:bool
    current_pin_verified:bool
    capacity_independently_verified:bool
    cost:PatternCost
    global_fact_completeness:bool=False
    logical_proof:bool=False
    empirical_independence:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _kuhn(groups,m,free_first=False):
    n=len(groups);match={}
    def reach(a,seen):
        if free_first:
            for g in groups[a]:
                m.pay('join')
                if g not in match and g not in seen:
                    m.pay('join');match[g]=a;return True
        for g in groups[a]:
            m.pay('join')
            if g in seen:continue
            seen.add(g)
            if g not in match or reach(match[g],seen):
                m.pay('join');match[g]=a;return True
        return False
    m.pay('index',n*(1+n.bit_length()))
    for a in sorted(range(n),key=lambda j:(len(groups[j]),j)):reach(a,set())
    return match

def _hopcroft(groups,m):
    """Layered alternating paths from all unmatched atom occurrences."""
    n=len(groups);L={};R={};inf=n+1
    while True:
        m.pay('join',n);dist=[inf]*n;q=deque()
        for a in range(n):
            if a not in L:dist[a]=0;q.append(a)
        end=inf
        while q:
            a=q.popleft();m.pay('join')
            if dist[a]>=end:continue
            for g in groups[a]:
                m.pay('join')
                if g not in R:end=dist[a]+1
                else:
                    b=R[g]
                    if dist[b]==inf:dist[b]=dist[a]+1;q.append(b)
        if end==inf:return R
        def dfs(a):
            for g in groups[a]:
                m.pay('join')
                if (g not in R and dist[a]+1==end) or (g in R and dist[R[g]]==dist[a]+1 and dfs(R[g])):
                    m.pay('join',2);L[a]=g;R[g]=a;return True
            dist[a]=inf;return False
        progress=0
        for a in range(n):
            m.pay('join')
            if a not in L and dfs(a):progress+=1
        if not progress:raise _Invalid('nonprogressing_layered_matching')

def _dp(groups,m):
    """Independent exact source-by-source subset DP (≤256 atom masks)."""
    supports={}
    for a,g in enumerate(groups):
        for label in g:
            m.pay('index');supports[label]=supports.get(label,0)|(1<<a)
    # Persistent immutable parent chain per newly reachable mask; at most
    # 256 entries. Process each source only once using frozen prior masks.
    states={0:None}
    for g,mask in supports.items():
        m.pay('join',len(states))
        for prior in tuple(states):
            avail=mask&~prior
            while avail:
                m.pay('join');part=avail&-avail;avail^=part;new=prior|part
                if new not in states:
                    m.pay('join');states[new]=(prior,g,part.bit_length()-1)
        if (1<<len(groups))-1 in states:break
    m.pay('join',len(states));best=max(states,key=lambda x:(x.bit_count(),-x));out={}
    while best:
        m.pay('join');prior,g,a=states[best];out[g]=a;best=prior
    return out

def _cover(groups,R,m):
    n=len(groups);m.pay('index',len(R));L={a:g for g,a in R.items()}
    m.pay('join',n);left=set(a for a in range(n) if a not in L);right=set();pending=list(left)
    # Standard alternating reachability, skip matching edge from L to R.
    while pending:
        a=pending.pop();m.pay('join')
        for g in groups[a]:
            m.pay('join')
            if L.get(a)==g or g in right:continue
            right.add(g)
            if g not in R:raise _Invalid('augmenting_path_after_capacity')
            other=R[g]
            if other not in left:left.add(other);pending.append(other)
    cover_atoms=tuple(a for a in range(n) if a not in left);m.pay('join',n+len(right)*(1+len(right).bit_length()))
    return SourceVertexCover(cover_atoms,tuple(sorted(right)))

def _verify(support,choices,cover,m):
    n=len(support)
    if type(choices)is not tuple or len(choices)>n or type(cover)is not SourceVertexCover or type(cover.atoms)is not tuple or type(cover.source_groups)is not tuple or len(cover.atoms)+len(cover.source_groups)!=len(choices):
        raise _Invalid('bounded_equal_size_matching_cover_required')
    m.pay('witness',len(choices)+len(cover.atoms)+len(cover.source_groups))
    seen_a=set();seen_g=set();actual_groups=set()
    for c in choices:
        m.pay('witness')
        if type(c)is not SourceChoice or type(c.atom)is not int or not 0<=c.atom<n or c.atom in seen_a or c.source_group in seen_g or c.edge_id not in support[c.atom].get(c.source_group,()):raise _Invalid('unqualified_or_noninjective_matching')
        seen_a.add(c.atom);seen_g.add(c.source_group)
    if any(type(a)is not int or not 0<=a<n for a in cover.atoms) or len(set(cover.atoms))!=len(cover.atoms) or len(set(cover.source_groups))!=len(cover.source_groups):raise _Invalid('invalid_cover_vertices')
    A=set(cover.atoms);G=set(cover.source_groups)
    # Independent exact complete bipartite graph coverage.
    for a,neighborhood in enumerate(support):
        m.pay('witness',len(neighborhood)+1);actual_groups.update(neighborhood)
        if a not in A and any(g not in G for g in neighborhood):raise _Invalid('uncovered_current_source_edge')
    if not G<=actual_groups:raise _Invalid('foreign_cover_source_group')
    m.pay('witness',n)
    return tuple(a for a in range(n) if a not in seen_a)

def qualify_source_capacity(binding,w,request,*,budget,method='kuhn',limits=PatternBudget(),slot_intake='generic'):
    if type(slot_intake)is not str or slot_intake not in ('generic','compact_depth_one'):raise ValueError('explicit finite slot intake mode')
    if type(request)is not DistinctSourceIntent or type(limits)is not PatternBudget or type(method)is not str or method not in ('kuhn','kuhn_free_first','hopcroft_karp','subset_dp') or type(budget)is not int or not 0<=budget<=MAX_WORK:raise ValueError('explicit bounded observed capacity query required')
    i=request.pattern;m=_Meter(budget);reserve=False
    def finish(status,reason,choices=(),cover=None,unmatched=(),slots=(),edges=()):
        nonlocal reserve
        current=False
        if reserve:m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,w,i)
        if not current:
            status='deferred' if status=='deferred' else 'refused';choices=();cover=None;unmatched=();slots=();edges=()
        verified=current and status=='exact_source_label_capacity'
        qualified=verified or current and status=='unqualified_observed_pattern'
        if not qualified:choices=();cover=None;unmatched=();slots=();edges=()
        return SourceCapacityResult(request,method,status,reason,choices,cover,len(choices) if verified else None,len(unmatched) if verified else None,unmatched,slots,edges,qualified,current,verified,PatternCost(**m.c))
    try:
        m.pay('identity',4)
        if not _current(binding,w,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        m.pay('identity',sum(len(v.subjects) for v in i.variables))
        if any(w.entities.get(x)!=v.kind for v in i.variables for x in v.subjects):raise _Invalid('unknown_or_ill_typed_domain_member')
        if any(x not in v.subjects for v,x in zip(i.variables,request.subjects)):raise _Invalid('foreign_selected_subject')
        q=replace(i,variables=tuple(replace(v,subjects=(x,)) for v,x in zip(i.variables,request.subjects)))
        if slot_intake=='compact_depth_one':
            from .compact_observed_slots import _slots_compact
            views,variables,roles=_slots_compact(binding,w,q,limits,m)
        else:views,variables,roles=_slots(binding,w,q,limits,m)
        relations,slots,edges=_project(q,views,variables,roles,m)
        other,replay_slots=_independent_project(q,views,variables,roles,m)
        m.pay('independent_projection',len(slots)+sum(map(len,relations))+sum(len(v.edges) for v in views))
        if relations!=other or slots!=replay_slots or edges!=tuple(e for v in views for e in v.edges):raise _Invalid('independent_relation_projection_mismatch')
        if not all(relations):return finish('unqualified_observed_pattern','selected_atom_not_observed_compatible',slots=slots,edges=edges)
        groups=_choices(relations,edges,m);support=_independent_choices(other,views,m)
        m.pay('independent_index',sum(len(x) for x in support))
        if len(groups)!=len(support) or any(set(g)!=set(s) or any(fid not in s[k] for k,fid in g.items()) for g,s in zip(groups,support)):raise _Invalid('independent_group_inventory_mismatch')
        if method=='subset_dp':R=_dp(groups,m)
        elif method=='hopcroft_karp':R=_hopcroft(groups,m)
        else:R=_kuhn(groups,m,method=='kuhn_free_first')
        m.pay('witness',len(R)+len(groups));L={a:g for g,a in R.items()}
        choices=tuple(SourceChoice(a,L[a],groups[a][L[a]]) for a in range(len(groups)) if a in L)
        cover=_cover(groups,R,m);unmatched=_verify(support,choices,cover,m)
        return finish('exact_source_label_capacity','conditional_observed_label_matching_and_equal_cover_only',choices,cover,unmatched,slots,edges)
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
