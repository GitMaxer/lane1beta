"""Exact distinct *labels* for one explicit finite observed assignment.

Bipartite atom-occurrence-to-current-source-group matching. This is not
empirical source independence, logical proof, identity, or a HKB write.
"""
from dataclasses import dataclass,replace
from itertools import combinations
from .observed_conjunctive import (PatternIntent,PatternBudget,PatternCost,_Meter,_Limit,_Invalid,
    _current,_slots,_project,_independent_project,_bounded_name)
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class DistinctSourceIntent:
    pattern:PatternIntent
    subjects:tuple[str,...]
    def __post_init__(self):
        if type(self.pattern)is not PatternIntent or type(self.subjects)is not tuple or len(self.subjects)!=len(self.pattern.variables) or any(not _bounded_name(x) for x in self.subjects):
            raise ValueError('explicit selected finite pattern tuple required')
        if any(x not in v.subjects for v,x in zip(self.pattern.variables,self.subjects)):
            raise ValueError('selected subject outside caller-declared domain')

@dataclass(frozen=True)
class SourceChoice:
    atom:int
    source_group:str
    edge_id:str

@dataclass(frozen=True)
class HallDeficit:
    atoms:tuple[int,...]
    source_groups:tuple[str,...]

@dataclass(frozen=True)
class DistinctSourceResult:
    request:DistinctSourceIntent
    method:str
    status:str
    reason:str
    choices:tuple[SourceChoice,...]
    deficit:HallDeficit|None
    slots:tuple
    current_edges:tuple
    qualified:bool
    current_pin_verified:bool
    cost:PatternCost
    global_fact_completeness:bool=False
    logical_proof:bool=False
    empirical_independence:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _choices(relations,edges,m):
    m.pay('index',len(edges))
    by={e.id:e for e in edges};out=[]
    for rel in relations:
        m.pay('index',len(rel));groups={}
        for ids in rel.values():
            for fid in ids:
                m.pay('index');e=by[fid];groups.setdefault(e.source,e.id)
        out.append(groups)
    return tuple(out)

def _independent_choices(relations,views,m):
    # Independently reconstruct group-to-exact-row sets, not representative ids.
    rows={}
    for v in views:
        m.pay('independent_index',len(v.edges));rows.update((e.id,e) for e in v.edges)
    out=[]
    for rel in relations:
        support={}
        m.pay('independent_index',len(rel))
        for ids in rel.values():
            for fid in ids:
                m.pay('independent_index');e=rows[fid];support.setdefault(e.source,set()).add(fid)
        out.append(support)
    return tuple(out)

def _augment(groups,m,free_first=False):
    """Kuhn augmenting paths; alternating reachability certifies Hall failure."""
    n=len(groups);match={}
    def visit(a,seen):
        if free_first:
            for g in groups[a]:
                m.pay('join')
                if g not in match and g not in seen:
                    m.pay('join');match[g]=a;return True
        for g in groups[a]:
            m.pay('join')
            if g in seen:continue
            seen.add(g)
            if g not in match or visit(match[g],seen):
                m.pay('join');match[g]=a;return True
        return False
    # Observable minimum-degree first prevents gratuitous augmentation.
    m.pay('index',n*(1+n.bit_length()))
    for a in sorted(range(n),key=lambda j:(len(groups[j]),j)):
        if not visit(a,set()):
            # Failed suffix need not be explored; the alternating reachable
            # set in the failed augmentation already supplies a Hall deficit.
            A={a};G=set();pending=[a]
            while pending:
                u=pending.pop();m.pay('join')
                for g in groups[u]:
                    m.pay('join');G.add(g)
                    if g in match and match[g] not in A:A.add(match[g]);pending.append(match[g])
            m.pay('join',len(A)*(1+len(A).bit_length())+len(G)*(1+len(G).bit_length()))
            return (),HallDeficit(tuple(sorted(A)),tuple(sorted(G)))
    m.pay('join',len(match));selected={a:g for g,a in match.items()}
    m.pay('witness',n);return tuple(SourceChoice(a,selected[a],groups[a][selected[a]]) for a in range(n)),None

def _hall_search(groups,m):
    """Exact independent subset enumeration; strongest small-mask Hall control."""
    n=len(groups)
    # Small subsets first, exact source union, early successful deficit.
    for size in range(1,n+1):
        for names in combinations(range(n),size):
            m.pay('join',1+size)
            union=set()
            for a in names:m.pay('join',len(groups[a]));union.update(groups[a])
            if len(union)<size:
                m.pay('join',len(union)*(1+len(union).bit_length()))
                return HallDeficit(names,tuple(sorted(union)))
    return None

def _stream(groups,m):
    n=len(groups)
    def dfs(remaining,used):
        if not remaining:return {}
        best=None;eligible=None
        for a in remaining:
            m.pay('join',1+len(groups[a]));available=tuple(g for g in groups[a] if g not in used)
            if not available:return None
            if best is None or len(available)<len(eligible):best,eligible=a,available
        for g in eligible:
            m.pay('join',1+len(remaining)+len(used));out=dfs(tuple(a for a in remaining if a!=best),used|{g})
            if out is not None:out[best]=g;return out
        return None
    result=dfs(tuple(range(n)),set())
    if result is None:return (),_hall_search(groups,m)
    m.pay('witness',n);return tuple(SourceChoice(a,result[a],groups[a][result[a]]) for a in range(n)),None

def _verify_certificate(support,choice,deficit,m):
    n=len(support)
    if type(choice)is not tuple or len(choice)>n:raise _Invalid('matching_shape')
    if deficit is None:
        m.pay('witness',len(choice))
        if len(choice)!=n or any(type(c)is not SourceChoice for c in choice):raise _Invalid('matching_shape')
        if tuple(c.atom for c in choice)!=tuple(range(n)) or len({c.source_group for c in choice})!=n:raise _Invalid('non_distinct_or_missing_atom')
        for c in choice:
            m.pay('witness')
            if c.edge_id not in support[c.atom].get(c.source_group,()):raise _Invalid('foreign_source_row')
        return
    if choice or type(deficit)is not HallDeficit or type(deficit.atoms)is not tuple or type(deficit.source_groups)is not tuple or not 1<=len(deficit.atoms)<=n or len(deficit.source_groups)>=len(deficit.atoms) or any(type(a)is not int or not 0<=a<n for a in deficit.atoms):raise _Invalid('deficit_shape')
    m.pay('witness',len(deficit.atoms))
    if len(set(deficit.atoms))!=len(deficit.atoms):raise _Invalid('duplicate_deficit_atom')
    # Exact independent full neighborhood, not supplied subset of groups.
    union=set()
    for a in deficit.atoms:
        m.pay('witness',len(support[a]));union.update(support[a])
    m.pay('witness',len(union)+len(deficit.source_groups))
    if len(union)>=len(deficit.atoms) or len(union)!=len(deficit.source_groups) or union!=set(deficit.source_groups):raise _Invalid('invalid_hall_neighborhood')

def qualify_distinct_sources(binding,w,request,*,budget,method='augment',limits=PatternBudget(),slot_intake='generic'):
    if type(slot_intake)is not str or slot_intake not in ('generic','compact_depth_one'):raise ValueError('explicit finite slot intake mode')
    if type(request)is not DistinctSourceIntent or type(limits)is not PatternBudget or type(method)is not str or method not in ('augment','augment_free_first','stream','hall_then_augment') or type(budget)is not int or not 0<=budget<=MAX_WORK:raise ValueError('explicit current selected distinct source query required')
    i=request.pattern;m=_Meter(budget);reserve=False
    def finish(status,reason,choices=(),deficit=None,slots=(),edges=()):
        nonlocal reserve
        current=False
        if reserve:m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,w,i)
        if not current:
            status='deferred' if status=='deferred' else 'refused';choices=();deficit=None;slots=();edges=()
        qualified=current and status in ('distinct_labels','insufficient_distinct_labels','unqualified_observed_pattern')
        if not qualified:choices=();deficit=None;slots=();edges=()
        return DistinctSourceResult(request,method,status,reason,choices,deficit,slots,edges,qualified,current,PatternCost(**m.c))
    try:
        m.pay('identity',4)
        if not _current(binding,w,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        m.pay('identity',sum(len(v.subjects) for v in i.variables))
        if any(w.entities.get(x)!=v.kind for v in i.variables for x in v.subjects):raise _Invalid('unknown_or_ill_typed_domain_member')
        if any(x not in v.subjects for x,v in zip(request.subjects,i.variables)):raise _Invalid('foreign_selected_subject')
        # Only selected slots, not the complete unselected domain inventory.
        q=replace(i,variables=tuple(replace(v,subjects=(x,)) for v,x in zip(i.variables,request.subjects)))
        if slot_intake=='compact_depth_one':
            from .compact_observed_slots import _slots_compact
            views,variables,roles=_slots_compact(binding,w,q,limits,m)
        else:views,variables,roles=_slots(binding,w,q,limits,m)
        relations,slots,edges=_project(q,views,variables,roles,m)
        other,check_slots=_independent_project(q,views,variables,roles,m)
        m.pay('independent_projection',len(slots)+sum(map(len,relations))+sum(len(v.edges) for v in views))
        if relations!=other or slots!=check_slots or edges!=tuple(e for v in views for e in v.edges):raise _Invalid('independent_relation_projection_mismatch')
        if not all(relations):return finish('unqualified_observed_pattern','selected_atom_not_observed_compatible',slots=slots,edges=edges)
        groups=_choices(relations,edges,m);support=_independent_choices(other,views,m)
        m.pay('independent_index',sum(len(s) for s in support))
        if len(groups)!=len(support) or any(set(g)!=set(s) or any(fid not in s[k] for k,fid in g.items()) for g,s in zip(groups,support)):raise _Invalid('independent_group_inventory_mismatch')
        if method=='stream':choice,deficit=_stream(groups,m)
        elif method=='augment_free_first':choice,deficit=_augment(groups,m,True)
        elif method=='hall_then_augment':
            deficit=_hall_search(groups,m)
            choice=() if deficit else _augment(groups,m)[0]
        else:choice,deficit=_augment(groups,m)
        _verify_certificate(support,choice,deficit,m)
        return finish('insufficient_distinct_labels' if deficit else 'distinct_labels','exact_observed_label_matching_only',choice,deficit,slots,edges)
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
