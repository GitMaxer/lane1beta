"""Bounded read-only conjunctive observed-pattern enumeration.

Caller-declared finite typed domains; exact actual current HKB slots only.
A pattern is a conditional conjunction of observed row references, not a law,
deduction, unique identity, proof of global completeness or negative fact.
"""
from dataclasses import dataclass
from .extraction import (GraphRequest,ExtractionBudget,extract_view,verify_current_view,
                         matches_direct_view_request,_name)
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
from .law_catalog import MAX_WORK

class _Limit(Exception):pass
class _Invalid(Exception):pass

def _bounded_name(x):return _name(x) and len(x)<=1024

@dataclass(frozen=True)
class PatternVariable:
    name:str
    kind:str
    subjects:tuple[str,...]
    def __post_init__(self):
        if not _bounded_name(self.name) or not _bounded_name(self.kind) or type(self.subjects)is not tuple or not 1<=len(self.subjects)<=128 or any(not _bounded_name(x) for x in self.subjects) or len(set(self.subjects))!=len(self.subjects):
            raise ValueError('explicit finite named typed variable domain required')

@dataclass(frozen=True)
class PatternAtom:
    left:str
    role:str
    right:str
    source_group:str|None=None
    def __post_init__(self):
        if any(not _bounded_name(x) for x in (self.left,self.role,self.right)) or self.source_group is not None and not _bounded_name(self.source_group):
            raise ValueError('explicit directed typed atom required')

@dataclass(frozen=True)
class PatternIntent:
    owner:str
    generation:str
    context:str
    scope_version:str
    variables:tuple[PatternVariable,...]
    atoms:tuple[PatternAtom,...]
    strict_singleton:bool=False
    def __post_init__(self):
        if any(not _bounded_name(x) for x in (self.owner,self.generation,self.context,self.scope_version)) or type(self.strict_singleton)is not bool or type(self.variables)is not tuple or not 1<=len(self.variables)<=6 or any(type(v)is not PatternVariable for v in self.variables) or len({v.name for v in self.variables})!=len(self.variables) or type(self.atoms)is not tuple or not 1<=len(self.atoms)<=8 or any(type(a)is not PatternAtom for a in self.atoms) or len(set(self.atoms))!=len(self.atoms):
            raise ValueError('explicit current bounded conjunctive pattern required')
        names={v.name for v in self.variables}
        if {x for a in self.atoms for x in (a.left,a.right)}!=names:
            raise ValueError('all declared variables must occur in typed atoms')

@dataclass(frozen=True)
class PatternBudget:
    max_rows:int=8192
    max_rows_per_slot:int=256
    max_nodes:int=4096
    max_slots:int=1024
    max_patterns:int=4096
    def __post_init__(self):
        if any(type(x)is not int or x<0 for x in vars(self).values()) or self.max_rows>32768 or self.max_rows_per_slot>1024 or self.max_nodes>8192 or self.max_slots>2048 or self.max_patterns>16384:
            raise ValueError('bounded graph and output limits required')

@dataclass(frozen=True)
class PatternSlot:
    atom:int
    subject:str
    status:str
    all_edge_ids:tuple[str,...]
    eligible_edge_ids:tuple[str,...]
    observed_multivalued:bool

@dataclass(frozen=True)
class ObservedPattern:
    subjects:tuple[str,...]
    atom_edge_ids:tuple[tuple[str,...],...]
    set_valued_branch:bool

@dataclass(frozen=True)
class PatternCost:
    identity:int=0
    extraction:int=0
    verification:int=0
    projection:int=0
    index:int=0
    semijoin:int=0
    join:int=0
    independent_projection:int=0
    independent_index:int=0
    independent_join:int=0
    witness:int=0
    @property
    def work_units(self):return sum(vars(self).values())

class _Meter:
    def __init__(self,cap):self.cap=cap;self.c={k:0 for k in vars(PatternCost())};self.work=0
    def pay(self,k,n=1):
        if self.work+n>self.cap:raise _Limit('work_budget')
        self.work+=n;self.c[k]+=n
    @property
    def rem(self):return self.cap-self.work

@dataclass(frozen=True)
class PatternResult:
    owner:str
    generation:str
    context:str
    scope_version:str
    status:str
    reason:str
    method:str
    patterns:tuple[ObservedPattern,...]
    slots:tuple[PatternSlot,...]
    current_edges:tuple
    complete_observed_enumeration:bool
    current_pin_verified:bool
    unresolved_slot_count:int
    set_valued_slot_count:int
    cost:PatternCost
    # Pattern compatibility is always conditional on explicit finite domains.
    global_fact_completeness:bool=False
    logical_proof:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _current(binding,w,i):
    return (type(binding)is HKBReadBinding and binding.source_sha256==PINNED_CORE_SHA256 and
            type(w)is binding.map_type and _binding_current(binding) and w.version==i.generation and
            w.scope_versions.get(i.context)==i.scope_version)

def _slots(binding,w,i,b,m):
    # The pinned upstream Map currently accepts Fact/Role subclasses at
    # construction. Reject nonexact locally encountered HKB components before
    # overridden fields could masquerade as current canonical source/schema.
    # This is not a global index-integrity attestation for a malformed owner.
    core=binding.read_fn.__globals__;fact_type=core.get('Fact');role_type=core.get('Role')
    if type(fact_type) is not type or type(role_type) is not type:
        raise _Invalid('nonexact_HKB_component_types')
    m.pay('identity',len(i.variables)+len(i.atoms));variables={v.name:v for v in i.variables};roles={}
    for v in i.variables:
        m.pay('identity',len(v.subjects))
        if any(w.entities.get(x)!=v.kind for x in v.subjects):raise _Invalid('unknown_or_ill_typed_domain_member')
    requests={}
    for a in i.atoms:
        role=w.schema.get(a.role)
        if role is not None and type(role) is not role_type:
            raise _Invalid('nonexact_HKB_Role_type')
        if role is None or (role.domain,role.target)!=(variables[a.left].kind,variables[a.right].kind):
            raise _Invalid('unknown_or_ill_typed_atom')
        roles[a.role]=role;m.pay('identity',len(variables[a.left].subjects))
        requests.setdefault(a.role,{}).update((x,None) for x in variables[a.left].subjects)
    if sum(map(len,requests.values()))>b.max_slots:raise _Limit('slot_limit')
    views=[];remaining=b.max_rows;known_nodes=set()
    for role,subjects in requests.items():
        subjects=tuple(subjects);q=GraphRequest(i.owner,i.generation,i.context,(role,),subjects=subjects,expected_scope_version=i.scope_version)
        def shape(cap):
            return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=len(subjects),max_roles=1,
                                    max_role_checks=len(subjects),max_lookups=len(subjects),max_rows=remaining,
                                    max_edges=remaining,max_nodes=b.max_nodes)
        view=extract_view(w,q,shape(m.rem),owner=i.owner,expected_fact_type=fact_type);m.pay('extraction',view.cost.work_units)
        m.pay('projection',1+len(subjects))
        if not matches_direct_view_request(view,q,i.scope_version):raise _Invalid('requested_view_mismatch')
        if 'malformed_current_row_type' in view.reason.split('+'):raise _Invalid('nonexact_HKB_Fact_type')
        if not view.complete:raise _Limit('current_slot_view_incomplete:'+view.reason)
        v=verify_current_view(w,view,shape(m.rem),owner=i.owner,expected_fact_type=fact_type);m.pay('verification',v.work_units)
        if not v.ok:
            if v.reason.endswith('budget'):raise _Limit(v.reason)
            raise _Invalid('independent_slot:'+v.reason)
        m.pay('projection',len(view.slots)+len(view.edges)+len(subjects))
        if any(len(s.edge_ids)>b.max_rows_per_slot for s in view.slots):raise _Limit('row_per_slot_limit')
        known_nodes.update(subjects);known_nodes.update(e.object for e in view.edges)
        if len(known_nodes)>b.max_nodes:raise _Limit('node_limit')
        remaining-=len(view.edges);views.append(view)
    return tuple(views),variables,roles

def _project(i,views,variables,roles,m):
    slots={};edges={}
    for view in views:
        m.pay('projection',len(view.slots)+len(view.edges))
        slots.update(((s.subject,s.predicate),s) for s in view.slots)
        edges.update((e.id,e) for e in view.edges)
    relations=[];out=[]
    for j,a in enumerate(i.atoms):
        m.pay('projection',len(variables[a.right].subjects))
        allowed=set(variables[a.right].subjects);pairs={}
        for left in variables[a.left].subjects:
            m.pay('projection');s=slots[left,a.role];m.pay('projection',3*len(s.edge_ids))
            rows=tuple(edges[x] for x in s.edge_ids);values={e.object for e in rows};multi=not roles[a.role].functional and len(values)>1
            matching=tuple(e for e in rows if a.source_group is None or e.source==a.source_group)
            eligible=tuple(e for e in matching if e.object in allowed and (a.left!=a.right or e.object==left))
            if s.status=='conflict':status='functional_conflict';eligible=()
            elif s.status=='missing':status='open_world_missing';eligible=()
            elif i.strict_singleton and multi:status='ambiguous_nonfunctional_slot';eligible=()
            elif not matching:status='requested_source_absent'
            elif not eligible:status='observed_outside_declared_pair_domain'
            elif multi:status='observed_multi_branch'
            else:status='observed'
            for e in eligible:
                m.pay('projection');pairs.setdefault((left,e.object),[]).append(e.id)
            out.append(PatternSlot(j,left,status,s.edge_ids,tuple(e.id for e in eligible),multi))
        m.pay('projection',len(pairs));relations.append({key:tuple(ids) for key,ids in pairs.items()})
    return tuple(relations),tuple(out),tuple(edges.values())

def _independent_project(i,views,variables,roles,m):
    # Independent row grouping and classification, using only views already
    # exactly replayed against actual current HKB; not producer pair tables.
    raw={};closed={}
    for v in views:
        m.pay('independent_projection',len(v.edges)+len(v.slots))
        for s in v.slots:closed[s.subject,s.predicate]=s
        for e in v.edges:raw.setdefault((e.subject,e.predicate),[]).append(e)
    relations=[];out=[]
    for j,a in enumerate(i.atoms):
        right=set(variables[a.right].subjects);m.pay('independent_projection',len(right));pairs={}
        for left in variables[a.left].subjects:
            m.pay('independent_projection');s=closed[left,a.role];rows=raw.get((left,a.role),())
            m.pay('independent_projection',4*len(rows))
            ids=tuple(e.id for e in rows)
            if ids!=s.edge_ids:raise _Invalid('independent_slot_row_omission')
            values={e.object for e in rows};functional=roles[a.role].functional;multi=not functional and len(values)>1
            match=[];eligible=[]
            for e in rows:
                if a.source_group is None or e.source==a.source_group:
                    match.append(e)
                    if e.object in right and (a.left!=a.right or e.object==left):eligible.append(e)
            if functional and len(values)>1:status='functional_conflict';eligible=[]
            elif not rows:status='open_world_missing';eligible=[]
            elif multi and i.strict_singleton:status='ambiguous_nonfunctional_slot';eligible=[]
            elif not match:status='requested_source_absent'
            elif not eligible:status='observed_outside_declared_pair_domain'
            else:status='observed_multi_branch' if multi else 'observed'
            for e in eligible:
                m.pay('independent_projection');pairs.setdefault((left,e.object),[]).append(e.id)
            out.append(PatternSlot(j,left,status,ids,tuple(e.id for e in eligible),multi))
        m.pay('independent_projection',len(pairs));relations.append({k:tuple(v) for k,v in pairs.items()})
    return tuple(relations),tuple(out)

def _ordered_intersection(a,b):
    # Ordered set keys: scan the smaller side exactly as in the charged
    # hash intersection model; input order is deterministic by construction.
    if len(b)<len(a):a,b=b,a
    return {x:None for x in a if x in b}

def _semijoin(i,rels,m,*,ordered=False):
    domains={v.name:(dict.fromkeys(v.subjects) if ordered else set(v.subjects)) for v in i.variables};m.pay('semijoin',sum(map(len,domains.values())))
    changed=True
    while changed:
        changed=False
        for a,pairs in zip(i.atoms,rels):
            l,r=domains[a.left],domains[a.right];ls=set();rs=set()
            m.pay('semijoin',1+len(pairs))
            for x,y in pairs:
                if x in l and y in r:ls.add(x);rs.add(y)
            m.pay('semijoin',len(l)+len(r))
            if ordered:
                # Preserve request-domain order: ls/rs are unordered support
                # membership only. The existing len(l)+len(r) fee covers it.
                nl={x:None for x in l if x in ls};nr={x:None for x in r if x in rs}
            else:nl=l&ls;nr=r&rs
            if len(nl)<len(l):domains[a.left]=nl;changed=True
            if len(nr)<len(r):domains[a.right]=nr;changed=True
            if not nl or not nr:return domains,False
    return domains,True

def _index(i,rels,domains,m,sorted_lists,*,ordered=False):
    by=[]
    for a,pairs in zip(i.atoms,rels):
        lr={};rl={}
        m.pay('index',len(pairs))
        for x,y in pairs:
            if x in domains[a.left] and y in domains[a.right]:
                if ordered:lr.setdefault(x,{})[y]=None;rl.setdefault(y,{})[x]=None
                else:lr.setdefault(x,set()).add(y);rl.setdefault(y,set()).add(x)
        if sorted_lists:
            for d in (lr,rl):
                for key,vals in d.items():
                    m.pay('index',len(vals)*(1+len(vals).bit_length()));d[key]=tuple(sorted(vals))
        by.append((lr,rl))
    if sorted_lists:
        for x,v in domains.items():
            m.pay('index',len(v)*(1+len(v).bit_length()));domains[x]=tuple(sorted(v))
    return by

def _seek(xs,lo,target,m):
    # Gallop forward then binary lower bound, with charged comparisons.
    hi=lo+1;step=1
    while hi<len(xs):
        m.pay('join')
        if xs[hi]>=target:break
        lo=hi;step*=2;hi+=step
    hi=min(hi,len(xs)-1)
    lo+=1
    while lo<=hi:
        mid=(lo+hi)//2;m.pay('join')
        if xs[mid]<target:lo=mid+1
        else:hi=mid-1
    return lo

def _leapfrog(parts,m):
    if any(not p for p in parts):return ()
    if len(parts)==1:m.pay('join',len(parts[0]));return parts[0]
    pos=[0]*len(parts);out=[]
    while True:
        m.pay('join',len(parts));target=max(p[j] for p,j in zip(parts,pos));equal=True
        for k,p in enumerate(parts):
            m.pay('join')
            if p[pos[k]]<target:
                pos[k]=_seek(p,pos[k],target,m);equal=False
                if pos[k]>=len(p):return tuple(out)
                if p[pos[k]]>target:target=p[pos[k]]
        if equal:
            m.pay('join',len(parts));out.append(target)
            pos=[j+1 for j in pos]
            if any(j>=len(p) for p,j in zip(parts,pos)):return tuple(out)

def _hash_intersect(parts,m):
    m.pay('join',len(parts));small=min(parts,key=len);other=tuple(p for p in parts if p is not small)
    out=[]
    for x in small:
        m.pay('join');ok=True
        for p in other:
            m.pay('join')
            if x not in p:ok=False;break
        if ok:out.append(x)
    m.pay('join',len(out)*(1+len(out).bit_length()))
    return tuple(sorted(out))

def _search(i,rels,m,b,method):
    domains,possible=_semijoin(i,rels,m)
    if not possible:return ()
    if method in ('bitset','bitset_mrv','hash_mrv'):
        from .observed_conjunctive_bitset import search_bitset,search_hash_mrv
        if method=='hash_mrv':return search_hash_mrv(i,rels,m,b,domains)
        return search_bitset(i,rels,m,b,domains,exact_mrv=method=='bitset_mrv')
    sorted_lists=method=='leapfrog'
    idx=_index(i,rels,domains,m,sorted_lists)
    names=tuple(v.name for v in i.variables);inc={x:[] for x in names}
    m.pay('index',len(names)+len(i.atoms))
    for j,a in enumerate(i.atoms):
        if a.left!=a.right:
            inc[a.left].append((a.right,idx[j][1]));inc[a.right].append((a.left,idx[j][0]))
    assignment={};out=[];empty=() if sorted_lists else frozenset()
    def descend():
        if len(assignment)==len(names):
            m.pay('join',len(names));out.append(tuple(assignment[x] for x in names))
            if len(out)>b.max_patterns:raise _Limit('pattern_output_limit')
            return
        best=None
        for x in names:
            m.pay('join')
            if x in assignment:continue
            parts=[domains[x]]
            for neighbor,index in inc[x]:
                m.pay('join')
                if neighbor in assignment:parts.append(index.get(assignment[neighbor],empty))
            m.pay('join',len(parts));size=min(map(len,parts))
            candidate=(size,-len(parts),x,tuple(parts))
            if best is None or candidate[:3]<best[:3]:best=candidate
        _,_,x,parts=best
        for value in (_leapfrog(parts,m) if sorted_lists else _hash_intersect(parts,m)):
            m.pay('join');assignment[x]=value;descend();del assignment[x]
    descend();m.pay('join',len(out)*len(names)*(1+len(out).bit_length()))
    return tuple(sorted(out))

def _independent_search(i,rels,m,b):
    # Separate complete enumerator, fixed selectivity order and direct
    # pair-restriction intersection. No producer semijoin or trace trusted.
    names=tuple(v.name for v in i.variables);domains={v.name:set(v.subjects) for v in i.variables}
    m.pay('independent_index',sum(map(len,domains.values())));side={x:[] for x in names}
    for a,relation in zip(i.atoms,rels):
        lr={};rl={};m.pay('independent_index',len(relation))
        for x,y in relation:
            lr.setdefault(x,set()).add(y);rl.setdefault(y,set()).add(x)
        m.pay('independent_index',len(domains[a.left])+len(domains[a.right]))
        domains[a.left].intersection_update(lr);domains[a.right].intersection_update(rl)
        if a.left!=a.right:
            side[a.left].append((a.right,rl));side[a.right].append((a.left,lr))
    m.pay('independent_index',len(names)*(1+len(names).bit_length()))
    order=tuple(sorted(names,key=lambda x:(len(domains[x]),-len(side[x]),x)));assignment={};out=[]
    def visit(depth):
        if depth==len(order):
            m.pay('independent_join',len(names));out.append(tuple(assignment[x] for x in names))
            if len(out)>b.max_patterns:raise _Limit('independent_pattern_output_limit')
            return
        x=order[depth];restrictions=[domains[x]]
        for y,index in side[x]:
            m.pay('independent_join')
            if y in assignment:restrictions.append(index.get(assignment[y],frozenset()))
        m.pay('independent_join',len(restrictions))
        restrictions.sort(key=len);m.pay('independent_join',len(restrictions)*(1+len(restrictions).bit_length()))
        m.pay('independent_join',len(restrictions[0]));possible=set(restrictions[0])
        for r in restrictions[1:]:
            m.pay('independent_join',len(possible));possible.intersection_update(r)
            if not possible:break
        m.pay('independent_join',len(possible)*(1+len(possible).bit_length()))
        for v in sorted(possible):
            m.pay('independent_join');assignment[x]=v;visit(depth+1)
        assignment.pop(x,None)
    visit(0);m.pay('independent_join',len(out)*len(names)*(1+len(out).bit_length()))
    return tuple(sorted(out))

def read_observed_patterns(binding,world,intent,*,budget,method='hash',limits=PatternBudget()):
    if type(intent)is not PatternIntent or type(limits)is not PatternBudget or method not in ('hash','leapfrog','hash_mrv','bitset','bitset_mrv') or type(budget)is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit bounded observed pattern read required')
    i=intent;m=_Meter(budget);reserve=False
    def finish(status,reason,patterns=(),slots=(),edges=()):
        nonlocal reserve
        current=False
        if reserve:
            m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,world,i)
        if not current:
            status='deferred' if status=='deferred' else 'refused';patterns=();slots=();edges=()
        complete=current and status=='complete_observed_patterns'
        if not complete:patterns=();slots=();edges=()
        unresolved=sum(s.status not in ('observed','observed_multi_branch') for s in slots)
        return PatternResult(i.owner,i.generation,i.context,i.scope_version,status,reason,method,patterns,slots,edges,complete,current,unresolved,
                             sum(s.observed_multivalued for s in slots),PatternCost(**m.c))
    try:
        m.pay('identity',4)
        if not _current(binding,world,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        views,variables,roles=_slots(binding,world,i,limits,m)
        relations,slots,edges=_project(i,views,variables,roles,m)
        other,check_slots=_independent_project(i,views,variables,roles,m)
        m.pay('independent_projection',len(slots)+sum(map(len,relations))+sum(len(v.edges) for v in views))
        expected_edges=tuple(e for v in views for e in v.edges)
        if relations!=other or slots!=check_slots or edges!=expected_edges:raise _Invalid('independent_relation_projection_mismatch')
        assignments=_search(i,relations,m,limits,method)
        replay=_independent_search(i,other,m,limits)
        m.pay('independent_join',len(assignments)*len(i.variables))
        if assignments!=replay:raise _Invalid('independent_complete_pattern_mismatch')
        names=tuple(v.name for v in i.variables);by_slot={(s.atom,s.subject):s for s in slots};m.pay('witness',2*len(slots))
        out=[]
        for assignment in assignments:
            m.pay('witness',len(names)+len(i.atoms));values=dict(zip(names,assignment));refs=[];multi=False
            for j,a in enumerate(i.atoms):
                left=values[a.left];ids=relations[j][left,values[a.right]];m.pay('witness',len(ids))
                refs.append(ids);multi=multi or by_slot[j,left].observed_multivalued
            out.append(ObservedPattern(assignment,tuple(refs),multi))
        # Independent exact output witness materialization check against
        # independently reconstructed relation tables and slot qualifiers.
        m.pay('witness',len(check_slots)+len(out))
        qualified={(s.atom,s.subject):s for s in check_slots}
        position={x:j for j,x in enumerate(names)}
        for observed,assignment in zip(out,replay):
            m.pay('witness',len(names)+len(i.atoms));expected=[];multi=False
            for j,a in enumerate(i.atoms):
                left=assignment[position[a.left]];right=assignment[position[a.right]]
                ids=other[j][left,right];m.pay('witness',len(ids))
                expected.append(ids);multi=multi or qualified[j,left].observed_multivalued
            if observed!=ObservedPattern(assignment,tuple(expected),multi):raise _Invalid('independent_pattern_witness_mismatch')
        return finish('complete_observed_patterns','exact_finite_observed_compatibility_only',tuple(out),slots,edges)
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
