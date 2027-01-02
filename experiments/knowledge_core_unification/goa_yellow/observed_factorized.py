"""Explicit exact count/factor blocks of finite observed compatibility.

Separate caller objective from explicit all-assignments. A block conditions
on an explicit separator covering every edge; free choices are independent
given that separator. Actual typed HKB closure and exact independent pair
projection remain authoritative. No HKB truth, proof, identity or write.
"""
from dataclasses import dataclass
from itertools import product
from .observed_conjunctive import (PatternIntent,PatternBudget,PatternCost,ObservedPattern,
    _current,_slots,_project,_independent_project,_ordered_intersection,_semijoin,_index,_Meter,_Limit,_Invalid)
from .law_catalog import MAX_WORK

def _shape(i,separator):
    names=tuple(v.name for v in i.variables)
    if len(names) not in (3,4) or type(separator)is not tuple or not 1<=len(separator)<=2 or any(type(x)is not str or len(x)>1024 for x in separator) or len(set(separator))!=len(separator) or any(x not in names for x in separator):
        raise ValueError('explicit bounded path/cycle separator required')
    free=tuple(x for x in names if x not in separator)
    pairs=set();adj={x:set() for x in names}
    for a in i.atoms:
        edge=frozenset((a.left,a.right))
        if len(edge)!=2 or edge in pairs or a.left in free and a.right in free:
            raise ValueError('simple path/cycle and separator covering every edge required')
        pairs.add(edge);adj[a.left].add(a.right);adj[a.right].add(a.left)
    seen={names[0]};front=[names[0]]
    while front:
        x=front.pop()
        for y in adj[x]-seen:seen.add(y);front.append(y)
    if len(seen)!=len(names) or len(pairs) not in (len(names)-1,len(names)) or any(not 1<=len(v)<=2 for v in adj.values()):
        raise ValueError('simple connected path/triangle/square required')
    return names,free

@dataclass(frozen=True)
class FactorizedIntent:
    pattern:PatternIntent
    separator:tuple[str,...]
    include_blocks:bool=False
    selected_assignments:tuple[tuple[str,...],...]=()
    expand_all:bool=False
    def __post_init__(self):
        if type(self.pattern)is not PatternIntent or type(self.include_blocks)is not bool or type(self.expand_all)is not bool or self.expand_all and not self.include_blocks or type(self.selected_assignments)is not tuple or len(self.selected_assignments)>1024 or self.expand_all and self.selected_assignments:
            raise ValueError('explicit count, optional complete blocks or bounded selected/all expansion required')
        names,_=_shape(self.pattern,self.separator)
        if any(type(x)is not tuple or len(x)!=len(names) or any(type(v)is not str or not v or len(v)>1024 for v in x) for x in self.selected_assignments) or len(set(self.selected_assignments))!=len(self.selected_assignments):
            raise ValueError('explicit distinct named assignment tuples required')

@dataclass(frozen=True)
class FactorizedBudget:
    pattern:PatternBudget=PatternBudget(max_rows=32768,max_patterns=8192)
    max_count:int=2**63-1
    max_blocks:int=16384
    max_choice_entries:int=1048576
    max_selected:int=1024
    def __post_init__(self):
        if type(self.pattern)is not PatternBudget or any(type(x)is not int or x<0 for x in (self.max_count,self.max_blocks,self.max_choice_entries,self.max_selected)) or self.max_count>2**63-1 or self.max_blocks>16384 or self.max_choice_entries>1048576 or self.max_selected>1024:
            raise ValueError('explicit bounded count/block/expansion limits required')

@dataclass(frozen=True)
class FactorBlock:
    separator_values:tuple[str,...]
    free_choices:tuple[tuple[str,...],...]

@dataclass(frozen=True)
class AtomIssue:
    atom:int
    left:str
    right:str
    status:str

@dataclass(frozen=True)
class SelectedPattern:
    subjects:tuple[str,...]
    status:str
    observed:ObservedPattern|None
    unresolved_atoms:tuple[AtomIssue,...]

@dataclass(frozen=True)
class FactorizedResult:
    owner:str
    generation:str
    context:str
    scope_version:str
    status:str
    reason:str
    method:str
    separator:tuple[str,...]
    free_variables:tuple[str,...]
    pattern_count:int|None
    blocks:tuple[FactorBlock,...]
    selected:tuple[SelectedPattern,...]
    expanded_patterns:tuple[ObservedPattern,...]
    slots:tuple
    current_edges:tuple
    count_independently_verified:bool
    blocks_independently_verified:bool
    selection_independently_verified:bool
    expansion_independently_verified:bool
    current_pin_verified:bool
    cost:PatternCost
    global_fact_completeness:bool=False
    logical_proof:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    verification_mode:str='full_cartesian'
    verified_separator_keys:int=0
    separator_universe:int=0
    @property
    def work_units(self):return self.cost.work_units

def _build(i,sep,free,rels,m,category):
    inc={x:[] for x in free};direct=None
    for j,(a,pairs) in enumerate(zip(i.atoms,rels)):
        m.pay(category)
        if a.left in sep and a.right in sep:
            if direct is not None:raise _Invalid('multiple_separator_edges_unsupported')
            direct=(a,pairs);continue
        side=a.left if a.left in sep else a.right
        f=a.right if a.left in sep else a.left
        lr={};rl={}
        m.pay(category,len(pairs))
        for x,y in pairs:
            s,v=(x,y) if a.left==side else (y,x)
            lr.setdefault(s,set()).add(v);rl.setdefault(v,set()).add(s)
        inc[f].append((side,lr,rl))
    return inc,direct

def _separator_keys(i,sep,free,inc,direct,domains,m,adaptive):
    if direct is not None:
        a,pairs=direct;m.pay('join',len(pairs)*(1+len(pairs).bit_length()))
        return tuple(sorted((x,y) if (a.left,a.right)==sep else (y,x) for x,y in pairs))
    if adaptive and len(sep)==2:
        cart=len(domains[sep[0]])*len(domains[sep[1]]);best=None
        for f in free:
            sides={s:rev for s,_,rev in inc[f]}
            if set(sides)!=set(sep):continue
            estimate=0;m.pay('join',len(domains[f]))
            for value in domains[f]:
                estimate+=len(sides[sep[0]].get(value,()))*len(sides[sep[1]].get(value,()))
            fee=estimate*(2+estimate.bit_length())
            if fee<cart and (best is None or fee<best[0]):best=(fee,sides,f)
        if best:
            _,sides,f=best;keys=set()
            for v in domains[f]:
                a=sides[sep[0]].get(v,());b=sides[sep[1]].get(v,())
                m.pay('join',1+len(a)*len(b))
                keys.update(product(a,b))
            m.pay('join',len(keys)*(1+len(keys).bit_length()));return tuple(sorted(keys))
    return product(*(domains[x] for x in sep))

def _bounded_count(total,n,b):
    if total+n>b.max_count:raise _Limit('count_limit')
    return total+n

def _factor_producer(i,sep,free,rels,domains,b,m,want_blocks,adaptive):
    inc,direct=_build(i,sep,free,rels,m,'index');keys=_separator_keys(i,sep,free,inc,direct,domains,m,adaptive)
    total=0;blocks=[];entries=0;keep=want_blocks
    for key in keys:
        m.pay('join',len(sep));fixed=dict(zip(sep,key));choices=[];size=1
        for f in free:
            parts=[]
            for side,index,_ in inc[f]:
                m.pay('join');parts.append(index.get(fixed[side],frozenset()))
            if not parts:raise _Invalid('unconstrained_free_variable')
            current=parts[0]
            for p in parts[1:]:
                m.pay('join',min(len(current),len(p)));current=current&p
                if not current:break
            m.pay('join');size*=len(current);choices.append(current)
            if not size:break
        if not size:continue
        total=_bounded_count(total,size,b)
        if keep:
            n=sum(map(len,choices));m.pay('join',len(choices))
            if len(blocks)+1>b.max_blocks or entries+n>b.max_choice_entries:blocks=[];keep=False
            else:
                entries+=n;m.pay('join',sum(len(v)*(1+len(v).bit_length()) for v in choices))
                blocks.append(FactorBlock(tuple(key),tuple(tuple(sorted(v)) for v in choices)))
    return total,tuple(blocks),keep

def _independent_support_keys(sep,free,inc,direct,domains,m,want_blocks):
    """Complete independent support inventory, constructed from *other*
    exact current pair projections, never the producer's selected keys.
    Compatibility requires every free branch, so one full branch support
    is a safe accelerator. It does not assert absent relationships false.
    """
    universe=1
    for x in sep:universe*=len(domains[x])
    if direct is not None:
        a,pairs=direct;m.pay('independent_join',len(pairs))
        # Independently normalized orientation. Canonical blocks need sort;
        # count alone can traverse independently ordered exact relation keys.
        positions={a.left:0,a.right:1}
        keys=tuple((pair[positions[sep[0]]],pair[positions[sep[1]]]) for pair in pairs)
        mode='direct_relation_support'
    elif len(sep)==1:
        x=sep[0];candidate=None
        for f in free:
            m.pay('independent_join',len(inc[f]))
            for side,index,_ in inc[f]:
                if side==x and (candidate is None or len(index)<len(candidate)):candidate=index
        if candidate is None:return product(*(domains[x] for x in sep)),'full_cartesian_fallback',universe
        m.pay('independent_join',len(candidate));keys=tuple((v,) for v in candidate)
        mode='single_separator_support'
    else:
        best=None
        for f in free:
            m.pay('independent_join',len(inc[f]));rev={side:index for side,_,index in inc[f]}
            if set(rev)!=set(sep):continue
            estimate=0;m.pay('independent_join',len(domains[f]))
            for value in domains[f]:
                estimate+=len(rev[sep[0]].get(value,()))*len(rev[sep[1]].get(value,()))
            fee=estimate*(3+estimate.bit_length())+len(domains[f])
            if fee<universe and (best is None or fee<best[0]):best=(fee,f,rev)
        if best is None:return product(*(domains[x] for x in sep)),'full_cartesian_fallback',universe
        _,f,rev=best;support=set()
        for value in domains[f]:
            L=rev[sep[0]].get(value,());R=rev[sep[1]].get(value,());m.pay('independent_join',1+len(L)*len(R))
            for x in L:
                for y in R:support.add((x,y))
        m.pay('independent_join',len(support));keys=tuple(support);mode='one_free_branch_support'
    # Deterministic canonical block order, explicit bounded domain/uniqueness
    # qualification separate from producer. Count-only no sort required for
    # direct/one-variable ordered keys; projected set keys sorted to retain
    # deterministic capped traversal accounting.
    if want_blocks or mode=='one_free_branch_support':
        m.pay('independent_join',len(keys)*(1+len(keys).bit_length()));keys=tuple(sorted(keys))
    return keys,mode,universe


def _factor_verify(i,sep,free,rels,domains,b,m,want_blocks,support_keys=False):
    """Independent complete separator closure. Full Cartesian by default,
    or separate exact support-key replay from independently rebuilt complete
    relation projections. No producer shortcut/key/factor receipt trusted.
    """
    inc,direct=_build(i,sep,free,rels,m,'independent_index')
    total=0;blocks=[];entries=0;examined=0
    universe=1
    for x in sep:universe*=len(domains[x])
    if support_keys:
        keys,mode,reported_universe=_independent_support_keys(sep,free,inc,direct,domains,m,want_blocks)
        if reported_universe!=universe:raise _Invalid('separator_universe_mismatch')
        if type(keys)is tuple:
            m.pay('independent_join',sum(len(domains[x]) for x in sep)+len(keys)*(1+len(sep)))
            domain_sets=tuple(set(domains[x]) for x in sep)
            if len(keys)>universe or len(set(keys))!=len(keys) or any(type(key)is not tuple or len(key)!=len(sep) or any(v not in d for v,d in zip(key,domain_sets)) for key in keys):
                raise _Invalid('independent_support_key_domain_or_duplicate')
    else:
        keys=product(*(domains[x] for x in sep));mode='full_cartesian'
    for key in keys:
        m.pay('independent_join',len(sep));examined+=1;fixed=dict(zip(sep,key))
        if direct:
            a,pairs=direct;m.pay('independent_join')
            if (fixed[a.left],fixed[a.right]) not in pairs:continue
        choices=[];size=1
        for f in free:
            m.pay('independent_join',len(inc[f]));restrictions=[idx.get(fixed[s],frozenset()) for s,idx,_ in inc[f]]
            if not restrictions:raise _Invalid('independent_unconstrained_free')
            small=min(restrictions,key=len);other=tuple(x for x in restrictions if x is not small)
            values=[];n=0
            for value in small:
                m.pay('independent_join');ok=True
                for p in other:
                    m.pay('independent_join')
                    if value not in p:ok=False;break
                if ok:
                    n+=1
                    if want_blocks:values.append(value)
            m.pay('independent_join');size*=n
            if want_blocks:
                m.pay('independent_join',len(values)*(1+len(values).bit_length()));choices.append(tuple(sorted(values)))
            if not size:break
        if not size:continue
        total=_bounded_count(total,size,b)
        if want_blocks:
            n=sum(map(len,choices));m.pay('independent_join',len(choices))
            if len(blocks)+1>b.max_blocks or entries+n>b.max_choice_entries:raise _Invalid('independent_block_cap_mismatch')
            entries+=n;blocks.append(FactorBlock(tuple(key),tuple(choices)))
    return total,tuple(blocks),mode,examined

def _enumerate_stream(i,sep,free,rels,b,m,want_blocks,collect_assignments=False):
    """Strong streaming exact-MRV hash baseline for same requested count.
    No intermediate Cartesian table or complete tuple output for count-only.
    Optional canonical block aggregation from observed compatible assignments.
    """
    domains,possible=_semijoin(i,rels,m,ordered=True)
    if not possible:return 0,(),want_blocks,() if collect_assignments else None
    idx=_index(i,rels,domains,m,False,ordered=True);names=tuple(v.name for v in i.variables);inc={x:[] for x in names}
    m.pay('index',len(names)+len(i.atoms))
    for j,a in enumerate(i.atoms):
        inc[a.left].append((a.right,idx[j][1]));inc[a.right].append((a.left,idx[j][0]))
    assignment={};total=0;blocks={};entries=0;keep=want_blocks;tuples=[];collect=collect_assignments
    def visit():
        nonlocal total,blocks,entries,keep,tuples,collect
        if len(assignment)==len(names):
            m.pay('join');total=_bounded_count(total,1,b)
            if collect:
                if len(tuples)>=b.pattern.max_patterns:tuples=[];collect=False
                else:m.pay('join',len(names));tuples.append(tuple(assignment[x] for x in names))
            if keep:
                m.pay('join',len(sep)+len(free));key=tuple(assignment[x] for x in sep)
                if key not in blocks:
                    if len(blocks)+1>b.max_blocks:blocks={};keep=False;return
                    blocks[key]=[set() for _ in free]
                for x,choices in zip(free,blocks[key]):
                    if assignment[x] not in choices:
                        entries+=1;choices.add(assignment[x])
                        if entries>b.max_choice_entries:blocks={};keep=False;break
            return
        best=None
        for x in names:
            m.pay('join')
            if x in assignment:continue
            parts=[domains[x]]
            for y,index in inc[x]:
                m.pay('join')
                if y in assignment:parts.append(index.get(assignment[y],{}))
            m.pay('join',len(parts));current=parts[0]
            for p in parts[1:]:
                m.pay('join',min(len(current),len(p)));current=_ordered_intersection(current,p)
                if not current:break
            candidate=(len(current),-len(parts),x,current)
            if best is None or candidate[:3]<best[:3]:best=candidate
        _,_,x,values=best
        # Canonical request/actual-row insertion order also stabilizes the
        # last charged operation on a truncated traversal.
        for value in values:
            m.pay('join');assignment[x]=value;visit();del assignment[x]
    visit();out=[]
    if keep:
        m.pay('join',len(blocks)*(1+len(blocks).bit_length()))
        for key,choices in sorted(blocks.items()):
            m.pay('join',sum(len(v)*(1+len(v).bit_length()) for v in choices))
            out.append(FactorBlock(key,tuple(tuple(sorted(v)) for v in choices)))
        n=0
        for block in out:
            size=1
            for choices in block.free_choices:m.pay('join');size*=len(choices)
            n+=size
        if n!=total:raise _Invalid('enumerated_factor_cartesian_count_mismatch')
    return total,tuple(out),keep,tuple(tuples) if collect else None

def _independent_stream_count(i,rels,b,m):
    """Separate static indexed hash count; strongest same-count control on sparse data."""
    names=tuple(v.name for v in i.variables);domains={v.name:dict.fromkeys(v.subjects) for v in i.variables}
    m.pay('independent_index',sum(map(len,domains.values())));side={x:[] for x in names}
    for a,pairs in zip(i.atoms,rels):
        lr={};rl={};m.pay('independent_index',len(pairs))
        for x,y in pairs:
            lr.setdefault(x,{})[y]=None;rl.setdefault(y,{})[x]=None
        m.pay('independent_index',len(domains[a.left])+len(domains[a.right]))
        domains[a.left]={x:None for x in domains[a.left] if x in lr}
        domains[a.right]={x:None for x in domains[a.right] if x in rl}
        side[a.left].append((a.right,rl));side[a.right].append((a.left,lr))
    m.pay('independent_index',len(names)*(1+len(names).bit_length()))
    order=tuple(sorted(names,key=lambda x:(len(domains[x]),-len(side[x]),x)));assignment={};total=0
    def visit(depth):
        nonlocal total
        if depth==len(order):
            m.pay('independent_join');total=_bounded_count(total,1,b);return
        x=order[depth];parts=[domains[x]]
        for y,index in side[x]:
            m.pay('independent_join')
            if y in assignment:parts.append(index.get(assignment[y],{}))
        m.pay('independent_join',len(parts));small=min(parts,key=len);other=tuple(p for p in parts if p is not small)
        for v in small:
            m.pay('independent_join');ok=True
            for p in other:
                m.pay('independent_join')
                if v not in p:ok=False;break
            if ok:
                assignment[x]=v;visit(depth+1)
        assignment.pop(x,None)
    visit(0);return total

def _selected(i,assignment,relations,slots,names,m,category):
    m.pay(category,len(names)+len(i.atoms));v=dict(zip(names,assignment));refs=[];issues=[];multi=False
    for j,a in enumerate(i.atoms):
        x,y=v[a.left],v[a.right];s=slots[j,x]
        ids=relations[j].get((x,y));m.pay(category,len(ids) if ids else 1)
        if ids:
            refs.append(ids);multi=multi or s.observed_multivalued
        else:
            status=s.status if s.status not in ('observed','observed_multi_branch') else 'requested_pair_not_observed'
            issues.append(AtomIssue(j,x,y,status))
    if issues:return SelectedPattern(assignment,'not_observed_compatible_in_declared_domain',None,tuple(issues))
    return SelectedPattern(assignment,'observed_compatible',ObservedPattern(assignment,tuple(refs),multi),())

def _independent_selected(i,assignment,relations,slots,names,m):
    m.pay('witness',len(names)+len(i.atoms));positions={x:j for j,x in enumerate(names)};refs=[];issues=[];multi=False
    for j,a in enumerate(i.atoms):
        left,right=assignment[positions[a.left]],assignment[positions[a.right]]
        slot=slots[j,left];key=(left,right)
        if key in relations[j]:
            ids=relations[j][key];m.pay('witness',len(ids));refs.append(ids);multi=multi or slot.observed_multivalued
        else:
            m.pay('witness')
            status='requested_pair_not_observed' if slot.status in ('observed','observed_multi_branch') else slot.status
            issues.append(AtomIssue(j,left,right,status))
    if issues:return SelectedPattern(assignment,'not_observed_compatible_in_declared_domain',None,tuple(issues))
    return SelectedPattern(assignment,'observed_compatible',ObservedPattern(assignment,tuple(refs),multi),())

def read_factorized_patterns(binding,world,intent,*,budget,method='separator',limits=FactorizedBudget(),qualification='full_cartesian',slot_intake='generic'):
    if type(slot_intake)is not str or slot_intake not in ('generic','compact_depth_one'):raise ValueError('explicit finite slot intake mode')
    if type(intent)is not FactorizedIntent or type(limits)is not FactorizedBudget or method not in ('separator','separator_adaptive','enumerate','enumerate_independent') or method=='enumerate_independent' and intent.include_blocks or qualification not in ('full_cartesian','support_keys') or method=='enumerate_independent' and qualification!='full_cartesian' or type(budget)is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit finite count or factorized output required')
    i=intent.pattern;sep=intent.separator;names,free=_shape(i,sep);m=_Meter(budget);reserve=False
    count=None;blocks=();selected=();expanded=();slots=();edges=();count_ok=blocks_ok=selected_ok=expansion_ok=False
    verification_mode='unqualified';verified_keys=universe=0
    def finish(status,reason):
        nonlocal reserve,count_ok,blocks_ok,selected_ok,expansion_ok
        current=False
        if reserve:
            m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,world,i)
        if not current:
            if count_ok:status,reason='refused','final_current_pin_mismatch'
            count_ok=blocks_ok=selected_ok=expansion_ok=False
        return FactorizedResult(i.owner,i.generation,i.context,i.scope_version,status,reason,method,sep,free,
            count if count_ok else None,blocks if count_ok and blocks_ok else (),selected if count_ok and selected_ok else (),
            expanded if count_ok and expansion_ok else (),slots if count_ok else (),edges if count_ok else (),count_ok,blocks_ok,selected_ok,expansion_ok,current,PatternCost(**m.c),verification_mode=verification_mode if count_ok else 'unqualified',verified_separator_keys=verified_keys if count_ok else 0,separator_universe=universe if count_ok else 0)
    try:
        m.pay('identity',4)
        if not _current(binding,world,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        m.pay('identity',len(names)+len(i.atoms)+len(sep)+sum(len(v.subjects) for v in i.variables))
        m.pay('identity',sum(len(v.subjects)*(1+len(v.subjects).bit_length()) for v in i.variables))
        domains={v.name:tuple(sorted(v.subjects)) for v in i.variables};domain_sets={x:set(v) for x,v in domains.items()}
        universe=1
        for x in sep:universe*=len(domains[x])
        if len(intent.selected_assignments)>limits.max_selected:raise _Limit('selected_limit')
        for assignment in intent.selected_assignments:
            m.pay('identity',len(names))
            if any(x not in domain_sets[v] for x,v in zip(assignment,names)):raise _Invalid('selected_assignment_outside_declared_domain')
        if slot_intake=='compact_depth_one':
            from .compact_observed_slots import _slots_compact
            views,variables,roles=_slots_compact(binding,world,i,limits.pattern,m)
        else:views,variables,roles=_slots(binding,world,i,limits.pattern,m)
        relations,slots,edges=_project(i,views,variables,roles,m)
        other,check_slots=_independent_project(i,views,variables,roles,m)
        m.pay('independent_projection',len(slots)+sum(map(len,relations))+sum(len(v.edges) for v in views))
        if relations!=other or slots!=check_slots or edges!=tuple(e for v in views for e in v.edges):
            raise _Invalid('independent_relation_projection_mismatch')
        cached_assignments=None
        if method in ('enumerate','enumerate_independent'):
            count,blocks,keep,cached_assignments=_enumerate_stream(i,sep,free,relations,limits,m,intent.include_blocks,intent.expand_all)
        else:
            count,blocks,keep=_factor_producer(i,sep,free,relations,domains,limits,m,intent.include_blocks,method=='separator_adaptive')
        if method=='enumerate_independent':
            ref_count,ref_blocks=_independent_stream_count(i,other,limits,m),();verification_mode='independent_hash'
        else:ref_count,ref_blocks,verification_mode,verified_keys=_factor_verify(i,sep,free,other,domains,limits,m,keep,qualification=='support_keys')
        m.pay('independent_join',1+sum(1+len(x.separator_values)+sum(map(len,x.free_choices)) for x in blocks))
        if count!=ref_count or keep and blocks!=ref_blocks:raise _Invalid('independent_factor_count_or_block_mismatch')
        count_ok=True;blocks_ok=keep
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
            if not blocks_ok:return finish('count_complete_expansion_deferred','block_output_limit')
            if count>limits.pattern.max_patterns:return finish('count_complete_expansion_deferred','pattern_output_limit')
            out=[];seen=set()
            def assignments():
                if cached_assignments is not None:
                    yield from cached_assignments;return
                for block in blocks:
                    fixed=dict(zip(sep,block.separator_values))
                    for values in product(*block.free_choices):
                        m.pay('witness',len(names));v=dict(fixed);v.update(zip(free,values));yield tuple(v[x] for x in names)
            for t in assignments():
                m.pay('witness')
                if t in seen:raise _Invalid('duplicate_expanded_assignment')
                seen.add(t);p=_selected(i,t,relations,by,names,m,'witness');q=_independent_selected(i,t,other,ref_by,names,m)
                if p!=q or p.observed is None:raise _Invalid('independent_expanded_witness_mismatch')
                out.append(p.observed)
            if len(out)!=count:raise _Invalid('expanded_assignment_count_mismatch')
            m.pay('witness',len(out)*len(names)*(1+len(out).bit_length()))
            expanded=tuple(sorted(out,key=lambda p:p.subjects));expansion_ok=True
        if intent.include_blocks and not blocks_ok:return finish('count_complete_blocks_deferred','block_output_limit')
        return finish('complete_factorized_count','exact_finite_observed_compatibility_only')
    except _Limit as e:
        return finish('count_complete_other_output_deferred' if count_ok else 'deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        count_ok=blocks_ok=selected_ok=expansion_ok=False
        return finish('refused',str(e))
