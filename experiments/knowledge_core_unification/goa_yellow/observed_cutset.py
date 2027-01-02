"""Explicit bounded finite observed cutset count; residual width≤2 forest.

Every declared cutset assignment independently covered. Current HKB is
sole observations authority; no inferred relation/negative/global truth.
"""
from dataclasses import dataclass,replace
from itertools import product,zip_longest
from .observed_conjunctive import (PatternIntent,PatternCost,_current,_slots,_project,
    _independent_project,_ordered_intersection,_search,_Meter,_Limit,_Invalid)
from .observed_treewidth import (TreewidthBudget,EliminationBag,_factor,_intersection,_mul,_add,_put)
from .observed_factorized import (_enumerate_stream,_independent_stream_count,_selected,_independent_selected)
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class CutsetIntent:
    pattern:PatternIntent
    cutset:tuple[str,...]
    residual_order:tuple[str,...]
    include_conditions:bool=False
    selected_assignments:tuple[tuple[str,...],...]=()
    expand_all:bool=False
    def __post_init__(self):
        if type(self.pattern)is not PatternIntent or type(self.cutset)is not tuple or not 1<=len(self.cutset)<=2 or type(self.residual_order)is not tuple or not self.residual_order or any(type(x)is not str or len(x)>1024 for x in self.cutset+self.residual_order) or type(self.include_conditions)is not bool or type(self.expand_all)is not bool or type(self.selected_assignments)is not tuple or len(self.selected_assignments)>1024 or self.expand_all and self.selected_assignments:
            raise ValueError('explicit bounded named cutset/residual order required')
        names={v.name for v in self.pattern.variables};combined=self.cutset+self.residual_order
        if not 2<=len(names)<=6 or len(combined)!=len(names) or set(combined)!=names:
            raise ValueError('complete distinct cutset and residual named order required')
        if any(type(x)is not tuple or len(x)!=len(names) or any(type(v)is not str or not v or len(v)>1024 for v in x) for x in self.selected_assignments) or len(set(self.selected_assignments))!=len(self.selected_assignments):
            raise ValueError('explicit distinct selected assignment tuples required')

@dataclass(frozen=True)
class CutsetBudget:
    tree:TreewidthBudget=TreewidthBudget()
    max_condition_assignments:int=16384
    max_total_message_cells:int=1048576
    max_condition_output:int=16384
    max_groups:int=16384
    max_signature_entries:int=1048576
    def __post_init__(self):
        if type(self.tree)is not TreewidthBudget or any(type(x)is not int or x<0 for x in (self.max_condition_assignments,self.max_total_message_cells,self.max_condition_output,self.max_groups,self.max_signature_entries)) or self.max_condition_assignments>16384 or self.max_total_message_cells>1048576 or self.max_condition_output>16384 or self.max_groups>16384 or self.max_signature_entries>1048576:
            raise ValueError('bounded cutset assignment/table/output caps required')
    @property
    def pattern(self):return self.tree.pattern
    @property
    def max_count(self):return self.tree.max_count

@dataclass(frozen=True)
class ConditionCount:
    values:tuple[str,...]
    observed_guard_compatible:bool
    pattern_count:int
    component_counts:tuple[tuple[int,int],...]
    message_cells:int

@dataclass(frozen=True)
class CutsetResult:
    owner:str
    generation:str
    context:str
    scope_version:str
    status:str
    reason:str
    method:str
    cutset:tuple[str,...]
    residual_order:tuple[str,...]
    decomposition:tuple[EliminationBag,...]
    residual_width:int|None
    cutset_universe:int
    conditions_checked:int
    guard_noncompatible:int
    pattern_count:int|None
    conditions:tuple[ConditionCount,...]
    selected:tuple
    expanded_patterns:tuple
    slots:tuple
    current_edges:tuple
    decomposition_independently_verified:bool
    count_independently_verified:bool
    condition_coverage_independently_verified:bool
    condition_output_independently_verified:bool
    selection_independently_verified:bool
    expansion_independently_verified:bool
    current_pin_verified:bool
    message_cells:int
    cost:PatternCost
    global_fact_completeness:bool=False
    logical_proof:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    class_membership_independently_verified:bool=False
    group_count:int=0
    reused_conditions:int=0
    residual_computations:int=0
    conceptual_message_cells:int=0
    @property
    def work_units(self):return self.cost.work_units

def _derive_forest(i,cutset,order,m):
    names=cutset+order;all_adj={x:{} for x in names};m.pay('identity',len(names)+len(i.atoms))
    for a in i.atoms:
        if a.left!=a.right:all_adj[a.left][a.right]=None;all_adj[a.right][a.left]=None
    seen={names[0]};front=[names[0]]
    while front:
        x=front.pop();m.pay('identity',1+len(all_adj[x]))
        # Caller atom order fixes neighbors. The existing len(adjacency)
        # charge covers each membership test; no hash-order cutoff drift.
        for y in all_adj[x]:
            if y not in seen:seen.add(y);front.append(y)
    if len(seen)!=len(names):raise _Invalid('disconnected_original_pattern_unsupported')
    pos={x:j for j,x in enumerate(order)};adj={x:set(all_adj[x])-set(cutset) for x in order};bags=[]
    m.pay('identity',sum(len(all_adj[x]) for x in order))
    for j,x in enumerate(order):
        m.pay('identity',1+len(adj[x]));sep=tuple(sorted(adj[x],key=pos.get))
        if len(sep)>2:raise _Invalid('residual_order_induced_width_exceeds_two')
        parent=pos[sep[0]] if sep else None;bags.append(EliminationBag(x,sep,parent))
        if len(sep)==2:
            a,b=sep;adj[a].add(b);adj[b].add(a)
        for y in sep:adj[y].remove(x)
        del adj[x]
    return tuple(bags)

def _verify_forest(i,cutset,order,bags,m):
    # Independent original/residual graph construction and exact fill.
    names=cutset+order;rset=set(order);pos={x:j for j,x in enumerate(order)};m.pay('verification',len(names)+len(i.atoms))
    all_edges=dict.fromkeys(frozenset((a.left,a.right)) for a in i.atoms if a.left!=a.right)
    seen={names[0]};changed=True
    while changed:
        # Synchronous closure: a pass reads a frozen frontier, so the exact
        # number of charged rounds is independent of frozenset iteration order.
        # Charge the snapshot separately; each edge test remains precharged.
        old=len(seen);m.pay('verification',old+len(all_edges));prior=frozenset(seen)
        for edge in all_edges:
            if edge&prior:seen.update(edge)
        changed=len(seen)!=old
    if len(seen)!=len(names) or type(bags)is not tuple or len(bags)!=len(order):return False
    original={e:None for e in all_edges if e<=rset};edges=set(original);tree={j:{} for j in range(len(order))}
    for j,x in enumerate(order):
        neigh=set();m.pay('verification',1+len(edges))
        for edge in edges:
            if x in edge:neigh.update(edge-{x})
        sep=tuple(y for y in order[j+1:] if y in neigh);m.pay('verification',len(order)-j)
        if len(sep)!=len(neigh) or len(sep)>2:return False
        parent=pos[sep[0]] if sep else None
        if type(bags[j])is not EliminationBag or bags[j]!=EliminationBag(x,sep,parent):return False
        if parent is not None:
            if parent<=j:return False
            tree[j][parent]=None;tree[parent][j]=None
        m.pay('verification',len(edges));edges={e for e in edges if x not in e}
        if len(sep)==2:edges.add(frozenset(sep))
    if edges:return False
    # Forest components must exactly match residual interaction components.
    graph={x:{} for x in order};m.pay('verification',len(original)+len(order))
    for edge in original:
        x,y=tuple(edge);graph[x][y]=None;graph[y][x]=None
    left=set(order)
    while left:
        x=min(left);seen={x};front=[x]
        while front:
            v=front.pop();m.pay('verification',len(graph[v])+1)
            for y in graph[v]:
                if y not in seen:seen.add(y);front.append(y)
        left-=seen;nodes={pos[v] for v in seen};root=min(nodes);got={root};front=[root]
        while front:
            j=front.pop();m.pay('verification',len(tree[j])+1)
            for k in tree[j]:
                if k not in got:got.add(k);front.append(k)
        if got!=nodes or sum(len(tree[j]) for j in got)!=2*(len(nodes)-1):return False
    for a in i.atoms:
        if a.left in rset and a.right in rset:
            m.pay('verification',len(bags));j=min(pos[a.left],pos[a.right])
            if not {a.left,a.right}<=set(bags[j].members):return False
    for x in order:
        m.pay('verification',len(bags));containing={j for j,b in enumerate(bags) if x in b.members}
        j=min(containing);seen={j};front=[j]
        while front:
            j=front.pop();m.pay('verification',len(tree[j])+1)
            for k in tree[j]:
                if k in containing and k not in seen:seen.add(k);front.append(k)
        if seen!=containing:return False
    return True

def _prepare(i,cutset,order,rels,m):
    cset=set(cutset);pos={x:j for j,x in enumerate(order)};out=[]
    for a,pairs in zip(i.atoms,rels):
        m.pay('index')
        if a.left in cset and a.right in cset:
            out.append(('guard',a.left,a.right,pairs));continue
        if a.left not in cset and a.right not in cset:
            scope,table=_factor(a,pairs,pos,m,'index');out.append(('residual',scope,table));continue
        cx,rx=(a.left,a.right) if a.left in cset else (a.right,a.left)
        index={};m.pay('index',len(pairs))
        for x,y in pairs:
            cv,rv=(x,y) if a.left==cx else (y,x)
            index.setdefault(cv,{})[(rv,)]=1
        out.append(('cross',cx,rx,index))
    return tuple(out)

def _prepare_independent(i,cutset,order,rels,m):
    pos={x:j for j,x in enumerate(order)};out=[]
    for a,pairs in zip(i.atoms,rels):
        m.pay('independent_index')
        L=a.left in pos;R=a.right in pos
        if not L and not R:
            m.pay('independent_index',len(pairs));out.append(('guard',a.left,a.right,frozenset(pairs)));continue
        if L and R:
            scope=tuple(sorted({a.left,a.right},key=pos.get));table={};m.pay('independent_index',len(pairs))
            for x,y in pairs:
                if len(scope)==1:
                    if x!=y:raise _Invalid('invalid_independent_self_factor')
                    key=(x,)
                else:key=(x,y) if scope==(a.left,a.right) else (y,x)
                table[key]=1
            out.append(('residual',scope,table));continue
        c=a.right if L else a.left;r=a.left if L else a.right;index={}
        m.pay('independent_index',len(pairs))
        for pair in pairs:
            rv=pair[0] if L else pair[1];cv=pair[1] if L else pair[0]
            index.setdefault(cv,{})[(rv,)]=1
        out.append(('cross',c,r,index))
    return tuple(out)

def _verify_prepared_once(producer,verifier,m):
    """Same-call constant residual/guard factors checked once, crossing
    factor restrictions independently checked for each exact cutset key.
    No externally supplied receipt or cross-query reuse.
    """
    m.pay('independent_index',len(producer))
    if len(producer)!=len(verifier):raise _Invalid('condition_factor_inventory_mismatch')
    cross=[];constant=[];factor_pos=0
    for p,q in zip(producer,verifier):
        m.pay('independent_index')
        if p[0]!=q[0]:raise _Invalid('condition_factor_kind_mismatch')
        if p[0]=='guard':
            m.pay('independent_index',len(p[3]))
            if p[1:3]!=q[1:3] or frozenset(p[3])!=q[3]:raise _Invalid('condition_guard_relation_mismatch')
            continue
        if p[0]=='residual':
            m.pay('independent_index',len(p[2]))
            if p[1:]!=q[1:]:raise _Invalid('constant_residual_factor_mismatch')
            constant.append((factor_pos,p[2],q[2]))
        else:
            if p[1:3]!=q[1:3]:raise _Invalid('crossing_factor_scope_mismatch')
            cross.append(factor_pos)
        factor_pos+=1
    return tuple(cross),tuple(constant),factor_pos

def _condition(prepared,cutset,key,m,category):
    m.pay(category,len(cutset)+len(prepared));fixed=dict(zip(cutset,key));ok=True;factors=[]
    for f in prepared:
        if f[0]=='guard':
            if (fixed[f[1]],fixed[f[2]]) not in f[3]:ok=False
        elif f[0]=='residual':factors.append((f[1],f[2]))
        else:factors.append(((f[2],),f[3].get(fixed[f[1]],{})))
    return ok,tuple(factors)

def _condition_bucket(order,bags,factors,domains,b,m):
    active=list(factors);tables=[];roots=[];total_cells=0
    for j,bag in enumerate(bags):
        x=bag.variable;sep=bag.separator;bucket=[];rest=[];m.pay('index',len(active))
        for factor in active:(bucket if x in factor[0] else rest).append(factor)
        if not bucket or set().union(*(set(scope) for scope,_ in bucket))!=set(bag.members):raise _Invalid('conditioned_bucket_scope')
        unary=[];groups={y:[] for y in sep}
        for scope,table in bucket:
            m.pay('index')
            if scope==(x,):unary.append(table)
            elif len(scope)==2 and scope[0]==x and scope[1] in groups:groups[scope[1]].append(table)
            else:raise _Invalid('conditioned_factor_scope')
        u=_intersection(unary,m,'index');weights={}
        for y,fs in groups.items():
            pair=_intersection(fs,m,'index')
            if pair is None:raise _Invalid('conditioned_missing_factor')
            by={};m.pay('index',len(pair))
            for (a,v),w in pair.items():by.setdefault(a,{})[v]=w
            weights[y]=by
        out={}
        for value in domains[x]:
            m.pay('join',1+len(sep));base=1 if u is None else u.get((value,),0)
            if not base:continue
            neighbors=[weights[y].get(value,{}) for y in sep]
            if any(not t for t in neighbors):continue
            for values in product(*neighbors):
                m.pay('join',1+len(sep));weight=base
                for v,t in zip(values,neighbors):weight=_mul(weight,t[v],m,'join')
                _put(out,tuple(values),weight,b,total_cells,m,'join')
        total_cells+=len(out);tables.append(out);active=rest
        if sep:active.append((sep,out))
        else:roots.append((j,out.get((),0)))
    if active or not roots:raise _Invalid('conditioned_forest_unclosed')
    total=1
    for _,v in roots:total=_mul(total,v,m,'join')
    return total,tuple(tables),total_cells,tuple(roots)

def _condition_bag(order,bags,factors,domains,b,m):
    pos={x:j for j,x in enumerate(order)};local=[[] for _ in bags];children=[[] for _ in bags]
    m.pay('independent_index',len(bags)+len(factors))
    for scope,table in factors:local[min(pos[x] for x in scope)].append((scope,table))
    for j,bag in enumerate(bags):
        if bag.parent is not None:children[bag.parent].append(j)
    tables=[];roots=[];total_cells=0
    for j,bag in enumerate(bags):
        fs=local[j]+[(bags[c].separator,tables[c]) for c in children[j]]
        names=bag.members;domain={x:dict.fromkeys(domains[x]) for x in names};m.pay('independent_index',sum(map(len,domain.values()))+len(fs));constraints={x:[] for x in names}
        for scope,table in fs:
            if not 1<=len(scope)<=2 or any(x not in domain for x in scope):raise _Invalid('independent_conditioned_bag_scope')
            m.pay('independent_index',len(table))
            if len(scope)==1:
                x=scope[0];constraints[x].append((None,dict.fromkeys(k[0] for k in table),None))
            else:
                x,y=scope;lr={};rl={}
                for a,c in table:lr.setdefault(a,{})[c]=None;rl.setdefault(c,{})[a]=None
                m.pay('independent_index',len(lr)+len(rl));constraints[x].append((y,dict.fromkeys(lr),rl));constraints[y].append((x,dict.fromkeys(rl),lr))
        assignment={};out={}
        def visit():
            if len(assignment)==len(names):
                weight=1;m.pay('independent_join',len(fs))
                for scope,table in fs:
                    m.pay('independent_join',len(scope));v=table.get(tuple(assignment[x] for x in scope),0)
                    if not v:return
                    weight=_mul(weight,v,m,'independent_join')
                key=tuple(assignment[x] for x in bag.separator);m.pay('independent_join',len(key)+1)
                _put(out,key,weight,b,total_cells,m,'independent_join');return
            best=None
            for x in names:
                m.pay('independent_join')
                if x in assignment:continue
                parts=[domain[x]]
                for y,support,index in constraints[x]:
                    m.pay('independent_join');parts.append(index.get(assignment[y],{}) if y is not None and y in assignment else support)
                m.pay('independent_join',len(parts));current=parts[0]
                for part in parts[1:]:
                    m.pay('independent_join',min(len(current),len(part)));current=_ordered_intersection(current,part)
                    if not current:break
                key=(len(current),-len(parts),x)
                if best is None or key<best[0]:best=(key,current)
            x=best[0][2]
            for value in best[1]:
                m.pay('independent_join');assignment[x]=value;visit();del assignment[x]
        visit();total_cells+=len(out);tables.append(out)
        if bag.parent is None:roots.append((j,out.get((),0)))
    total=1
    for _,v in roots:total=_mul(total,v,m,'independent_join')
    return total,tuple(tables),total_cells,tuple(roots)

def _residual_stream(order,factors,domains,m,max_count):
    """Strong exact MRV residual enumeration, count only."""
    dom={x:dict.fromkeys(domains[x]) for x in order};constraints={x:[] for x in order};m.pay('index',sum(map(len,dom.values()))+len(factors))
    for scope,table in factors:
        m.pay('index',len(table))
        if len(scope)==1:constraints[scope[0]].append((None,dict.fromkeys(k[0] for k in table),None))
        else:
            x,y=scope;lr={};rl={}
            for a,b in table:lr.setdefault(a,{})[b]=None;rl.setdefault(b,{})[a]=None
            m.pay('index',len(lr)+len(rl));constraints[x].append((y,dict.fromkeys(lr),rl));constraints[y].append((x,dict.fromkeys(rl),lr))
    v={};total=0
    def visit():
        nonlocal total
        if len(v)==len(order):
            m.pay('join');total+=1
            if total>max_count:raise _Limit('count_limit')
            return
        best=None
        for x in order:
            m.pay('join')
            if x in v:continue
            parts=[dom[x]]
            for y,support,index in constraints[x]:
                m.pay('join');parts.append(index.get(v[y],{}) if y is not None and y in v else support)
            m.pay('join',len(parts));current=parts[0]
            for p in parts[1:]:
                m.pay('join',min(len(current),len(p)));current=_ordered_intersection(current,p)
                if not current:break
            key=(len(current),-len(parts),x)
            if best is None or key<best[0]:best=(key,current)
        x=best[0][2]
        for value in best[1]:m.pay('join');v[x]=value;visit();del v[x]
    visit();return total

@dataclass
class _ClassResult:
    count:int
    roots:tuple
    cells:int
    members:list

def _class_key(guard,fs,crossing,key,m):
    """Exact structural key, not digest authority."""
    m.pay('join')
    if not guard:return (False,tuple(key))
    parts=[]
    for j in crossing:
        scope,table=fs[j];m.pay('join',1+2*len(table))
        parts.append((scope,frozenset(table.items())))
    return (True,tuple(parts))

def _reference_class_key(guard,fs,crossing,key,m):
    # Separately rebuilt exact complete unary factor inventory.
    m.pay('independent_join')
    if not guard:return (False,tuple(key))
    parts=[]
    for j in crossing:
        scope,table=fs[j];m.pay('independent_join',1+2*len(table));rows=set()
        if len(scope)!=1:raise _Invalid('nonunary_condition_class')
        for key,value in table.items():
            if len(key)!=1 or value!=1:raise _Invalid('invalid_condition_class_indicator')
            rows.add((key,value))
        parts.append((tuple(scope),frozenset(rows)))
    return (True,tuple(parts))

def _signature_entries(signature):
    return sum(len(rows) for _,rows in signature[1]) if signature[0] else 0

def _verify_classes(groups,ref_groups,universe,total,m):
    """Independent class membership and multiplicity, no key digest."""
    m.pay('independent_join',len(groups)+len(ref_groups))
    if len(groups)!=len(ref_groups):raise _Invalid('condition_class_inventory_mismatch')
    seen=set();count=0
    for signature,p in groups.items():
        m.pay('independent_join',1+_signature_entries(signature))
        q=ref_groups.get(signature)
        if q is None or (p.count,p.roots,p.cells)!=(q.count,q.roots,q.cells):
            raise _Invalid('condition_class_count_or_table_mismatch')
        m.pay('independent_join',2*len(q.members))
        if p.members!=q.members:raise _Invalid('condition_class_membership_mismatch')
        for key in q.members:
            m.pay('independent_join',len(key)+1)
            if key in seen:raise _Invalid('duplicate_condition_class_member')
            seen.add(key)
        count=_add(count,_mul(q.count,len(q.members),m,'independent_join'),m,'independent_join')
    if len(seen)!=universe or count!=total:raise _Invalid('condition_class_multiplicity_mismatch')

def _condition_keys(domains,cutset):
    return product(*(domains[x] for x in cutset))

def read_cutset_count(binding,world,intent,*,budget,method='condition_bucket',limits=CutsetBudget(),slot_intake='generic'):
    if type(slot_intake)is not str or slot_intake not in ('generic','compact_depth_one'):raise ValueError('explicit finite slot intake mode')
    if type(intent)is not CutsetIntent or type(limits)is not CutsetBudget or method not in ('condition_bucket','condition_stream','direct_stream','condition_grouped') or method=='direct_stream' and intent.include_conditions or type(budget)is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit bounded cutset count intent required')
    i=intent.pattern;cutset=intent.cutset;order=intent.residual_order;names=tuple(v.name for v in i.variables);m=_Meter(budget);reserve=False
    bags=();width=None;count=None;conditions=();selected=();expanded=();slots=();edges=();cells=0;universe=checked=bad_guards=0
    decomp_ok=count_ok=coverage_ok=condition_ok=selected_ok=expansion_ok=class_ok=False
    group_count=reused=residual_computations=conceptual_cells=0
    def finish(status,reason):
        nonlocal reserve,decomp_ok,count_ok,coverage_ok,condition_ok,selected_ok,expansion_ok,class_ok
        current=False
        if reserve:
            m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,world,i)
        if not current:
            if count_ok:status,reason='refused','final_current_pin_mismatch'
            decomp_ok=count_ok=coverage_ok=condition_ok=selected_ok=expansion_ok=class_ok=False
        return CutsetResult(i.owner,i.generation,i.context,i.scope_version,status,reason,method,cutset,order,
            bags if decomp_ok else (),width if decomp_ok else None,universe if decomp_ok else 0,checked if coverage_ok else 0,bad_guards if coverage_ok else 0,count if count_ok else None,
            conditions if count_ok and condition_ok else (),selected if count_ok and selected_ok else (),expanded if count_ok and expansion_ok else (),slots if count_ok else (),edges if count_ok else (),
            decomp_ok,count_ok,coverage_ok,condition_ok,selected_ok,expansion_ok,current,cells if count_ok else 0,PatternCost(**m.c),
            class_membership_independently_verified=class_ok and count_ok,group_count=group_count if class_ok and count_ok else 0,
            reused_conditions=reused if class_ok and count_ok else 0,residual_computations=residual_computations if count_ok else 0,conceptual_message_cells=conceptual_cells if count_ok else 0)
    try:
        m.pay('identity',4)
        if not _current(binding,world,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        bags=_derive_forest(i,cutset,order,m)
        if not _verify_forest(i,cutset,order,bags,m):raise _Invalid('independent_residual_forest_or_rip_mismatch')
        decomp_ok=True;width=max(len(b.separator) for b in bags)
        m.pay('identity',sum(len(v.subjects)*(2+len(v.subjects).bit_length()) for v in i.variables));domains={v.name:tuple(sorted(v.subjects)) for v in i.variables};domain_sets={x:set(v) for x,v in domains.items()}
        universe=1
        for x in cutset:universe*=len(domains[x])
        if universe>limits.max_condition_assignments:raise _Limit('cutset_assignment_limit')
        if len(intent.selected_assignments)>limits.tree.max_selected:raise _Limit('selected_limit')
        for assignment in intent.selected_assignments:
            m.pay('identity',len(names))
            if any(x not in domain_sets[v] for x,v in zip(assignment,names)):raise _Invalid('selected_assignment_outside_declared_domain')
        if slot_intake=='compact_depth_one':
            from .compact_observed_slots import _slots_compact
            views,variables,roles=_slots_compact(binding,world,i,limits.tree.pattern,m)
        else:views,variables,roles=_slots(binding,world,i,limits.tree.pattern,m)
        relations,slots,edges=_project(i,views,variables,roles,m)
        other,check_slots=_independent_project(i,views,variables,roles,m)
        m.pay('independent_projection',len(slots)+sum(map(len,relations))+sum(len(v.edges) for v in views))
        if relations!=other or slots!=check_slots or edges!=tuple(e for v in views for e in v.edges):raise _Invalid('independent_relation_projection_mismatch')
        cached=None
        if method=='direct_stream':
            count,_,_,cached=_enumerate_stream(i,(),(),relations,limits,m,False,intent.expand_all)
            ref=_independent_stream_count(i,other,limits,m);m.pay('independent_join')
            if count!=ref:raise _Invalid('independent_direct_count_mismatch')
        else:
            producer=_prepare(i,cutset,order,relations,m);verifier=_prepare_independent(i,cutset,order,other,m)
            crossing,constant,factor_count=_verify_prepared_once(producer,verifier,m)
            out=[];total=0;keep=intent.include_conditions and universe<=limits.max_condition_output
            groups={};ref_groups={};signature_entries=0
            sentinel=object();keys=_condition_keys(domains,cutset);expected=product(*(domains[x] for x in cutset))
            for key,ref_key in zip_longest(keys,expected,fillvalue=sentinel):
                m.pay('independent_join',1+len(cutset))
                if key is sentinel or ref_key is sentinel or key!=ref_key or type(key)is not tuple:raise _Invalid('independent_cutset_key_coverage_mismatch')
                checked+=1;guard,fs=_condition(producer,cutset,key,m,'join');ref_guard,ref_fs=_condition(verifier,cutset,ref_key,m,'independent_join')
                m.pay('independent_join',1+len(fs))
                if guard!=ref_guard or len(fs)!=factor_count or len(ref_fs)!=factor_count or tuple(scope for scope,_ in fs)!=tuple(scope for scope,_ in ref_fs):
                    raise _Invalid('independent_conditioned_factor_scope_mismatch')
                # Constant residual tables independently qualified once above
                # and not mutated by either message engine. Every actual
                # conditioned unary table independently compared for this key.
                m.pay('independent_join',len(constant))
                if any(fs[j][1] is not p or ref_fs[j][1] is not q for j,p,q in constant):raise _Invalid('conditioned_constant_factor_substituted')
                for j in crossing:
                    m.pay('independent_join',1+len(fs[j][1]))
                    if fs[j]!=ref_fs[j]:raise _Invalid('independent_conditioned_unary_mismatch')
                grouped=method=='condition_grouped';pclass=qclass=None;sig=ref_sig=None
                if grouped:
                    sig=_class_key(guard,fs,crossing,key,m);ref_sig=_reference_class_key(ref_guard,ref_fs,crossing,ref_key,m)
                    m.pay('independent_join',1+_signature_entries(ref_sig))
                    if sig!=ref_sig:raise _Invalid('condition_class_factor_signature_mismatch')
                    m.pay('join',1+_signature_entries(sig));m.pay('independent_join',1+_signature_entries(ref_sig))
                    pclass=groups.get(sig);qclass=ref_groups.get(ref_sig)
                    if (pclass is None)!=(qclass is None):raise _Invalid('condition_class_lookup_mismatch')
                    if pclass is None:
                        signature_entries+=_signature_entries(sig)
                        if len(groups)>=limits.max_groups or signature_entries>limits.max_signature_entries:
                            raise _Limit('condition_class_signature_limit')
                if pclass is not None:
                    m.pay('independent_join',1+len(pclass.roots))
                    if (pclass.count,pclass.roots,pclass.cells)!=(qclass.count,qclass.roots,qclass.cells):
                        raise _Invalid('reused_condition_class_mismatch')
                    n,root_counts,local_cells=pclass.count,pclass.roots,pclass.cells
                    reused+=1
                elif not guard:
                    n=0;root_counts=();local_cells=0;r=0;ref_roots=();ref_cells=0
                else:
                    m.pay('join')
                    remaining_cells=limits.max_total_message_cells-cells
                    local_budget=replace(limits.tree,max_total_cells=min(limits.tree.max_total_cells,remaining_cells))
                    if method in ('condition_bucket','condition_grouped'):n,t,local_cells,root_counts=_condition_bucket(order,bags,fs,domains,local_budget,m)
                    else:n=_residual_stream(order,fs,domains,m,limits.max_count)
                    r,check,ref_cells,ref_roots=_condition_bag(order,bags,ref_fs,domains,local_budget,m)
                    m.pay('independent_join',1+len(bags)+sum(len(table)*(1+len(bag.separator)) for table,bag in zip(check,bags)))
                    if n!=r or method in ('condition_bucket','condition_grouped') and (t!=check or local_cells!=ref_cells or root_counts!=ref_roots):
                        raise _Invalid('independent_conditioned_table_or_count_mismatch')
                    local_cells=ref_cells;root_counts=ref_roots
                    cells+=local_cells;residual_computations+=1
                    if cells>limits.max_total_message_cells:raise _Limit('condition_message_cell_limit')
                if not guard:bad_guards+=1
                if grouped:
                    if pclass is None:
                        pclass=_ClassResult(n,root_counts,local_cells,[]);qclass=_ClassResult(r,ref_roots,ref_cells,[])
                        groups[sig]=pclass;ref_groups[ref_sig]=qclass
                    m.pay('witness',len(key));pclass.members.append(key)
                    m.pay('independent_join',len(ref_key));qclass.members.append(ref_key)
                conceptual_cells+=local_cells
                total=_add(total,n,m,'join')
                if total>limits.max_count:raise _Limit('count_limit')
                if keep:
                    m.pay('witness',len(key)+len(root_counts)+1);out.append(ConditionCount(key,guard,n,root_counts,local_cells))
            if checked!=universe:raise _Invalid('cutset_assignment_count_mismatch')
            if method=='condition_grouped':
                _verify_classes(groups,ref_groups,universe,total,m);class_ok=True;group_count=len(groups)
            count=total;coverage_ok=True
            if keep:conditions=tuple(out);condition_ok=True
        count_ok=True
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
            assignments=cached if cached is not None else _search(i,relations,m,limits.tree.pattern,'hash_mrv');m.pay('witness',len(assignments))
            if len(assignments)!=count or len(set(assignments))!=count:raise _Invalid('expansion_cardinality_or_duplicate')
            out=[]
            for t in assignments:
                p=_selected(i,t,relations,by,names,m,'witness')
                if p!=_independent_selected(i,t,other,ref_by,names,m) or p.observed is None:raise _Invalid('independent_expanded_witness_mismatch')
                out.append(p.observed)
            m.pay('witness',len(out)*len(names)*(1+len(out).bit_length()));expanded=tuple(sorted(out,key=lambda p:p.subjects));expansion_ok=True
        if intent.include_conditions and not condition_ok:return finish('count_complete_conditions_deferred','condition_output_limit')
        return finish('complete_cutset_observed_count','exact_finite_observed_compatibility_only')
    except _Limit as e:
        return finish('count_complete_other_output_deferred' if count_ok else 'deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        decomp_ok=count_ok=coverage_ok=condition_ok=selected_ok=expansion_ok=class_ok=False
        return finish('refused',str(e))
