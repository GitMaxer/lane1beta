"""Finite typed observed compatibility count with explicit width≤2 order.

Exact bucket elimination and independent junction-tree bag message replay.
No global entity universe, new HKB fact, logical proof, identity or action.
"""
import sys
from dataclasses import dataclass
from itertools import product
from .observed_conjunctive import (PatternIntent,PatternBudget,PatternCost,_current,_slots,_project,
    _independent_project,_search,_Meter,_Limit,_Invalid)
from .observed_factorized import (_enumerate_stream,_independent_stream_count,_selected,_independent_selected)
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class TreewidthIntent:
    pattern:PatternIntent
    elimination_order:tuple[str,...]
    include_tables:bool=False
    selected_assignments:tuple[tuple[str,...],...]=()
    expand_all:bool=False
    def __post_init__(self):
        if type(self.pattern)is not PatternIntent or type(self.elimination_order)is not tuple or type(self.include_tables)is not bool or type(self.expand_all)is not bool or type(self.selected_assignments)is not tuple or len(self.selected_assignments)>1024 or self.expand_all and self.selected_assignments:
            raise ValueError('explicit bounded finite count/order required')
        names={v.name for v in self.pattern.variables}
        if not 2<=len(names)<=6 or len(self.elimination_order)!=len(names) or any(type(x)is not str or len(x)>1024 for x in self.elimination_order) or set(self.elimination_order)!=names:
            raise ValueError('exact distinct caller elimination order required')
        if any(type(x)is not tuple or len(x)!=len(names) or any(type(v)is not str or not v or len(v)>1024 for v in x) for x in self.selected_assignments) or len(set(self.selected_assignments))!=len(self.selected_assignments):
            raise ValueError('explicit bounded named assignment tuples required')

@dataclass(frozen=True)
class TreewidthBudget:
    pattern:PatternBudget=PatternBudget(max_rows=32768,max_patterns=8192)
    max_count:int=2**63-1
    max_table_cells:int=16384
    max_total_cells:int=98304
    max_output_cells:int=98304
    max_selected:int=1024
    def __post_init__(self):
        values=(self.max_count,self.max_table_cells,self.max_total_cells,self.max_output_cells,self.max_selected)
        if type(self.pattern)is not PatternBudget or any(type(x)is not int or x<0 for x in values) or self.max_count>2**63-1 or self.max_table_cells>16384 or self.max_total_cells>98304 or self.max_output_cells>98304 or self.max_selected>1024:
            raise ValueError('explicit bounded count/message/output limits required')

@dataclass(frozen=True)
class EliminationBag:
    variable:str
    separator:tuple[str,...]
    parent:int|None
    @property
    def members(self):return (self.variable,)+self.separator

@dataclass(frozen=True)
class SeparatorMessage:
    bag:int
    separator:tuple[str,...]
    entries:tuple[tuple[tuple[str,...],int],...]

@dataclass(frozen=True)
class TreewidthResult:
    owner:str
    generation:str
    context:str
    scope_version:str
    status:str
    reason:str
    method:str
    decomposition:tuple[EliminationBag,...]
    width:int|None
    pattern_count:int|None
    tables:tuple[SeparatorMessage,...]
    selected:tuple
    expanded_patterns:tuple
    slots:tuple
    current_edges:tuple
    decomposition_independently_verified:bool
    count_independently_verified:bool
    tables_independently_verified:bool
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
    @property
    def work_units(self):return self.cost.work_units

def _derive(i,order,m):
    adj={x:set() for x in order};pos={x:j for j,x in enumerate(order)}
    m.pay('identity',len(order)+len(i.atoms))
    for a in i.atoms:
        if a.left!=a.right:adj[a.left].add(a.right);adj[a.right].add(a.left)
    seen={order[0]};front=[order[0]]
    while front:
        x=front.pop();m.pay('identity',len(adj[x])+1)
        for y in adj[x]-seen:seen.add(y);front.append(y)
    if len(seen)!=len(order):raise _Invalid('disconnected_pattern_unsupported')
    bags=[]
    for j,x in enumerate(order):
        m.pay('identity',1+len(adj[x]));sep=tuple(sorted(adj[x],key=pos.get))
        if len(sep)>2:raise _Invalid('declared_order_induced_width_exceeds_two')
        parent=pos[sep[0]] if sep else None
        bags.append(EliminationBag(x,sep,parent))
        if len(sep)==2:
            a,b=sep;adj[a].add(b);adj[b].add(a)
        for y in sep:adj[y].remove(x)
        del adj[x]
    return tuple(bags)

def _verify_decomposition(i,order,bags,m):
    """Independent fill reconstruction, tree, atom coverage and RIP."""
    m.pay('verification',len(order)+len(i.atoms))
    if type(bags)is not tuple or len(bags)!=len(order):return False
    edges={frozenset((a.left,a.right)) for a in i.atoms if a.left!=a.right}
    pos={x:j for j,x in enumerate(order)};tree={j:set() for j in range(len(order))}
    for j,x in enumerate(order):
        m.pay('verification',1+len(edges));neighbors=set()
        for edge in edges:
            if x in edge:neighbors.update(edge-{x})
        sep=tuple(y for y in order[j+1:] if y in neighbors);m.pay('verification',len(order)-j)
        if len(neighbors)!=len(sep) or len(sep)>2:return False
        parent=pos[sep[0]] if sep else None
        if type(bags[j])is not EliminationBag or bags[j]!=EliminationBag(x,sep,parent):return False
        if parent is not None:
            if parent<=j:return False
            tree[j].add(parent);tree[parent].add(j)
        elif j!=len(order)-1:return False
        m.pay('verification',len(edges))
        edges={e for e in edges if x not in e}
        if len(sep)==2:edges.add(frozenset(sep))
    if edges:return False
    seen={0};front=[0]
    while front:
        j=front.pop();m.pay('verification',1+len(tree[j]))
        for y in tree[j]-seen:seen.add(y);front.append(y)
    if len(seen)!=len(bags) or sum(map(len,tree.values()))!=2*(len(bags)-1):return False
    for a in i.atoms:
        m.pay('verification',len(bags))
        # Atom is bucketed at earliest endpoint, not any earlier fill bag.
        j=min(pos[a.left],pos[a.right])
        if not {a.left,a.right}<=set(bags[j].members):return False
    for x in order:
        m.pay('verification',len(bags));containing={j for j,b in enumerate(bags) if x in b.members}
        if not containing:return False
        first=min(containing);seen={first};front=[first]
        while front:
            j=front.pop();m.pay('verification',1+len(tree[j]))
            for y in (tree[j]&containing)-seen:seen.add(y);front.append(y)
        if seen!=containing:return False
    return True

_BITS=sys.int_info.bits_per_digit
def _digits(n):return max(1,(n.bit_length()+_BITS-1)//_BITS)
def _mul(a,b,m,k):
    m.pay(k,_digits(a)*_digits(b));return a*b
def _add(a,b,m,k):
    m.pay(k,max(_digits(a),_digits(b)));return a+b

def _factor(a,pairs,pos,m,k):
    names=tuple(sorted({a.left,a.right},key=pos.get));table={};m.pay(k,len(pairs))
    for x,y in pairs:
        if a.left==a.right:
            if x!=y:raise _Invalid('nonself_pair_in_self_factor')
            key=(x,)
        else:key=(x,y) if names==(a.left,a.right) else (y,x)
        table[key]=1 # distinct observed pair, never source multiplicity
    return names,table

def _intersection(tables,m,k):
    if not tables:return None
    m.pay(k,len(tables));small=min(tables,key=len);other=tuple(x for x in tables if x is not small)
    out={}
    for key,value in small.items():
        m.pay(k);weight=value
        for t in other:
            m.pay(k);v=t.get(key,0)
            if not v:weight=0;break
            weight=_mul(weight,v,m,k)
        if weight:out[key]=weight
    return out

def _put(table,key,value,b,total,m,k):
    if key not in table and (len(table)>=b.max_table_cells or total+len(table)>=b.max_total_cells):
        raise _Limit('separator_table_cell_limit')
    table[key]=_add(table.get(key,0),value,m,k)

def _bucket_count(i,order,bags,rels,domains,b,m):
    pos={x:j for j,x in enumerate(order)}
    active=[_factor(a,p,pos,m,'index') for a,p in zip(i.atoms,rels)]
    tables=[];total_cells=0
    for bag in bags:
        x=bag.variable;sep=bag.separator;bucket=[];rest=[];m.pay('index',len(active))
        for factor in active:(bucket if x in factor[0] else rest).append(factor)
        if not bucket or set().union(*(set(scope) for scope,_ in bucket))!=set(bag.members):
            raise _Invalid('bucket_scope_does_not_match_verified_bag')
        unary=[];groups={y:[] for y in sep}
        for scope,table in bucket:
            m.pay('index')
            if scope==(x,):unary.append(table)
            elif len(scope)==2 and scope[0]==x and scope[1] in groups:groups[scope[1]].append(table)
            else:raise _Invalid('bucket_factor_scope_mismatch')
        u=_intersection(unary,m,'index');weights={}
        for y,factors in groups.items():
            pair=_intersection(factors,m,'index')
            if pair is None:raise _Invalid('missing_separator_factor')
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
        elif active:raise _Invalid('unexpected_independent_component')
    return tables[-1].get((),0),tuple(tables),total_cells

def _bag_replay(i,order,bags,rels,domains,b,m):
    """Separate exact junction-tree weighted bag enumerator and messages.
    Atom factors assigned to earliest endpoint's verified bag; every child
    message independently rederived, no producer bucket/table trusted.
    """
    pos={x:j for j,x in enumerate(order)};locals_=[[] for _ in bags];children=[[] for _ in bags]
    m.pay('independent_index',len(bags)+len(i.atoms))
    for a,pairs in zip(i.atoms,rels):locals_[min(pos[a.left],pos[a.right])].append(_factor(a,pairs,pos,m,'independent_index'))
    for j,bag in enumerate(bags):
        if bag.parent is not None:children[bag.parent].append(j)
    tables=[];total_cells=0
    for j,bag in enumerate(bags):
        factors=locals_[j]+[(bags[c].separator,tables[c]) for c in children[j]]
        names=bag.members;domain={x:set(domains[x]) for x in names};m.pay('independent_index',sum(map(len,domain.values()))+len(factors));constraints={x:[] for x in names}
        for scope,table in factors:
            if not 1<=len(scope)<=2 or any(x not in domain for x in scope):raise _Invalid('independent_bag_factor_scope')
            m.pay('independent_index',len(table))
            if len(scope)==1:
                x=scope[0];support={k[0] for k in table};constraints[x].append((None,support,None))
            else:
                x,y=scope;lr={};rl={}
                for a,c in table:
                    lr.setdefault(a,set()).add(c);rl.setdefault(c,set()).add(a)
                m.pay('independent_index',len(lr)+len(rl))
                constraints[x].append((y,set(lr),rl));constraints[y].append((x,set(rl),lr))
        assignment={};out={}
        def visit():
            if len(assignment)==len(names):
                weight=1;m.pay('independent_join',len(factors))
                for scope,table in factors:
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
                    m.pay('independent_join')
                    parts.append(index.get(assignment[y],frozenset()) if y is not None and y in assignment else support)
                m.pay('independent_join',len(parts));current=parts[0]
                for part in parts[1:]:
                    m.pay('independent_join',min(len(current),len(part)));current=current&part
                    if not current:break
                key=(len(current),-len(parts),x)
                if best is None or key<best[0]:best=(key,current)
            x=best[0][2]
            for value in best[1]:
                m.pay('independent_join');assignment[x]=value;visit();del assignment[x]
        visit();total_cells+=len(out);tables.append(out)
    return tables[-1].get((),0),tuple(tables),total_cells

def read_treewidth_count(binding,world,intent,*,budget,method='bucket',limits=TreewidthBudget(),slot_intake='generic'):
    if type(slot_intake)is not str or slot_intake not in ('generic','compact_depth_one'):raise ValueError('explicit finite slot intake mode')
    if type(intent)is not TreewidthIntent or type(limits)is not TreewidthBudget or method not in ('bucket','stream_hash') or method=='stream_hash' and intent.include_tables or type(budget)is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit bounded width≤2 finite count intent required')
    i=intent.pattern;order=intent.elimination_order;names=tuple(v.name for v in i.variables);m=_Meter(budget);reserve=False
    bags=();width=None;count=None;tables=();selected=();expanded=();slots=();edges=();cells=0
    decomp_ok=count_ok=tables_ok=selected_ok=expansion_ok=False
    def finish(status,reason):
        nonlocal reserve,decomp_ok,count_ok,tables_ok,selected_ok,expansion_ok
        current=False
        if reserve:
            m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,world,i)
        if not current:
            if count_ok:status,reason='refused','final_current_pin_mismatch'
            decomp_ok=count_ok=tables_ok=selected_ok=expansion_ok=False
        return TreewidthResult(i.owner,i.generation,i.context,i.scope_version,status,reason,method,
            bags if decomp_ok else (),width if decomp_ok else None,count if count_ok else None,tables if count_ok and tables_ok else (),
            selected if count_ok and selected_ok else (),expanded if count_ok and expansion_ok else (),slots if count_ok else (),edges if count_ok else (),
            decomp_ok,count_ok,tables_ok,selected_ok,expansion_ok,current,cells if count_ok else 0,PatternCost(**m.c))
    try:
        m.pay('identity',4)
        if not _current(binding,world,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        bags=_derive(i,order,m)
        if not _verify_decomposition(i,order,bags,m):raise _Invalid('independent_width_tree_or_running_intersection_mismatch')
        decomp_ok=True;width=max(len(b.separator) for b in bags)
        m.pay('identity',sum(len(v.subjects)*(2+len(v.subjects).bit_length()) for v in i.variables))
        domains={v.name:tuple(sorted(v.subjects)) for v in i.variables};domain_sets={x:set(v) for x,v in domains.items()}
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
        cached=None
        if method=='bucket':
            count,producer,cells=_bucket_count(i,order,bags,relations,domains,limits,m)
            ref,check,ref_cells=_bag_replay(i,order,bags,other,domains,limits,m)
            m.pay('independent_join',1+len(bags)+sum(len(t)*(1+len(bag.separator)) for t,bag in zip(producer,bags)))
            if count!=ref or producer!=check or cells!=ref_cells:raise _Invalid('independent_separator_table_or_count_mismatch')
        else:
            count,_,_,cached=_enumerate_stream(i,(),(),relations,limits,m,False,intent.expand_all)
            ref=_independent_stream_count(i,other,limits,m);m.pay('independent_join')
            if count!=ref:raise _Invalid('independent_stream_count_mismatch')
        if count>limits.max_count:raise _Limit('count_limit')
        count_ok=True
        if intent.include_tables:
            if cells<=limits.max_output_cells:
                out=[]
                for j,(bag,table) in enumerate(zip(bags,producer)):
                    m.pay('witness',len(table)*(1+len(bag.separator)+len(table).bit_length()))
                    entry=SeparatorMessage(j,bag.separator,tuple(sorted(table.items())))
                    m.pay('witness',len(check[j])*(1+len(bag.separator)+len(check[j]).bit_length()))
                    if entry.entries!=tuple(sorted(check[j].items())):raise _Invalid('independent_output_table_mismatch')
                    out.append(entry)
                tables=tuple(out);tables_ok=True
            else:return finish('count_complete_tables_deferred','table_output_limit')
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
            if count>limits.pattern.max_patterns:return finish('count_complete_expansion_deferred','pattern_output_limit')
            assignments=cached if cached is not None else _search(i,relations,m,limits.pattern,'hash_mrv')
            m.pay('witness',len(assignments))
            if len(assignments)!=count or len(set(assignments))!=count:raise _Invalid('expansion_cardinality_or_duplicate')
            out=[]
            for t in assignments:
                p=_selected(i,t,relations,by,names,m,'witness')
                if p!=_independent_selected(i,t,other,ref_by,names,m) or p.observed is None:raise _Invalid('independent_expanded_witness_mismatch')
                out.append(p.observed)
            m.pay('witness',len(out)*len(names)*(1+len(out).bit_length()))
            expanded=tuple(sorted(out,key=lambda p:p.subjects));expansion_ok=True
        return finish('complete_width2_observed_count','exact_finite_observed_compatibility_only')
    except _Limit as e:
        return finish('count_complete_other_output_deferred' if count_ok else 'deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        decomp_ok=count_ok=tables_ok=selected_ok=expansion_ok=False
        return finish('refused',str(e))
