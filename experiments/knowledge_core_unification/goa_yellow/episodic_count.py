"""Finite exact current count with disjoint same-call partition episodes.

Attribute order is a computational choice only. Independently exact count of
each caller-declared root value; every value covered exactly once. No HKB
write, second memory, public partial count or cross-query state.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from .observed_cutset import (CutsetIntent,CutsetBudget,_derive_forest,_verify_forest)
from .observed_conjunctive import (_Meter,_Limit,_Invalid,_current,_slots,_project,
                                    _independent_project,_semijoin,_index,PatternCost)
from .law_catalog import MAX_WORK
MODES=('mrv','domain','connected','root_support')
POLICIES=(*MODES,'root_lookahead','online','online_normalized')
@dataclass(frozen=True)
class Episode:
    ordinal:int
    mode:str
    producer_work:int
    verifier_work:int
    policy_work:int
@dataclass(frozen=True)
class EpisodicCount:
    owner:str
    generation:str
    context:str
    scope_version:str
    status:str
    reason:str
    policy:str
    partition_variable:str
    partition_universe:int
    verified_partitions:int
    count:int|None
    slots:tuple
    current_edges:tuple
    episodes:tuple[Episode,...]
    current_pin_verified:bool
    count_independently_verified:bool
    cost:PatternCost
    shared_setup_work:int
    final_work:int
    logical_proof:bool=False
    global_fact_completeness:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _ordered(values,m,category):
    m.pay(category,len(values)*(1+len(values).bit_length()));return tuple(sorted(values))

def _prod_setup(i,rels,m,root):
    domains,possible=_semijoin(i,rels,m)
    names=tuple(v.name for v in i.variables)
    inc={x:[] for x in names}
    if not possible:return domains,False,inc
    idx=_index(i,rels,domains,m,False);m.pay('index',len(names)+len(i.atoms))
    for j,a in enumerate(i.atoms):
        inc[a.left].append((a.right,idx[j][1]));inc[a.right].append((a.left,idx[j][0]))
    return domains,True,inc

def _ref_setup(i,rels,m):
    names=tuple(v.name for v in i.variables);domains={v.name:set(v.subjects) for v in i.variables}
    m.pay('independent_index',sum(map(len,domains.values())));side={x:[] for x in names}
    for a,pairs in zip(i.atoms,rels):
        lr={};rl={};m.pay('independent_index',len(pairs))
        for x,y in pairs:
            lr.setdefault(x,set()).add(y);rl.setdefault(y,set()).add(x)
        m.pay('independent_index',len(domains[a.left])+len(domains[a.right]))
        domains[a.left].intersection_update(lr);domains[a.right].intersection_update(rl)
        side[a.left].append((a.right,rl));side[a.right].append((a.left,lr))
    m.pay('independent_index',len(names)*(1+len(names).bit_length()))
    order=tuple(sorted(names,key=lambda x:(len(domains[x]),-len(side[x]),x)))
    return domains,side,order

def _parts(x,assignment,domains,inc,m,category='join'):
    p=[domains[x]]
    for y,index in inc[x]:
        m.pay(category)
        if y in assignment:p.append(index.get(assignment[y],frozenset()))
    m.pay(category,len(p));return p

def _intersect(parts,m,category='join'):
    current=parts[0]
    for p in parts[1:]:
        m.pay(category,min(len(current),len(p)));current=current&p
        if not current:break
    return current

def _root_sizes(names,root,value,domains,inc,m):
    a={root:value};out={}
    for x in names:
        if x==root:continue
        m.pay('index');out[x]=len(_intersect(_parts(x,a,domains,inc,m,'index'),m,'index'))
    return out

def _static_order(names,root,domains,inc,mode,m,sizes=None):
    if mode=='domain':
        other=[x for x in names if x!=root];m.pay('index',len(other)*(1+len(other).bit_length()))
        return tuple(sorted(other,key=lambda x:(len(domains[x]),-len(inc[x]),x)))
    assert mode in ('connected','root_support')
    left=set(names)-{root};seen={root};out=[]
    while left:
        best=None
        m.pay('index',len(left)*(1+len(left).bit_length()))
        for x in sorted(left):
            m.pay('index',2+len(inc[x]))
            n=sum(y in seen for y,_ in inc[x])
            d=sizes[x] if sizes is not None else len(domains[x])
            key=(not n,d,-n,-len(inc[x]),x)
            if best is None or key<best:best=key
        x=best[-1];out.append(x);left.remove(x);seen.add(x)
    return tuple(out)

def _root_lookahead_order(names,root,value,domains,inc,m):
    a={root:value};current={root:{value}};sizes={}
    for x in names:
        if x==root:continue
        m.pay('index');current[x]=_intersect(_parts(x,a,domains,inc,m,'index'),m,'index')
        sizes[x]=len(current[x])
    # Exact visible pair cardinalities in current root-conditioned domains.
    # Average fanout is a work heuristic, not a proof or probability.
    means={}
    for x in sizes:
        for y,index in inc[x]:
            if y==x:continue
            m.pay('index',1+len(current[y]));n=0
            for v in current[y]:
                rows=index.get(v,frozenset());m.pay('index',1+min(len(rows),len(current[x])));n+=len(rows&current[x])
            d=max(1,len(current[y]));q=(n+d-1)//d
            means[x,y]=min(means.get((x,y),q),q)
    left=set(sizes);seen={root};out=[]
    while left:
        m.pay('index',len(left)*(1+len(left).bit_length()));best=None
        for x in sorted(left):
            m.pay('index',1+len(inc[x]));vals=[means[x,y] for y,_ in inc[x] if y in seen and (x,y) in means]
            b=min([sizes[x],*vals]);key=(b,not vals,-len(vals),sizes[x],x)
            if best is None or key<best:best=key
        x=best[-1];out.append(x);left.remove(x);seen.add(x)
    return tuple(out)

def _producer_partition(names,root,value,domains,possible,inc,order,m,limit):
    m.pay('join',2)
    if not possible or value not in domains[root]:return 0
    a={root:value};count=0
    def visit(depth):
        nonlocal count
        if depth==len(names)-1:
            m.pay('join');count+=1
            if count>limit:raise _Limit('count_limit')
            return
        if order is None:
            best=None;xs=None
            for x in names:
                m.pay('join')
                if x in a:continue
                parts=_parts(x,a,domains,inc,m);cur=_intersect(parts,m)
                key=(len(cur),-len(parts),x)
                if best is None or key<best:best=key;xs=cur
            x=best[-1]
        else:
            x=order[depth];m.pay('join');xs=_intersect(_parts(x,a,domains,inc,m),m)
        for v in _ordered(xs,m,'join'):
            m.pay('join');a[x]=v;visit(depth+1);del a[x]
    visit(0);return count

def _reference_partition(root,value,domains,side,order,m,limit):
    """Independent literal static-order membership enumeration, not MRV."""
    m.pay('independent_join',2)
    if value not in domains[root]:return 0
    vals={root:value};count=0;other_order=tuple(x for x in order if x!=root)
    m.pay('independent_join',len(order))
    def visit(d):
        nonlocal count
        if d==len(other_order):
            m.pay('independent_join');count+=1
            if count>limit:raise _Limit('count_limit')
            return
        x=other_order[d];parts=[domains[x]]
        for y,index in side[x]:
            m.pay('independent_join')
            if y in vals:parts.append(index.get(vals[y],frozenset()))
        m.pay('independent_join',len(parts))
        small=min(parts,key=len);other=tuple(p for p in parts if p is not small)
        for v in _ordered(small,m,'independent_join'):
            m.pay('independent_join');ok=True
            for p in other:
                m.pay('independent_join')
                if v not in p:ok=False;break
            if ok:vals[x]=v;visit(d+1)
        vals.pop(x,None)
    visit(0);return count

def _policy(policy,ordinal,history,possible,partition_count,m,scale):
    if policy in MODES or policy=='root_lookahead':return policy
    # Deliberately small deterministic within-call exploration. Feedback only
    # accepted after separate exact partition count, no result value.
    if not possible or partition_count<len(MODES)+2:
        m.pay('index');return 'connected'
    m.pay('index',1+len(MODES))
    for x in MODES:
        if not history[x]:return x
    # Revisit poorly sampled orders only in longer panels, fixed schedule.
    if ordinal>=8 and ordinal%5==4:
        return min(MODES,key=lambda x:(len(history[x]),MODES.index(x)))
    def score(x):
        data=history[x];m.pay('index',len(data))
        if policy=='online_normalized':return Fraction(sum((cost*1024)//s for cost,s in data),len(data))
        return Fraction(sum(cost for cost,_ in data),len(data))
    return min(MODES,key=lambda x:(score(x),MODES.index(x)))

def read_episodic_count(binding,world,intent,*,budget,policy,partition_variable,limits=CutsetBudget()):
    if type(intent)is not CutsetIntent or type(limits)is not CutsetBudget or type(policy)is not str or policy not in POLICIES or type(partition_variable)is not str or partition_variable not in intent.cutset or intent.include_conditions or intent.selected_assignments or intent.expand_all or type(budget)is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit bounded count-only caller cutset partition required')
    i=intent.pattern;root=partition_variable;m=_Meter(budget);reserve=False
    valid=False;episodes=[];slots=();edges=();count=None;universe=0;setup=final=0
    def finish(status,reason):
        nonlocal reserve,valid,final
        current=False
        if reserve:
            m.cap+=4;m.pay('identity',4);final+=4;reserve=False;current=_current(binding,world,i)
        if not current:
            if valid:status,reason='refused','final_current_pin_mismatch'
            valid=False
        return EpisodicCount(i.owner,i.generation,i.context,i.scope_version,status,reason,policy,root,universe,len(episodes) if current else 0,count if valid else None,slots if valid else (),edges if valid else (),tuple(episodes) if current else (),current,valid,PatternCost(**m.c),setup,final)
    try:
        m.pay('identity',4)
        if not _current(binding,world,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        bags=_derive_forest(i,intent.cutset,intent.residual_order,m)
        if not _verify_forest(i,intent.cutset,intent.residual_order,bags,m):raise _Invalid('independent_residual_forest_or_rip_mismatch')
        names=tuple(v.name for v in i.variables);m.pay('identity',sum(len(v.subjects)*(2+len(v.subjects).bit_length()) for v in i.variables))
        declared={v.name:tuple(sorted(v.subjects)) for v in i.variables}
        if prod(len(declared[x]) for x in intent.cutset)>limits.max_condition_assignments:raise _Limit('cutset_assignment_limit')
        # Both independent actual projections: complete original facts, sources,
        # exact request scope and raw slot closure all reverified.
        views,variables,roles=_slots(binding,world,i,limits.tree.pattern,m)
        rels,slots,edges=_project(i,views,variables,roles,m)
        ref,check_slots=_independent_project(i,views,variables,roles,m)
        m.pay('independent_projection',len(slots)+sum(map(len,rels))+sum(len(v.edges) for v in views))
        if rels!=ref or slots!=check_slots or edges!=tuple(e for v in views for e in v.edges):raise _Invalid('independent_relation_projection_mismatch')
        domains,possible,inc=_prod_setup(i,rels,m,root);rd,side,ref_order=_ref_setup(i,ref,m)
        # Independent declared partition coverage, not semijoin-reduced keys.
        expected=set(next(v.subjects for v in i.variables if v.name==root));keys=declared[root]
        m.pay('independent_join',len(expected)+len(keys));universe=len(keys)
        if len(expected)!=universe or set(keys)!=expected:raise _Invalid('partition_domain_mismatch')
        static={}
        if possible:
            for mode in ('domain','connected'):
                if policy==mode or policy.startswith('online'):static[mode]=_static_order(names,root,domains,inc,mode,m)
        setup=m.work;seen=set();total=check=0;history={x:[] for x in MODES}
        for ordinal,value in enumerate(keys):
            mark=m.work;m.pay('independent_join',2)
            if value not in expected or value in seen:raise _Invalid('duplicate_or_foreign_partition')
            sizes=None;scale=1
            if possible and value in domains[root] and policy=='online_normalized':
                sizes=_root_sizes(names,root,value,domains,inc,m);m.pay('index',len(sizes));scale=max(1,prod(sizes.values()))
            eligible=possible and value in domains[root]
            mode=_policy(policy,ordinal,history,eligible,universe,m,scale)
            order=None
            if possible and value in domains[root]:
                if mode=='root_support':
                    if sizes is None:sizes=_root_sizes(names,root,value,domains,inc,m)
                    order=_static_order(names,root,domains,inc,'root_support',m,sizes)
                elif mode=='root_lookahead':order=_root_lookahead_order(names,root,value,domains,inc,m)
                elif mode!='mrv':order=static[mode]
            pw=m.work-mark;mark=m.work
            q=_producer_partition(names,root,value,domains,possible,inc,order,m,limits.max_count)
            producer=m.work-mark;mark=m.work
            r=_reference_partition(root,value,rd,side,ref_order,m,limits.max_count)
            verifier=m.work-mark
            m.pay('independent_join',4)
            if q!=r:raise _Invalid('independent_partition_count_mismatch')
            total+=q;check+=r
            if total>limits.max_count or check>limits.max_count:raise _Limit('count_limit')
            seen.add(value)
            feedback=policy.startswith('online') and eligible
            if feedback:
                m.pay('index',2);history[mode].append((producer+pw,scale))
            episodes.append(Episode(ordinal,mode,producer,verifier,pw+(2 if feedback else 0)+4))
        mark=m.work;m.pay('independent_join',len(seen)+len(expected)+2)
        if seen!=expected or len(episodes)!=universe or total!=check:raise _Invalid('partition_coverage_or_total_mismatch')
        final=m.work-mark;count=total;valid=True
        return finish('complete_episodic_observed_count','exact_finite_partition_count_only')
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        valid=False;return finish('refused',str(e))
