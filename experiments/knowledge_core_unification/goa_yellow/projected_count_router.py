"""Detached count-only policy over same-call independently verified projections.

The read_projected_count function is a narrow source-derived copy of frozen
observed_cutset.py SHA8461247e. Both exact count engines and verification
unchanged; no caller-provided projections, cache, source identity or facts.
"""
from dataclasses import dataclass,replace
from itertools import product,zip_longest
from math import prod
from .observed_cutset_pre_deterministic import (CutsetIntent,CutsetBudget,CutsetResult,ConditionCount,
    _derive_forest,_verify_forest,_prepare,_prepare_independent,_verify_prepared_once,
    _condition_keys,_condition,_condition_bucket,_condition_bag,_residual_stream,
    _class_key,_reference_class_key,_signature_entries,_ClassResult,_verify_classes,
    _add)
from .observed_conjunctive import (PatternCost,_current,_slots,_project,
    _independent_project,_search,_Meter,_Limit,_Invalid,_semijoin,_index)
from .observed_factorized import (_enumerate_stream,_independent_stream_count,
    _selected,_independent_selected,_bounded_count,FactorBlock)
from .law_catalog import MAX_WORK
FIXED=('condition_bucket','condition_stream','direct_stream','condition_grouped')
ADAPTIVE=('auto_density','auto_class','auto_bound','auto_support')
@dataclass(frozen=True)
class Decision:
    method:str
    reason:str
    pair_count:int
    pair_universe:int
    class_upper:int|None=None
    direct_upper:int|None=None
    grouped_floor:int|None=None
    support_product:int|None=None
@dataclass(frozen=True)
class ProjectedCountResult:
    requested_method:str
    selected_method:str
    decision:Decision|None
    selection_work:int
    shared_preparation_work:int
    shared_front_work:int
    result:CutsetResult
    @property
    def work_units(self):return self.result.work_units

def _direct_meter_bound(i,domains,rels,m):
    """Conservative upper of *logical work* of existing stream pair only.

    Actual count certificate remains mandatory. MRV producer branching bounded
    by smallest domain root and max cross-edge degree for connected graph;
    independent static order has exact one-pass projected support domains.
    All arithmetic/search over <=6 declared variables, no outcome value used.
    """
    ns=tuple(domains);n=len(ns);A=len(i.atoms);d={x:len(v) for x,v in domains.items()};D=max(d.values())
    support={x:set(v) for x,v in domains.items()};m.pay('projection',sum(d.values())+n+A)
    side={x:[] for x in ns};edge={x:set() for x in ns};maxdegree=0;P=0
    for a,r in zip(i.atoms,rels):
        lr={};rl={};m.pay('projection',1+3*len(r))
        for x,y in r:
            lr[x]=lr.get(x,0)+1;rl[y]=rl.get(y,0)+1
        L,R=a.left,a.right;P+=len(r)
        m.pay('projection',len(support[L])+len(support[R])+len(lr)+len(rl))
        support[L].intersection_update(lr);support[R].intersection_update(rl)
        dl=max(lr.values(),default=0);dr=max(rl.values(),default=0)
        side[L].append((R,dr));side[R].append((L,dl))
        if L!=R:
            edge[L].add(R);edge[R].add(L);maxdegree=max(maxdegree,dl,dr)
    # Semijoin can shrink at most sum declared members over all rounds;
    # every whole round charged at most full initial pair/domain inventory.
    m.pay('projection',n+A)
    sj=sum(d.values())+(sum(d.values())+1)*sum(1+len(r)+d[a.left]+d[a.right] for a,r in zip(i.atoms,rels))
    reach={ns[0]}
    for _ in ns:
        for x in tuple(reach):m.pay('projection',1+len(edge[x]));reach.update(edge[x])
    branches=[min(d.values())]+[min(D,maxdegree) if len(reach)==n else D]*(n-1)
    # At every non-leaf producer: scan names, <=2A neighbor scans,
    # part counts <=n+2A, intersections <=2A*D, each child charged1.
    levels=1;prod_join=0;per=2*n+4*A+2*A*D
    for B in branches:
        m.pay('projection');prod_join+=levels*per;levels*=B;prod_join+=levels
    prod_join+=levels
    producer=sj+P+n+A+prod_join
    # Independent verifier exact (independent of insertion order) support
    # domains and static sorted order; bound candidate minimum by each
    # already-assigned neighbor's maximum conditional degree.
    m.pay('projection',n*(1+n.bit_length()))
    order=tuple(sorted(ns,key=lambda x:(len(support[x]),-len(side[x]),x)))
    assignment=set();levels=1;ver_join=0
    for x in order:
        m.pay('projection',1+len(side[x]));degs=[k for y,k in side[x] if y in assignment]
        B=min([len(support[x]),*degs]);parts=1+len(degs)
        ver_join+=levels*(len(side[x])+parts);levels*=B;ver_join+=levels*parts
        assignment.add(x)
    ver_join+=levels
    # Independent index does original domain construction, pair index scan,
    # support intersection, order sort; one final comparison charge.
    verifier=sum(d.values())+P+sum(d[a.left]+d[a.right] for a in i.atoms)+n*(1+n.bit_length())+ver_join+1
    return producer+verifier

def _decide(policy,i,cutset,order,bags,domains,relations,other,universe,m):
    # All projections have already been independently compared in same call.
    m.pay('projection',len(i.atoms)+len(domains));P=sum(map(len,relations))
    C=sum(len(domains[a.left])*(1 if a.left==a.right else len(domains[a.right])) for a in i.atoms)
    cart=prod(map(len,domains.values()))
    if any(not r for r in relations):return Decision('direct_stream','empty_observed_pair_factor',P,C),None,0
    # Direct lower density and declaration-only small bound, no full graph claim.
    if policy=='auto_support':
        mark=m.work;semi=_semijoin(i,relations,m);sw=m.work-mark
        m.pay('projection',len(domains));remaining=prod(map(len,semi[0].values())) if semi[1] else 0
        choose='direct_stream' if not semi[1] or P*4<=C or remaining<=4096 and 2*remaining<cart else 'condition_grouped'
        return Decision(choose,'exact_current_semijoin_support_heuristic',P,C,support_product=remaining),('semijoin',semi),sw
    if policy=='auto_density':
        choose='direct_stream' if P*4<=C or (cart<=4096 and 2*P<C) else 'condition_grouped'
        return Decision(choose,'exact_projected_density_heuristic',P,C),None,0
    direct_upper=None;floor=None
    if policy=='auto_bound':
        direct_upper=_direct_meter_bound(i,domains,relations,m)
        # Each grouped condition necessarily charges coverage comparison
        # and producer/reference condition construction before any table work.
        floor=universe*(1+len(cutset)+2*(len(cutset)+len(i.atoms)))
        if direct_upper<=floor and direct_upper<=m.rem:
            return Decision('direct_stream','certified_direct_meter_upper_le_grouped_floor',P,C,None,direct_upper,floor),None,0
    if P*4<=C:
        return Decision('direct_stream','low_exact_projected_density',P,C,None,direct_upper,floor),None,0
    # Build exactly once and use this independently qualified preparation
    # in grouped engine if selected. If direct selected, charge wasted work.
    mark=m.work
    producer=_prepare(i,cutset,order,relations,m);verifier=_prepare_independent(i,cutset,order,other,m)
    crossing,constant,factor_count=_verify_prepared_once(producer,verifier,m)
    prep=(producer,verifier,crossing,constant,factor_count);prepwork=m.work-mark
    # For each cutset variable, exact crossing unary signature. Product of
    # unique per-variable signatures bounds valid equivalence classes;
    # guards may discard keys. Invalid guard keys remain singleton later.
    # This is structural indicator only, not provenance or source identity.
    U=1
    for x in cutset:
        atom_rows=[f[3] for f in producer if f[0]=='cross' and f[1]==x]
        m.pay('projection',len(producer));keys=set()
        for v in domains[x]:
            rows=[]
            for ix in atom_rows:
                tab=ix.get(v,{});m.pay('projection',1+2*len(tab));rows.append(frozenset(tab.items()))
            m.pay('projection',1+len(rows));keys.add(tuple(rows))
        U*=len(keys)
    # Strong duplication or dense join => grouped. Otherwise exact
    # low-to-mid overall density and small declaration may favor direct.
    choose='direct_stream' if 2*U>universe and 2*P<C and cart<=65536 else 'condition_grouped'
    if policy=='auto_bound' and direct_upper is not None and direct_upper<=m.rem and choose=='condition_grouped' and floor is not None and direct_upper<=floor:
        choose='direct_stream'
    why='exact_crossing_class_upper_density_heuristic'
    return Decision(choose,why,P,C,U,direct_upper,floor),prep,prepwork

def _stream_prepared(i,sep,free,rels,b,m,want_blocks,collect_assignments=False,*,_internal_semijoin):
    """Strong streaming exact-MRV hash baseline for same requested count.
    No intermediate Cartesian table or complete tuple output for count-only.
    Optional canonical block aggregation from observed compatible assignments.
    """
    domains,possible=_internal_semijoin
    if not possible:return 0,(),want_blocks,() if collect_assignments else None
    idx=_index(i,rels,domains,m,False);names=tuple(v.name for v in i.variables);inc={x:[] for x in names}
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
                if y in assignment:parts.append(index.get(assignment[y],frozenset()))
            m.pay('join',len(parts));current=parts[0]
            for p in parts[1:]:
                m.pay('join',min(len(current),len(p)));current=current&p
                if not current:break
            candidate=(len(current),-len(parts),x,current)
            if best is None or candidate[:3]<best[:3]:best=candidate
        _,_,x,values=best
        # Order need not be sorted for count or canonical final aggregation.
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


def read_projected_count(binding,world,intent,*,budget,method='condition_bucket',limits=CutsetBudget()):
    if type(intent)is not CutsetIntent or type(limits)is not CutsetBudget or type(method)is not str or method not in FIXED+ADAPTIVE or intent.include_conditions or intent.selected_assignments or intent.expand_all or type(budget)is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit bounded cutset count intent required')
    i=intent.pattern;cutset=intent.cutset;order=intent.residual_order;names=tuple(v.name for v in i.variables);m=_Meter(budget);reserve=False
    bags=();width=None;count=None;conditions=();selected=();expanded=();slots=();edges=();cells=0;universe=checked=bad_guards=0
    decomp_ok=count_ok=coverage_ok=condition_ok=selected_ok=expansion_ok=class_ok=False
    group_count=reused=residual_computations=conceptual_cells=0
    requested=method;selection_work=0;decision=None;prep=None;preparation_work=0;front_work=0
    def finish(status,reason):
        nonlocal reserve,decomp_ok,count_ok,coverage_ok,condition_ok,selected_ok,expansion_ok,class_ok
        current=False
        if reserve:
            m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,world,i)
        if not current:
            if count_ok:status,reason='refused','final_current_pin_mismatch'
            decomp_ok=count_ok=coverage_ok=condition_ok=selected_ok=expansion_ok=class_ok=False
        result=CutsetResult(i.owner,i.generation,i.context,i.scope_version,status,reason,method,cutset,order,
            bags if decomp_ok else (),width if decomp_ok else None,universe if decomp_ok else 0,checked if coverage_ok else 0,bad_guards if coverage_ok else 0,count if count_ok else None,
            conditions if count_ok and condition_ok else (),selected if count_ok and selected_ok else (),expanded if count_ok and expansion_ok else (),slots if count_ok else (),edges if count_ok else (),
            decomp_ok,count_ok,coverage_ok,condition_ok,selected_ok,expansion_ok,current,cells if count_ok else 0,PatternCost(**m.c),
            class_membership_independently_verified=class_ok and count_ok,group_count=group_count if class_ok and count_ok else 0,
            reused_conditions=reused if class_ok and count_ok else 0,residual_computations=residual_computations if count_ok else 0,conceptual_message_cells=conceptual_cells if count_ok else 0)
        return ProjectedCountResult(requested,method,decision if current else None,selection_work,preparation_work,front_work,result)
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
        views,variables,roles=_slots(binding,world,i,limits.tree.pattern,m)
        relations,slots,edges=_project(i,views,variables,roles,m)
        other,check_slots=_independent_project(i,views,variables,roles,m)
        m.pay('independent_projection',len(slots)+sum(map(len,relations))+sum(len(v.edges) for v in views))
        if relations!=other or slots!=check_slots or edges!=tuple(e for v in views for e in v.edges):raise _Invalid('independent_relation_projection_mismatch')
        front_work=m.work
        if requested in ADAPTIVE:
            mark=m.work
            try:
                decision,prep,preparation_work=_decide(requested,i,cutset,order,bags,domains,relations,other,universe,m)
                method=decision.method
            finally:selection_work=m.work-mark-preparation_work
        cached=None
        if method=='direct_stream':
            count,_,_,cached=_stream_prepared(i,(),(),relations,limits,m,False,intent.expand_all,_internal_semijoin=prep[1]) if prep is not None and prep[0]=="semijoin" else _enumerate_stream(i,(),(),relations,limits,m,False,intent.expand_all)
            ref=_independent_stream_count(i,other,limits,m);m.pay('independent_join')
            if count!=ref:raise _Invalid('independent_direct_count_mismatch')
        else:
            if prep is None or prep[0]=="semijoin":
                producer=_prepare(i,cutset,order,relations,m);verifier=_prepare_independent(i,cutset,order,other,m)
                crossing,constant,factor_count=_verify_prepared_once(producer,verifier,m)
            else:producer,verifier,crossing,constant,factor_count=prep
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
