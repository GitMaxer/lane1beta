"""Actual HKB complete multi-root finite observation-source sensitivity."""
from dataclasses import replace
from itertools import product
import random
from .test_multi_root_regular import hc
from .benchmark_recursive_reasoning import FULL,S,fixture
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .test_regular_insertion_impact import raw
from .multi_root_source_sensitivity import certified_multi_root_source_sensitivity,verify_multi_root_source_sensitivity,selected_source_witness
OWNER='source-sensitivity'

def solve(b,w,qs,laws,labels,method='reverse',policy='observations_only',cap=1000000):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);a=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy=policy,method=method,total_work_units=cap,budget=FULL);return a,p

def oracle(h,w,qs,laws,labels,policy):
    # Detached actual original rows only; no generated source or proof. For
    # optional declared-source filter disable rule but preserve intensional
    # role classification by computing literal unfiltered declaration index.
    from collections import defaultdict
    out=[]
    heads={l.head for l in laws}
    for i,label in enumerate(labels):
        n=h.Map(w.entities,w.roles,tuple(f for f in w.facts if f.scope!=S or f.source!=label));obs=defaultdict(set)
        for f in n.facts:
            if f.scope==S:obs[f.subject,f.role].add(f.obj)
        by=defaultdict(list)
        for l in laws:
            if policy=='observations_only' or label not in l.sources:by[l.head].append(l)
        oo=[]
        for q in qs:
            root=q.subject,q.predicate;seen={root};todo=[root];values=set()
            while todo:
                a,p=todo.pop();values.update(obs[a,p])
                for l in by[p]:
                    if l.guard and l.guard[1] not in obs[a,l.guard[0]]:continue
                    rec=l.path[-1] in heads;prefix=l.path[:-1] if rec else l.path;front={a}
                    for pred in prefix:front={v for u in front for v in obs[u,pred]}
                    if rec:
                        for v in front:
                            k=v,l.path[-1]
                            if k not in seen:seen.add(k);todo.append(k)
                    else:values.update(front)
            direct=obs[root];oo.append({v:'observed' if v in direct else 'conditional_law' for v in values})
        out.append(oo)
    return tuple(tuple(tuple(sorted(out[j][i].items())) for j in range(len(labels))) for i in range(len(qs)))

def sem(r):return tuple(tuple(tuple((v.object,'observed' if v.observed>>j&1 else 'conditional_law') for v in q.values if (v.observed|v.conditional)>>j&1) for j in range(len(r.labels))) for q in r.outcomes)

def check(h,b,w,qs,laws,labels,policy='observations_only',methods=('reverse','scenario_reverse','scenario_forward','root_scalar')):
    exp=oracle(h,w,qs,laws,labels,policy);out=[]
    for m in methods:
        a,p=solve(b,w,qs,laws,labels,m,policy);assert a.complete,(m,a.reason);assert sem(a.result)==exp,(m,sem(a.result),exp)
        assert verify_multi_root_source_sensitivity(b,w,p,qs,laws,a.result,labels=labels,policy=policy,total_work_units=1000000,budget=FULL).ok
        assert not a.result.source_authority and not a.result.hkb_support_qualified and not a.execution_permitted and not a.write_permitted
        for i,q in enumerate(qs):
            for j,label in enumerate(labels):
                for v,status in exp[i][j]:
                    z=selected_source_witness(a.result,q,v,label,total_work_units=100000);assert z.complete,z.reason
                    assert z.steps[0].state.subject==q.subject and z.steps[0].state.predicate==q.predicate
                    assert (z.steps[0].production is None)==(status=='observed')
                    for g in z.steps:
                        if g.observed:assert g.observed.source!=label
                        for hop in (*g.hops,*((g.guard,) if g.guard else ())):assert hop.receipts[0].source!=label
                for v in a.result.outcomes[i].values:
                    if v.object not in dict(exp[i][j]):assert not selected_source_witness(a.result,q,v.object,label,total_work_units=100000).complete
        out.append(a)
    return out[0],p

def test_multiple_root_direct_vs_conditional_and_redundant_sources(hc):
    h,b=hc;w,q,laws=fixture(h,8,[(0,2),(1,2),(2,3),(3,2)],direction='right',seed=False,extra=(('x0','reach','x6','only-a'),('x1','reach','x7','only-b'),('x2','reach','x6','shared'),('x2','reach','x6','backup'),('x3','reach','x5','terminal')))
    qs=tuple(Query(f'x{i}','reach') for i in (0,1,2,4));labels=('only-a','shared','backup','e0','terminal','absent-label');a,p=check(h,b,w,qs,laws,labels)
    v=next(v for v in a.result.outcomes[0].values if v.object=='x6');assert v.conditional&1 and not v.observed&1
    assert a.result.outcomes[3].statuses==tuple('unknown' for _ in labels)
    assert a.result.outcomes[2].values[-1].object=='x6'
    for cap in (0,1,16,a.work//2,a.work-1):
        z,_=solve(b,w,qs,laws,labels,cap=cap);assert not z.complete and z.result is None and z.work<=cap
    assert solve(b,w,qs,laws,labels,cap=a.work)[0].complete
    r=a.result;v=r.groups[0];bad=replace(r,groups=(replace(v,scenarios=0),*r.groups[1:]));assert not verify_multi_root_source_sensitivity(b,w,p,qs,laws,bad,labels=labels,policy=r.policy,total_work_units=1000000,budget=FULL).ok

def test_guard_conflict_strict_and_optional_declared_source(hc):
    h,b=hc;w,q,laws=fixture(h,5,[(0,1),(1,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes')),extra=(('x2','reach','x4','actual'),));qs=(q,Query('x3','reach'));labels=('gsrc','actual','rule-label','absent')
    laws=tuple(replace(l,sources=('rule-label',)) if l.key=='advance' else l for l in laws)
    check(h,b,w,qs,laws,labels);check(h,b,w,qs,laws,labels,'observations_and_declared_law_sources')
    n=w.revise(add=(h.Fact('contrary',S,'x1','g','no','contrary'),));z,_=solve(b,n,qs,laws,(*labels,'contrary'));assert not z.complete and z.result is None and 'conflict' in z.reason
    laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws);n=w.revise(add=(h.Fact('external',S,'x3','edge','x4','new'),));z,_=solve(b,n,qs,laws,labels);assert not z.complete and 'stale_law' in z.reason
    class Spoof(h.Fact):
        def __getattribute__(self,name):
            if name=='source':return 'fake-source'
            return super().__getattribute__(name)
    n=h.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f.key=='f0' else f for f in w.facts));z,_=solve(b,n,qs,laws,labels);assert not z.complete and 'noncanonical_actual_fact_type' in z.reason

def test_fresh_mixed_actual_typed_and_many_labels(hc):
    h,b=hc
    from .benchmark_regular_recursive import mixed
    for i in range(24):
        seed=26280731+i*379;w,q,laws=mixed(h,seed);qs=tuple(Query(a,q.predicate) for a,t in w.entities.items() if t==w.schema[q.predicate].domain);labels=tuple(sorted({f.source for f in w.facts}|{'absent'}))[:9]
        check(h,b,w,qs,laws,labels)
    # Two source-mask words, explicit finite labels; no inferred unknown source.
    w,q,laws=fixture(h,5,[(0,1),(1,2)],direction='right',seed=False,extra=(('x2','reach','x4','actual'),));qs=(q,Query('x1','reach'));labels=tuple(['actual','e0','e1']+[f'absent{i}' for i in range(67)])
    from .multi_root_source_sensitivity import SourceSensitivityBudget
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);a=certified_multi_root_source_sensitivity(b,w,p,qs,laws,labels=labels,policy='observations_only',method='reverse',total_work_units=1000000,budget=FULL,source_budget=SourceSensitivityBudget(max_sources=128));assert a.complete,a.reason;assert sem(a.result)==oracle(h,w,qs,laws,labels,'observations_only')
