"""Actual HKB named joint exclusion scenarios, strict proof and loss summary."""
from dataclasses import replace
from collections import defaultdict
import random
from .test_multi_root_regular import hc
from .benchmark_recursive_reasoning import FULL,S,fixture
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .multi_root_joint_source_sensitivity import certified_multi_root_joint_source_sensitivity,verify_multi_root_joint_source_sensitivity,selected_joint_source_witness,JointSourceBudget
OWNER='joint-source-sensitivity'

def solve(b,w,qs,laws,scenarios,method='reverse',policy='observations_only',cap=1000000,source_budget=JointSourceBudget()):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);a=certified_multi_root_joint_source_sensitivity(b,w,p,qs,laws,scenarios=scenarios,policy=policy,method=method,total_work_units=cap,budget=FULL,source_budget=source_budget);return a,p

def oracle(h,w,qs,laws,scenarios,policy):
    heads={l.head for l in laws};out=[]
    for z in scenarios:
        excluded=set(z);n=h.Map(w.entities,w.roles,tuple(f for f in w.facts if f.scope!=S or f.source not in excluded));obs=defaultdict(set)
        for f in n.facts:
            if f.scope==S:obs[f.subject,f.role].add(f.obj)
        by=defaultdict(list)
        for l in laws:
            if policy=='observations_only' or not excluded.intersection(l.sources):by[l.head].append(l)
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
    return tuple(tuple(tuple(sorted(out[j][i].items())) for j in range(len(scenarios))) for i in range(len(qs)))

def sem(r):return tuple(tuple(tuple((v.object,'observed' if v.observed>>j&1 else 'conditional_law') for v in q.values if (v.observed|v.conditional)>>j&1) for j in range(len(r.scenarios))) for q in r.outcomes)

def oracle_summary(r,expected):
    ix={z:i for i,z in enumerate(r.scenarios)};covered=tuple(i for i,z in enumerate(r.scenarios) if len(z)>1 and all((v,) in ix for v in z));out=[]
    for root,outcome in zip(r.base.roots,expected):
        values={}
        for v in root.values:
            present=tuple(v.object in dict(s) for s in outcome);ob=tuple(dict(s).get(v.object)=='observed' for s in outcome)
            loss=tuple(i for i in covered if not present[i] and all(present[ix[(a,)]] for a in r.scenarios[i]))
            values[v.object]=(sum(1<<i for i,x in enumerate(present) if x),sum(1<<i for i,x in enumerate(ob) if x),all(present),all(ob),loss)
        out.append(values)
    return covered,tuple(out)

def check_summary(r,expected):
    covered,data=oracle_summary(r,expected);assert r.singleton_covered_joint_indices==covered
    for root,vs in zip(r.summaries,data):
        assert {v.object:(v.available,v.observed,v.survives_every_declared_scenario,v.observed_every_declared_scenario,v.joint_only_loss_indices) for v in root.current_values}==vs
        assert all(v.conditional==v.available&~v.observed for v in root.current_values)

def check(h,b,w,qs,laws,scenarios,policy='observations_only',methods=('reverse','scenario_reverse','scenario_forward','root_scalar')):
    exp=oracle(h,w,qs,laws,scenarios,policy);out=[]
    for m in methods:
        a,p=solve(b,w,qs,laws,scenarios,m,policy);assert a.complete,(m,a.reason);assert sem(a.result)==exp,(m,sem(a.result),exp);check_summary(a.result,exp)
        assert verify_multi_root_joint_source_sensitivity(b,w,p,qs,laws,a.result,scenarios=scenarios,policy=policy,total_work_units=1000000,budget=FULL).ok
        assert not a.result.source_authority and not a.result.hkb_support_qualified and not a.result.global_minimal_cuts_claimed and not a.execution_permitted and not a.write_permitted
        for i,q in enumerate(qs):
            for j,z in enumerate(scenarios):
                for v,status in exp[i][j]:
                    wtn=selected_joint_source_witness(a.result,q,v,z,total_work_units=100000);assert wtn.complete,wtn.reason
                    assert wtn.steps[0].state.subject==q.subject and wtn.steps[0].state.predicate==q.predicate and (wtn.steps[0].production is None)==(status=='observed')
                    for g in wtn.steps:
                        if g.observed:assert g.observed.source not in z
                        for hop in (*g.hops,*((g.guard,) if g.guard else ())):assert hop.receipts[0].source not in z
        out.append(a)
    return out[0],p

def test_joint_only_loss_not_singleton_or_global_minimal_cut(hc):
    h,b=hc;w,q,laws=fixture(h,8,[],direction='right',seed=False,extra=(('x0','edge','x2','A'),('x0','edge','x2','B'),('x1','edge','x2','A'),('x2','reach','x6','C'),('x2','reach','x6','D'),('x2','reach','x6','E'),('x0','reach','x7','A'),('x0','reach','x7','B'),('x0','reach','x5','A'),('x2','reach','x5','C')))
    qs=(q,Query('x1','reach'),Query('x2','reach'));scenarios=(('A',),('B',),('C',),('D',),('A','B'),('C','D','E'),('C','D'),('A','C'),('A','B','C'))
    a,p=check(h,b,w,qs,laws,scenarios);r=a.result
    x={v.object:v for v in r.summaries[0].current_values};assert x['x6'].joint_only_loss_indices==(4,8) and x['x7'].joint_only_loss_indices==(4,8)
    assert 5 not in r.singleton_covered_joint_indices and not r.summaries[2].current_values[0].joint_only_loss_indices
    # The A/B/C triple loses despite singles, but A/B pair already loses;
    # this is explicitly NOT a minimal cut assertion.
    assert not r.global_minimal_cuts_claimed
    for cap in (0,1,16,a.work//2,a.work-1):
        z,_=solve(b,w,qs,laws,scenarios,cap=cap);assert not z.complete and z.result is None and z.work<=cap
    assert solve(b,w,qs,laws,scenarios,cap=a.work)[0].complete
    bad=replace(r,summaries=(replace(r.summaries[0],current_values=tuple(replace(v,joint_only_loss_indices=()) for v in r.summaries[0].current_values)),*r.summaries[1:]));assert not verify_multi_root_joint_source_sensitivity(b,w,p,qs,laws,bad,scenarios=scenarios,policy=r.policy,total_work_units=100000,budget=FULL).ok

def test_strict_conflict_declared_policy_and_actual_source_proof(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1),(1,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes')),extra=(('x2','reach','x5','actual'),('x2','reach','x5','backup')));qs=(q,Query('x3','reach'));scenarios=(('actual',),('backup',),('actual','backup'),('gsrc','rule-label'),('contrary','gsrc'))
    laws=tuple(replace(l,sources=('rule-label',)) if l.key=='advance' else l for l in laws);a,p=check(h,b,w,qs,laws,scenarios);check(h,b,w,qs,laws,scenarios,'observations_and_declared_law_sources')
    groups=list(a.result.groups);g=next(x for x in groups if x.observed is not None and x.observed.source=='backup');other=next(x for x in groups if x.state==g.state and x.object==g.object and x.observed is not None and x.observed.source=='actual');groups[groups.index(g)]=replace(g,observed=other.observed)
    forged=replace(a.result,groups=tuple(groups));assert not verify_multi_root_joint_source_sensitivity(b,w,p,qs,laws,forged,scenarios=scenarios,policy=a.result.policy,total_work_units=100000,budget=FULL).ok
    assert not verify_multi_root_joint_source_sensitivity(b,w,p,qs,laws,replace(a.result,global_minimal_cuts_claimed=True),scenarios=scenarios,policy=a.result.policy,total_work_units=100000,budget=FULL).ok
    n=w.revise(add=(h.Fact('clash',S,'x1','g','no','contrary'),));z,_=solve(b,n,qs,laws,scenarios);assert not z.complete and z.result is None and 'conflict' in z.reason
    # Even explicitly excluding both conflicting actual sources doesn't hide it.
    z,_=solve(b,n,qs,laws,(('contrary','gsrc'),));assert not z.complete
    laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws);n=w.revise(add=(h.Fact('new',S,'x3','edge','x4','external'),));z,_=solve(b,n,qs,laws,scenarios);assert not z.complete and 'stale_law' in z.reason
    for invalid in ((),(('a',),),(('a','a'),),(('b','a'),),(('a','b'),('a','b')),(('a','b','c','d','e'),)):
        z,_=solve(b,w,qs,laws,invalid);assert not z.complete and z.result is None

def test_fresh_mixed_typed_and_multiword_named_scenarios(hc):
    h,b=hc
    from .benchmark_regular_recursive import mixed
    for i in range(24):
        seed=26708113+i*733;w,q,laws=mixed(h,seed);qs=tuple(Query(a,q.predicate) for a,t in w.entities.items() if t==w.schema[q.predicate].domain);labels=tuple(sorted({f.source for f in w.facts}|{'absent-a','absent-b'}));rng=random.Random(seed+1);scenarios=tuple((a,) for a in labels)+tuple(sorted({tuple(sorted(rng.sample(labels,2))) for _ in range(7)}));check(h,b,w,qs,laws,scenarios)
    w,q,laws=fixture(h,5,[(0,1),(1,2)],direction='right',seed=False,extra=(('x2','reach','x4','actual'),));qs=(q,Query('x1','reach'));scenarios=tuple((f'absent{i}',) for i in range(67))+(('actual',),('absent0','actual'),('e0','e1'))
    a,p=solve(b,w,qs,laws,scenarios,source_budget=JointSourceBudget(max_scenarios=256));assert a.complete,a.reason;assert sem(a.result)==oracle(h,w,qs,laws,scenarios,'observations_only');check_summary(a.result,sem(a.result))
