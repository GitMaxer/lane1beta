"""Synthetic AND-set optimizer controls; actual HKB closure benchmark separate."""
from dataclasses import replace

from .evidence_obligations import EvidenceObligation,EvidencePlan,ObligationResult
from .evidence_schedule import schedule_evidence


def obligation(ident,depends=(),kind='head_observation'):
    return EvidenceObligation(ident,kind,'owner','generation','scope','scope-version','a','h',ident,
                              'synthetic_schedule_control',(),(),tuple(depends),tuple(depends))


def plan(value,ids,revision=False):
    n=len(ids)-int(revision)
    return EvidencePlan(value,'dependent_match','head_source_only','law',tuple(ids),n,True,
                        not revision,revision,None)


def trap():
    # Greedy high ratio singleton competes with two shared-prerequisite plans.
    a=obligation('a');x=obligation('x',kind='premise_alternative')
    b=obligation('b',('x',));c=obligation('c',('x',))
    r=ObligationResult('obligations','synthetic_control',None,(a,x,b,c),
                       (plan('A',('a',)),plan('B',('x','b')),plan('C',('x','c'))),0,0,True)
    return r,{'a':2,'x':2,'b':1,'c':1},{'A':5,'B':6,'C':6}


def test_exact_union_beats_strong_greedy_and_respects_source_order():
    r,costs,utilities=trap()
    a=schedule_evidence(r,observation_budget=4,work_budget=4096,costs=costs,utilities=utilities,method='exact')
    b=schedule_evidence(r,observation_budget=4,work_budget=4096,costs=costs,utilities=utilities,method='greedy')
    assert a.optimal and a.conditional_gain==a.upper_bound_gain==12
    assert a.conditionally_completed_values==('B','C') and a.observation_cost==4
    assert set(a.selected)=={'x','b','c'} and a.ordered[0]=='x'
    assert a.conditional_gain>b.conditional_gain and not b.optimal
    assert not a.write_permitted and not a.execution_permitted


def test_all_bounded_incumbents_feasible_and_upper_bound_admissible():
    r,costs,utilities=trap()
    exact=schedule_evidence(r,observation_budget=4,work_budget=4096,costs=costs,utilities=utilities)
    for cap in range(exact.work+1):
        x=schedule_evidence(r,observation_budget=4,work_budget=cap,costs=costs,utilities=utilities)
        assert x.work<=cap and x.observation_cost<=4 and x.conditional_gain<=12
        assert x.upper_bound_gain>=12
        if x.optimal:assert x.conditional_gain==12
        if x.ordered:
            assert set(x.selected)==set(x.ordered)
            if 'b' in x.ordered:assert x.ordered.index('x')<x.ordered.index('b')
            if 'c' in x.ordered:assert x.ordered.index('x')<x.ordered.index('c')
        if x.status=='bounded_incumbent':assert x.ordered and not x.optimal


def test_stale_fit_excluded_unknown_and_incomplete_no_certainty():
    o=obligation('a');rev=replace(obligation('revision',kind='law_revalidation'),object=None)
    r=ObligationResult('obligations','stale_fit',None,(o,rev),(plan('A',('a','revision'),True),),0,0,True)
    x=schedule_evidence(r,observation_budget=12,work_budget=1024)
    assert not x.selected and x.revision_values==('A',) and x.revision_obligations==('revision',)
    unknown=replace(r,status='unknown',obligations=(),plans=())
    x=schedule_evidence(unknown,observation_budget=12,work_budget=1024)
    assert x.status=='unknown' and not x.selected
    incomplete=replace(r,complete=False)
    x=schedule_evidence(incomplete,observation_budget=12,work_budget=1024)
    assert x.status=='incomplete_obligation_set' and not x.optimal and not x.selected


def test_cyclic_non_topological_and_mixed_generation_rejected():
    r,costs,utilities=trap()
    cyclic=replace(r,obligations=tuple(replace(o,depends_on=('b',)) if o.id=='x' else o for o in r.obligations))
    mixed=replace(r,obligations=tuple(replace(o,generation='other') if o.id=='b' else o for o in r.obligations))
    for bad in (cyclic,mixed):
        try:schedule_evidence(bad,observation_budget=4,work_budget=4096,costs=costs,utilities=utilities)
        except ValueError:pass
        else:raise AssertionError('malformed receipt accepted')


def test_component_exact_matches_independent_full_union_oracle():
    import random
    rng=random.Random(112201)
    for case in range(80):
        names=tuple(f'o{i}' for i in range(rng.randint(3,10)))
        count=rng.randint(2,8)
        plans=tuple(plan(f'v{i}',tuple(sorted(rng.sample(names,rng.randint(1,min(4,len(names))))))) for i in range(count))
        result=ObligationResult('obligations','synthetic_set_oracle',None,tuple(obligation(n) for n in names),plans,0,0,True)
        costs={n:rng.randint(1,4) for n in names};utils={p.object:rng.randint(1,5) for p in plans};cap=rng.randint(1,12)
        required=[set(p.obligations) for p in plans];best=(0,0,())
        for mask in range(1<<count):
            selected=set().union(*(required[i] for i in range(count) if mask>>i&1));c=sum(costs[x] for x in selected)
            if c>cap:continue
            g=sum(utils[p.object] for p,need in zip(plans,required) if need<=selected);s=tuple(sorted(selected))
            if g>best[0] or g==best[0] and (c<best[1] or c==best[1] and s<best[2]):best=(g,c,s)
        for method in ('exact','components','factored_components'):
            r=schedule_evidence(result,observation_budget=cap,work_budget=50000,costs=costs,utilities=utils,method=method)
            assert r.optimal and (r.conditional_gain,r.observation_cost,r.selected)==best


def test_disjoint_component_bound_and_connected_negative_control():
    # Independent plan groups decompose; shared dependency remains connected.
    ids=tuple(f'o{i:02d}' for i in range(18))
    result=ObligationResult('obligations','disjoint',None,tuple(obligation(n) for n in ids),
                            tuple(plan(f'v{i}',(n,)) for i,n in enumerate(ids)),0,0,True)
    utils={f'v{i}':i%7+1 for i in range(len(ids))}
    a=schedule_evidence(result,observation_budget=8,work_budget=10000,utilities=utils,method='components')
    b=schedule_evidence(result,observation_budget=8,work_budget=10000,utilities=utils,method='exact')
    assert a.optimal and a.component_count==18 and a.largest_component==1
    assert a.conditional_gain>=b.conditional_gain and a.work<b.work
    # Same shared prerequisite makes all plans one component; no false split.
    shared=obligation('shared',kind='premise_alternative')
    rows=(shared,*tuple(obligation(n,('shared',)) for n in ids[:5]))
    connected=replace(result,obligations=rows,plans=tuple(plan(f'v{i}',('shared',n)) for i,n in enumerate(ids[:5])))
    a=schedule_evidence(connected,observation_budget=4,work_budget=10000,method='components')
    b=schedule_evidence(connected,observation_budget=4,work_budget=10000,method='exact')
    assert a.optimal and b.optimal and a.component_count==1 and a.largest_component==5
    assert (a.conditional_gain,a.observation_cost,a.selected)==(b.conditional_gain,b.observation_cost,b.selected)
    assert a.work>=b.work


def test_mandatory_core_paid_once_then_residual_components_exact():
    ids=tuple(f'o{i:02d}' for i in range(18))
    core=obligation('shared',kind='premise_alternative')
    rows=(core,*tuple(obligation(n,('shared',)) for n in ids))
    result=ObligationResult('obligations','mandatory_core',None,rows,
                            tuple(plan(f'v{i}',('shared',n)) for i,n in enumerate(ids)),0,0,True)
    a=schedule_evidence(result,observation_budget=8,work_budget=10000,method='factored_components')
    b=schedule_evidence(result,observation_budget=8,work_budget=10000,method='components')
    assert a.optimal and a.factored_common_count==1 and a.factored_common_cost==1
    assert a.component_count==18 and a.conditional_gain==7 and a.observation_cost==8
    assert a.ordered[0]=='shared' and a.ordered.count('shared')==1
    assert a.work<b.work and a.conditional_gain>=b.conditional_gain
    # All plans may be completed by the mandatory core alone.
    only=replace(result,obligations=(core,),plans=(plan('A',('shared',)),plan('B',('shared',))))
    r=schedule_evidence(only,observation_budget=1,work_budget=1024,method='factored_components')
    assert r.optimal and r.component_count==0 and r.factored_common_count==1
    assert r.conditional_gain==2 and r.observation_cost==1 and r.selected==('shared',)
