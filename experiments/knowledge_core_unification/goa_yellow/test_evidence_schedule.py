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
