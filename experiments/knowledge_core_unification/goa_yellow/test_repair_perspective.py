import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_repair_reasoning import named,scale_fixture,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .repair_reasoning import Choice,verify_repair_analysis
from .repair_perspective import (PerspectiveHypothesis,SourceRequirement,SlotRef,analyze_perspective,
                                verify_perspective,certified_perspective,certified_filter_control)

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def prep(core,case,choices=(),sources=()):
    w,q,laws=case;b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);h=PerspectiveHypothesis(p,choices,sources);return b,w,p,q,laws,h

def run(c,budget=FULL):return analyze_perspective(*c,budget=budget)
def verify(c,r):
    b,w,p,q,laws,h=c;return verify_perspective(b,w,laws,r,pin=p,query=q,hypothesis=h,budget=FULL)

def test_conditioned_invariant_retains_unconditioned_conflict_and_receipts(core):
    _,w,q,laws=next(x for x in named(core) if x[0]=='alternatives_different_endpoints');c=prep(core,(w,q,laws),sources=(SourceRequirement('s1',(SlotRef('a','p'),)),));r=run(c)
    assert r.complete and r.admissible and r.analysis.invariant==('d',) and verify(c,r).ok and not r.unconditioned_evaluated
    s=r.resolution.slots[0];assert s.conflict and set(dict(s.groups))=={'b','c'} and len(dict(s.groups)['b'])==2 # retained source corroboration
    assert r.resolution.evidence[0].matches[0][1][0].source=='s1' and len(r.resolution.evidence[0].matches[0][1])==1
    control=certified_filter_control(*c,budget=FULL,total_work_units=FULL.max_work_units);assert control.complete and control.invariant==('d',) and control.unconditioned.alternatives==('d','e')
    b,w,p,q,laws,h=c;assert not verify_repair_analysis(b,w,laws,r.analysis,pin=p,query=q,budget=FULL).ok # not unrestricted proof

def test_source_internal_contradiction_empty_and_unobserved(core):
    _,w,q,laws=next(x for x in named(core) if x[0]=='alternatives_different_endpoints');w=w.revise(add=(core.Fact('same_group_conflict',S,'a','p','c','s1'),))
    cases=[((),(SourceRequirement('s1',(SlotRef('a','p'),)),),'contradictory_source'),((Choice('a','p','b'),Choice('a','p','c')),(),'empty_hypothesis'),((Choice('a','p','d'),),(),'unobserved_value'),((),(SourceRequirement('absent',(SlotRef('a','p'),)),),'unobserved_source'),((Choice('a','p','b'),),(SourceRequirement('s2',(SlotRef('a','p'),)),),'empty_hypothesis')]
    for choices,sources,status in cases:
        c=prep(core,(w,q,laws),choices,sources);r=run(c);assert r.complete and not r.admissible and r.status==status and r.analysis is None and verify(c,r).ok
        x=certified_perspective(*c,budget=FULL,total_work_units=FULL.max_work_units);assert x.complete and not x.admissible and x.result.analysis is None

def test_explicit_scope_only_and_unrelated_condition(core):
    _,w,q,laws=next(x for x in named(core) if x[0]=='unrelated_conflict_not_enumerated')
    c=prep(core,(w,q,laws),sources=(SourceRequirement('x1',(SlotRef('e','p'),)),));r=run(c)
    assert r.complete and r.admissible and r.analysis.invariant==('d',) and r.analysis.repair_assignments==2 and verify(c,r).ok
    assert all(Choice('e','p','a') in case.choices for case in r.analysis.cases) # explicit unrelated fixed slot retained, not omitted
    control=certified_filter_control(*c,budget=FULL,total_work_units=FULL.max_work_units);assert control.complete and control.invariant==('d',)
    # Source group label doesn't authorize reading other slots globally.
    c=prep(core,(w,q,laws),sources=(SourceRequirement('x1',()),));assert run(c).status=='refused'

def test_nonfunctional_retention_not_exclusive_and_guard_sensitivity(core):
    _,w,q,laws=next(x for x in named(core) if x[0]=='guard_conflict_same_slot_correlated')
    c=prep(core,(w,q,laws),sources=(SourceRequirement('g1',(SlotRef('a','g'),)),));r=run(c);assert r.complete and r.admissible and r.analysis.invariant==('d',) and r.analysis.repair_assignments==2 and verify(c,r).ok
    w=w.revise(add=(core.Fact('extra_q',S,'b','q','e','s4'),));c=prep(core,(w,q,laws),sources=(SourceRequirement('s4',(SlotRef('b','q'),)),));r=run(c)
    assert r.complete and r.admissible and not r.resolution.fixed and verify(c,r).ok # nonfunctional group both retained, not internally contradictory

def test_stale_hypothesis_forged_condition_and_incomplete_budget(core):
    _,w,q,laws=next(x for x in named(core) if x[0]=='alternatives_different_endpoints');c=prep(core,(w,q,laws),(Choice('a','p','b'),));r=run(c);assert verify(c,r).ok
    b,w,p,q,laws,h=c;h2=replace(h,choices=(Choice('a','p','c'),));assert not verify_perspective(b,w,laws,r,pin=p,query=q,hypothesis=h2,budget=FULL).ok
    w2=w.revise(add=(core.Fact('new_other','other','a','p','b','ext'),));p2,_=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S);assert analyze_perspective(b,w2,p2,q,laws,h,budget=FULL).status=='refused'
    fake=replace(r,analysis=replace(r.analysis,fixed_choices=()));assert not verify(c,fake).ok
    x=certified_perspective(*c,budget=FULL,total_work_units=FULL.max_work_units);assert x.complete
    for cap in range(x.work):
        y=certified_perspective(*c,budget=FULL,total_work_units=cap);assert not y.complete and y.result is None and y.work<=cap
    assert certified_perspective(*c,budget=FULL,total_work_units=x.work).complete
