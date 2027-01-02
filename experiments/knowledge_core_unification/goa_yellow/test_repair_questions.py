import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_repair_reasoning import named,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .repair_reasoning import analyze_repairs,Choice
from .repair_perspective import PerspectiveHypothesis,SourceRequirement,SlotRef,analyze_perspective
from .repair_questions import plan_questions,verify_question_plan,QuestionBudget

QB=QuestionBudget(max_work_units=1000000,max_questions=3,max_slots=32,max_cases=8192,max_outcomes=8192,max_states=262144,max_plan_nodes=32768)
@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def xor(core):
    entities={a:'T' for a in ('a','b','c','d','e','yes','no')};roles=tuple(core.Role(p,'T','T',p in ('p','g')) for p in ('p','q','r','g','h'))
    rows=[('a','p','b','b'),('a','p','c','c'),('a','g','yes','y'),('a','g','no','n'),('b','q','d','s'),('c','q','e','s'),('b','r','e','s'),('c','r','d','s')]
    w=core.Map(entities,roles,tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)));laws=(core.Law('yes',('p','q'),'h',guard=('g','yes')),core.Law('no',('p','r'),'h',guard=('g','no')));return w,Query('a','h'),laws

def prep(core,case):
    w,q,laws=case;b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);r=analyze_repairs(b,w,p,q,laws,budget=FULL,shared=True,indexed=True);assert r.complete;return b,w,p,q,laws,r

def run(c,budget=QB,method='exact',hypothesis=None):
    b,w,p,q,laws,r=c;return plan_questions(b,w,laws,r,pin=p,query=q,hypothesis=hypothesis,budget=budget,repair_budget=FULL,method=method)

def verify(c,r,*,budget=QB,hypothesis=None,check_optimal=False):
    b,w,p,q,laws,source=c;return verify_question_plan(b,w,laws,source,r,pin=p,query=q,hypothesis=hypothesis,budget=budget,repair_budget=FULL,check_optimal=check_optimal)

def test_xor_multiquestion_exact_worst_case(core):
    c=prep(core,xor(core));one=run(c,replace(QB,max_questions=1));assert one.plan_complete and one.initial_outcomes==2 and one.worst_residual==2 and one.weighted_questions==0 and verify(c,one,budget=replace(QB,max_questions=1),check_optimal=True).ok
    two=run(c,replace(QB,max_questions=2));assert two.plan_complete and two.optimal and two.worst_residual==1 and two.structural_assignments==4 and two.weighted_questions==8 and len(two.questions)==2 and verify(c,two,budget=replace(QB,max_questions=2),check_optimal=True).ok
    for method in ('greedy_minimax','greedy_information','slot_degree'):
        x=run(c,replace(QB,max_questions=2),method);assert x.plan_complete and x.worst_residual==1 and not x.optimal and verify(c,x,budget=replace(QB,max_questions=2)).ok

def test_derived_conflict_unknown_not_fact_and_no_question_invariant(core):
    for name,w,q,laws in named(core):
        if name in ('stale_law','recursive_refusal'):continue
        c=prep(core,(w,q,laws));r=run(c);assert r.plan_complete and verify(c,r).ok and not r.truth_probability and not r.source_authority and not r.hkb_support and not r.execution_permitted and not r.write_permitted
        if name=='invariant_converging_conflict':assert r.status=='no_question' and r.initial_outcomes==1 and not r.questions
        if name=='derived_conflict_not_pruned':assert any(o.status=='derived_conflict' for n in r.nodes for o in n.outcomes)
        if name=='missing_branch_not_negative':assert any(o.status=='unknown' for n in r.nodes for o in n.outcomes)

def test_conditioned_scope_fixed_not_question(core):
    b,w,p,q,laws,a=prep(core,xor(core));h=PerspectiveHypothesis(p,sources=(SourceRequirement('y',(SlotRef('a','g'),)),));r=analyze_perspective(b,w,p,q,laws,h,budget=FULL);assert r.complete and r.admissible
    c=b,w,p,q,laws,r;x=run(c,hypothesis=h);assert x.plan_complete and x.scope=='conditioned_local_repair' and x.structural_assignments==2 and x.worst_residual==1 and tuple((s.subject,s.predicate) for s in x.questions)==(('a','p'),) and verify(c,x,hypothesis=h,check_optimal=True).ok
    assert not run(c).plan_complete
    h2=replace(h,sources=(SourceRequirement('missing',(SlotRef('a','g'),)),));r=analyze_perspective(b,w,p,q,laws,h2,budget=FULL);assert r.complete and not r.admissible and not run((b,w,p,q,laws,r),hypothesis=h2).plan_complete

def test_forged_answer_plan_and_stale_input(core):
    c=prep(core,xor(core));r=run(c);assert verify(c,r).ok
    n=r.nodes[0];bad=replace(r,nodes=(replace(n,answers=n.answers[:-1]),)+r.nodes[1:]);assert not verify(c,bad).ok
    bad=replace(r,nodes=(replace(n,answers=(('invented',n.answers[0][1]),)+n.answers[1:]),)+r.nodes[1:]);assert not verify(c,bad).ok
    bad=replace(r,worst_residual=99);assert not verify(c,bad).ok
    b,w,p,q,laws,a=c;w2=w.revise(retract=('f0',));assert not run((b,w2,p,q,laws,a)).plan_complete
    assert not run((b,w,p,q,laws,replace(a,cases=a.cases[:-1]))).plan_complete

def test_pooled_cap_and_no_partial_plan(core):
    c=prep(core,xor(core));r=run(c,replace(QB,max_questions=2));assert r.plan_complete
    for cap in range(r.work):
        x=run(c,replace(QB,max_questions=2,max_work_units=cap));assert not x.plan_complete and not x.nodes and not x.questions and not x.optimal and x.work<=cap
    assert run(c,replace(QB,max_questions=2,max_work_units=r.work)).plan_complete

def test_capacity_exact_certificate_and_fallback(core):
    from .benchmark_repair_questions import independent_outputs
    c=prep(core,independent_outputs(core,5));r=run(c,replace(QB,max_questions=3),'exact_capacity');assert r.plan_complete and r.optimal and r.optimality_basis=='capacity_bound' and r.worst_residual==4
    assert verify(c,r,budget=replace(QB,max_questions=3),check_optimal=True).ok
    c=prep(core,xor(core));r=run(c,replace(QB,max_questions=2),'exact_capacity');assert r.plan_complete and r.optimality_basis=='exhaustive_dp' and r.worst_residual==1 and verify(c,r,budget=replace(QB,max_questions=2),check_optimal=True).ok
    # Forged capacity basis on a plan where the leaf-count arithmetic cannot
    # establish all tie-breaks must fail independent verification.
    fake=replace(r,optimality_basis='capacity_bound');assert not verify(c,fake,budget=replace(QB,max_questions=2)).ok
