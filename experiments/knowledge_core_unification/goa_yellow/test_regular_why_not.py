"""Actual HKB right-regular why-not oracle and adversarial qualification."""
import os
from collections import defaultdict,deque
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture,oracle
from .benchmark_regular_recursive import mixed
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .regular_why_not import explain_right_why_not,verify_right_why_not,WhyNotBudget

from .benchmark_regular_why_not_oracle import raw_oracle,actual_causes,actual_inactive

def named(c):
    w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'no')))
    # Extensional prefix x0->x1, then missing jump at x1, and actual inactive
    # guard at x1. Multiple laws may require same missing guard value slot.
    laws+= (c.Law('alt',('edge','jump','step'),'reach'),c.Law('alt2',('edge','jump','step'),'reach',guard=('g','yes')),c.Law('terminal',('jump',),'step'))
    return w,q,laws

@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('external pinned actual U16 core required')
    h=load_core(path);return h,bind_hkb_read(h.read)

def args(b,w,laws,q):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    return p,dict(total_work_units=1000000,budget=FULL)

def check(b,w,q,laws,target=None,shared=True):
    p,kw=args(b,w,laws,q);a=explain_right_why_not(b,w,p,q,laws,target=target,shared=shared,**kw)
    assert a.complete,(a.status,a.reason)
    expected,inactive,values,states=raw_oracle(w,q,laws)
    assert {v.object for v in a.closure.values}==values
    assert {(l.state.subject,l.state.predicate) for l in a.closure.tree}==states
    if (target is None and not values) or (target is not None and target not in values):
        assert actual_causes(a)==expected and actual_inactive(a)==inactive
        assert all(q.object is None and not q.execution_permitted and not q.write_permitted and not w.lookup(S,q.subject,q.predicate) for q in a.questions)
    else:assert not a.questions and not a.inactive_guards
    assert not (a.execution_permitted or a.write_permitted)
    v=verify_right_why_not(b,w,p,q,laws,a,target=target,**kw)
    assert v.ok,(v.reason,a.reason)
    return a,p

def test_missing_guard_path_and_inactive(hc):
    c,b=hc;w,q,laws=named(c);a,p=check(b,w,q,laws)
    assert a.status=='unknown_questions_only'
    assert any(q.predicate=='jump' and any(c.kind=='extensional_prefix' and c.prefix for c in q.causes) for q in a.questions)
    assert any(q.predicate=='g' for q in a.questions) or a.inactive_guards
    assert any(q.predicate in ('reach','step') for q in a.questions)
    b2,_=check(b,w,q,laws,shared=False)
    assert a.questions==b2.questions and a.inactive_guards==b2.inactive_guards

def test_specific_goal_absent_not_negation(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,2)],direction='right',seed=True)
    a,p=check(b,w,q,laws,target='x5');assert a.status=='target_absent_questions_only'
    assert not a.hkb_support_qualified
    yes,_=check(b,w,q,laws,target='x1');assert yes.status=='goal_already_in_current_closure'
    open_,_=check(b,w,q,laws);assert open_.status=='current_answers_present'
    assert explain_right_why_not(b,w,p,q,laws,target='yes',total_work_units=1000000,budget=FULL).status=='refused'

def test_tamper_and_budget(hc):
    c,b=hc;w,q,laws=named(c);a,p=check(b,w,q,laws)
    def v(z,world=w,target=None):return verify_right_why_not(b,world,p,q,laws,z,target=target,total_work_units=1000000,budget=FULL)
    assert not v(replace(a,questions=a.questions[:-1])).ok
    qi=next(i for i,x in enumerate(a.questions) if len(x.causes)>1)
    qs=list(a.questions);qs[qi]=replace(qs[qi],causes=qs[qi].causes[:-1]);assert not v(replace(a,questions=tuple(qs))).ok
    if a.inactive_guards:assert not v(replace(a,inactive_guards=a.inactive_guards[:-1])).ok
    qi=next(i for i,x in enumerate(a.questions) if any(z.prefix for z in x.causes));qs=list(a.questions)
    cs=list(qs[qi].causes);j=next(i for i,x in enumerate(cs) if x.prefix)
    hs=list(cs[j].prefix);hs[0]=replace(hs[0],receipts=());cs[j]=replace(cs[j],prefix=tuple(hs));qs[qi]=replace(qs[qi],causes=tuple(cs))
    assert not v(replace(a,questions=tuple(qs))).ok
    assert not v(a,w.revise(retract=(w.facts[0].key,))).ok
    assert not v(a,target='x1').ok
    for cap in (0,1,16,a.work//2,a.work-1):
        f=explain_right_why_not(b,w,p,q,laws,total_work_units=cap,budget=FULL)
        assert not f.complete and not f.questions and f.closure is None and f.work<=cap
    assert explain_right_why_not(b,w,p,q,laws,total_work_units=a.work,budget=FULL).complete
    f=explain_right_why_not(b,w,p,q,laws,total_work_units=1000000,budget=FULL,why_budget=WhyNotBudget(max_causes=1))
    assert not f.complete and not f.questions and f.closure is None

def test_actual_unknown_cycle_conflict_and_stale(hc):
    c,b=hc
    for kw in ({'seed':False},{'seed':False,'guarded':True,'guards':((0,'yes'),(0,'no'))},{'stale':True}):
        w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',**kw);p,cap=args(b,w,laws,q)
        a=explain_right_why_not(b,w,p,q,laws,**cap)
        if kw.get('guarded') or kw.get('stale'):
            assert a.status=='refused' and not a.complete and not a.questions and a.closure is None
        else:
            assert a.status=='unknown_questions_only' and a.complete and a.questions

def test_independent_random_oracle(hc):
    c,b=hc
    for seed in range(98201,98251):
        w,q,laws=mixed(c,seed);role=w.schema[q.predicate]
        targets=sorted(x for x,k in w.entities.items() if k==role.target)
        target=targets[seed%len(targets)]
        a,_=check(b,w,q,laws,target=target)
        no,_=check(b,w,q,laws,target=target,shared=False)
        assert a.questions==no.questions and a.inactive_guards==no.inactive_guards

def test_no_missing_slot_is_not_negative_membership(hc):
    c,b=hc
    extra=tuple((f'x{i}',p,'x1','known-source') for i in range(3) for p in ('reach','step'))
    w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=False,extra=extra)
    a,_=check(b,w,q,laws,target='x5')
    assert a.status=='target_absent_questions_only' and a.complete
    assert a.questions==() and a.inactive_guards==() # no current empty slot, not a closed world
    assert a.episteme=='current_closure_only_not_semantic_impossibility'
    w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=False)
    ungrounded,_=check(b,w,q,laws)
    assert ungrounded.questions and all(z.kind=='accepting_seed' for q in ungrounded.questions for z in q.causes)

def test_missing_guard_is_distinct_from_observed_false_guard(hc):
    c,b=hc
    w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=False,guarded=True,guards=((0,'yes'),))
    a,_=check(b,w,q,laws)
    assert any(z.kind=='missing_guard' and z.required_guard_value=='yes' for q in a.questions for z in q.causes)
    assert not a.inactive_guards
    w=w.revise(add=(c.Fact('actual-no',S,'x1','g','no','external'),))
    z,_=check(b,w,q,laws)
    assert not any(q.subject=='x1' and q.predicate=='g' for q in z.questions)
    assert any(g.state.subject=='x1' and g.actual.object=='no' and g.required_guard_value=='yes' for g in z.inactive_guards)
