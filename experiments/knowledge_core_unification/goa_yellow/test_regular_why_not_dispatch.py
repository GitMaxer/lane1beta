"""Public explicit typed why-not admission and cheaper current empty census."""
from dataclasses import replace
import os
import pytest
from .benchmark_pipeline import load_actual
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .cognitive_menu import RecursiveIntent,RecursiveWhyNotIntent,ResourceHint,dispatch
from .regular_why_not import WhyNotResult,verify_right_why_not
from .regular_empty_census import EmptyCensusResult,verify_right_empty_census
from .test_regular_prefix_dispatch import make,OWNER,S,OTHER
from .benchmark_recursive_reasoning import FULL,fixture

@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_CORE_PATH') or os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('requires pinned actual HKB')
    h=load_actual(path);return h,bind_hkb_read(h.read)

def run(b,w,q,laws,target=None,mode=None,pin=None,scope=S,cap=100000,resources=None):
    if pin is None:pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
    i=RecursiveWhyNotIntent(pin,laws,q,target) if mode is None else RecursiveWhyNotIntent(pin,laws,q,target,mode)
    return dispatch(w,i,budget=cap,hkb_binding=b,resources=resources)

def test_default_census_and_explicit_current_scope(hc):
    h,b=hc;w,q,laws=make(h);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    assert RecursiveIntent(pin,laws,q).operator=='delta'
    assert RecursiveWhyNotIntent(pin,laws,q,'other').mode=='empty_census'
    bare=run(b,w,q,laws,'other',pin=pin)
    enriched=run(b,w,q,laws,'other','attributed',pin=pin)
    shared=run(b,w,q,laws,'other','attributed_shared',pin=pin)
    for x in (bare,enriched,shared):
        assert x.status=='target_absent_questions_only' and x.result.complete
        assert x.purpose=='recursive_current_why_not' and x.owner==OWNER and x.context==S and x.generation==w.version
        assert x.charged==x.result.work and x.charged>0
        assert not x.execution_permitted and not x.result.write_permitted and not x.result.hkb_support_qualified
        assert x.result.episteme=='current_closure_only_not_semantic_impossibility'
        assert all(z.object is None and z.context==S and z.generation==w.version and z.scope_version==w.scope_versions[S] and not w.lookup(S,z.subject,z.predicate) for z in x.result.questions)
    assert type(bare.result) is EmptyCensusResult and type(enriched.result) is WhyNotResult
    assert {(z.subject,z.predicate) for z in bare.result.questions}=={(z.subject,z.predicate) for z in enriched.result.questions}
    assert enriched.result.questions==shared.result.questions and enriched.result.inactive_guards==shared.result.inactive_guards
    assert bare.charged<enriched.charged
    e=verify_right_empty_census(b,w,pin,q,laws,bare.result,target='other',total_work_units=1000000,budget=FULL)
    a=verify_right_why_not(b,w,pin,q,laws,enriched.result,target='other',total_work_units=1000000,budget=FULL)
    assert e.ok and a.ok
    # Same subject and target are observed only in a different scope.
    different=run(b,w,q,laws,'other',scope=OTHER)
    assert different.status=='goal_already_in_current_closure'
    assert different.result.questions==() and [(v.object,v.status) for v in different.result.closure.values]==[('other','observed')]
    # Actual observed target present in requested scope, no question claim.
    yes=run(b,w,q,laws,'z','attributed',pin=pin)
    assert yes.status=='goal_already_in_current_closure' and yes.result.questions==()
    assert any(v.object=='z' and v.status=='observed' for v in yes.result.closure.values)
    open_=run(b,w,q,laws,None,pin=pin)
    assert open_.status=='current_answers_present' and open_.result.questions==()

def test_unknown_cycle_conflict_and_stale_guard_source(hc):
    h,b=hc
    for mode in ('empty_census','attributed','attributed_shared'):
        w,q,laws=fixture(h,6,[(0,1),(1,2),(2,0)],direction='right',seed=False)
        x=run(b,w,q,laws,None,mode,scope='scope')
        assert x.status=='unknown_questions_only' and x.result.complete and x.result.questions
        assert x.result.closure.values==()
        if mode!='empty_census':
            assert all(c.kind=='accepting_seed' for q in x.result.questions for c in q.causes)
        bad,q,ll=make(h,ground=True,conflict=True)
        a=run(b,bad,q,ll,None,mode)
        assert a.status=='refused' and not a.result.complete and a.result.questions==() and a.result.closure is None
        w,q,laws=make(h,ground=False)
        laws=(replace(laws[0],fit_versions=((S,w.scope_versions[S]),)),)+laws[1:]
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        initial=run(b,w,q,laws,None,mode,pin=p);assert initial.result.complete
        revised=w.revise(retract=('ga','bb2'),add=(h.Fact('changed-guard',S,'a','gA','no','new-source'),))
        new_pin,_=caller_catalog_pin(b,revised,laws,owner=OWNER,context=S)
        # Exact new caller catalog issue does not authorize stale original fit.
        refused=run(b,revised,q,laws,None,mode,pin=new_pin)
        assert refused.status=='refused' and refused.result.closure is None and refused.result.questions==()
        assert run(b,revised,q,laws,None,mode,pin=p).status=='refused'

def test_cap_binding_catalog_and_typed_target(hc):
    h,b=hc;w,q,laws=make(h,ground=False);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    for mode in ('empty_census','attributed','attributed_shared'):
        x=run(b,w,q,laws,None,mode,pin=pin);assert x.result.complete
        assert run(b,w,q,laws,None,mode,pin=pin,cap=x.charged).result.complete
        for cap in (0,1,16,x.charged//2,x.charged-1):
            fail=run(b,w,q,laws,None,mode,pin=pin,cap=cap)
            assert fail.charged<=cap and fail.result.closure is None and fail.result.questions==() and not fail.result.complete
        assert dispatch(w,RecursiveWhyNotIntent(pin,laws,q,None,mode),budget=100000).status=='refused'
        for p,ls in ((replace(pin,context=OTHER),laws),(replace(pin,catalog_digest='0'*64),laws),(pin,laws[:-1]),(pin,laws+(laws[0],))):
            a=run(b,w,q,ls,None,mode,pin=p)
            assert a.status=='refused' and a.result.questions==() and a.result.closure is None
        a=run(b,w,q,laws,'yes',mode,pin=pin)
        assert a.status=='refused' and a.result.questions==()
        a=run(b,w,q,laws,None,mode,pin=pin,resources=ResourceHint('foreign-owner',w.version,255,0))
        assert a.status=='refused' and a.charged==0
        a=run(b,w,q,laws,None,mode,pin=pin,resources=ResourceHint(OWNER,w.version,0,255))
        assert a.effective_budget==0 and a.charged==0 and a.result.questions==()
    with pytest.raises(TypeError):RecursiveWhyNotIntent(pin,laws,q) # explicit target=None required
    with pytest.raises(ValueError):RecursiveWhyNotIntent(pin,laws,q,123)

def test_forged_current_cause_and_bare_census_external_reject(hc):
    h,b=hc;w,q,laws=make(h,ground=False)
    w=w.revise(retract=('bb','bb2'));pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    x=run(b,w,q,laws,None,'attributed',pin=pin);assert x.result.complete
    qidx=next(i for i,z in enumerate(x.result.questions) if any(c.prefix for c in z.causes))
    qs=list(x.result.questions);cs=list(qs[qidx].causes);j=next(i for i,c in enumerate(cs) if c.prefix)
    cs[j]=replace(cs[j],prefix=())
    qs[qidx]=replace(qs[qidx],causes=tuple(cs))
    v=verify_right_why_not(b,w,pin,q,laws,replace(x.result,questions=tuple(qs)),total_work_units=1000000,budget=FULL)
    assert not v.ok
    z=run(b,w,q,laws,None,pin=pin);assert z.result.complete and z.result.questions
    bad=replace(z.result,questions=z.result.questions[:-1])
    v=verify_right_empty_census(b,w,pin,q,laws,bad,total_work_units=1000000,budget=FULL)
    assert not v.ok
    question=replace(z.result.questions[0],context=OTHER)
    bad=replace(z.result,questions=(question,)+z.result.questions[1:])
    assert not verify_right_empty_census(b,w,pin,q,laws,bad,total_work_units=1000000,budget=FULL).ok

def test_explicit_intent_type_not_subclass(hc):
    h,b=hc;w,q,laws=make(h,ground=False)
    pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    class ForeignWhyNotIntent(RecursiveWhyNotIntent):
        pass
    with pytest.raises(ValueError,match='explicit task intent'):
        dispatch(w,ForeignWhyNotIntent(pin,laws,q,None),hkb_binding=b,budget=100000)
