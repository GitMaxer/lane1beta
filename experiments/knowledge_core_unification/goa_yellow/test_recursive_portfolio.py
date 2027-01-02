import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_portfolio import mk,background,EXPECTED,METHODS,sem
from .benchmark_recursive_reasoning import oracle,FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .recursive_portfolio import classify_recursive,recursive_portfolio_read

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def prep(core,case):
    w,q,laws=case;b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);return b,w,p,q,laws

def run(c,cap=FULL.max_work_units):return recursive_portfolio_read(*c,budget=FULL,total_work_units=cap)

def test_exact_grammar_families_shape_only(core):
    for i,(family,op) in enumerate(EXPECTED.items()):
        c=prep(core,mk(core,family,12,91000+i));a=classify_recursive(*c,budget=FULL)
        assert a.status=='admitted' and a.preferred==op and op in a.eligible and not a.semantic_result and not a.execution_permitted and not a.write_permitted
        r=run(c);assert r.complete and r.operator==op and r.fallback_reason is None and not r.execution_permitted and not r.write_permitted
        assert sem(r.result,op)==oracle(c[1],c[3],c[4])

def test_competing_inactive_law_not_omitted(core):
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction='right',guards=[(0,'no')])
    # Even inactive guard cannot make unsupported grammar eligible for a
    # specialized operator; complete catalog shape is statically considered.
    competitor=core.Law('alt_left',('reach','edge'),'step',guard=('g','yes'));c=prep(core,(w,q,laws+(competitor,)));a=classify_recursive(*c,budget=FULL)
    assert a.kind=='mixed_general' and a.eligible==('generic',) and run(c).complete
    stale=replace(competitor,fit_versions=((S,'stale'),));c=prep(core,(w,q,laws+(stale,)));r=run(c)
    assert r.status=='refused' and r.operator is None and r.result is None and r.fallback_reason is None

def test_conflict_never_fallback_and_stale_catalog(core):
    c=prep(core,fixture(core,6,[(0,1),(1,2)],direction='right',guarded=True,guards=[(0,'yes'),(0,'no')]))
    r=run(c);assert r.admission.status=='admitted' and r.operator=='right_regular' and r.status=='refused' and r.result is None and r.fallback_reason is None
    b,w,p,q,laws=c;new=w.revise(retract=('f0',));r=run((b,new,p,q,laws));assert r.status=='refused' and r.operator is None
    r=run((b,w,p,q,laws[:-1]));assert r.status=='refused' and r.operator is None

def test_paid_admission_reuse_and_background(core):
    w,q,laws=mk(core,'left_regular',24,91001);w,laws=background(core,w,laws,96);c=prep(core,(w,q,laws))
    a=classify_recursive(*c,budget=FULL);r=run(c);assert a.status=='admitted' and r.complete and r.operator=='left_global' and len(a.selected_laws)<len(laws)
    known=METHODS[r.operator](*c,budget=FULL,total_work_units=FULL.max_work_units);assert known.complete and sem(r.result,r.operator)==sem(known.result,r.operator)
    duplicate=a.work+known.work;assert r.work<duplicate and r.read_work>=a.work and r.work==r.read_work+r.verification_work
    # Externally emitted grammar receipt cannot substitute for explicit laws.
    b,w,p,q,laws=c;assert not run((b,w,p,q,())).complete

def test_pooled_exact_cap_no_partial_and_generic_control(core):
    c=prep(core,mk(core,'narrow_right',8,91001));r=run(c);assert r.complete
    for cap in range(r.work):
        x=run(c,cap);assert not x.complete and x.result is None and x.work<=cap
    assert run(c,r.work).complete
    g=recursive_portfolio_read(*c,budget=FULL,total_work_units=FULL.max_work_units,policy='generic');assert g.complete and g.operator=='generic' and sem(g.result,'generic')==sem(r.result,r.operator)
    assert g.admission.preferred=='narrow'
