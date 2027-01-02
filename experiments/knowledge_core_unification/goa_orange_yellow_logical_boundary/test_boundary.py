import os,json
from pathlib import Path
import pytest
from .witness import load_pinned,run,PINS

def check(r):
    assert r['yellow_head']==PINS['yellow_head']and r['hkb_ultimate_head']==PINS['hkb_ultimate_head']
    assert len(r['rows'])==3 and not r['source_identity_verified']and not r['production_association_permitted']and r['native_ticks']==0
    for row in r['rows']:
        assert row['geometric_winner_unchanged_after_revoke']
        cases=row['cases'];assert len(cases)==16
        for k in ('full_same','full_ambiguous_geometry_same'):
            a=cases[k];assert a['status']=='detached_conditional_agreement'and tuple(a['conditional_values'])==('x',)
            assert a['orange_scope_complete']and a['yellow_complete']and a['yellow_qualified']
        for k,a in cases.items():
            assert not a.get('execution_permitted',False)and not a.get('production_association_permitted',False)and not a.get('source_identity_verified',False)
            if k not in ('full_same','full_ambiguous_geometry_same','independent_yellow_same'):assert not a.get('conditional_values')
        assert cases['lazy_same_blocked']['orange_unread']>0 and cases['lazy_same_blocked']['yellow_status'] is None
        assert cases['unread_loser_revoke_full']['orange_status']=='partial_scope'
        assert cases['full_ambiguous_geometry_same']['orange_status']=='ambiguous_geometry'
        assert cases['omitted_alternative']['status']=='explicit_selected_inventory_mismatch'
        assert cases['map_clone']['orange_calls']==cases['map_aba']['orange_calls']==cases['orange_clone']['orange_calls']==0

def test_stored_exact_fixture_boundary():
    r=json.loads((Path(__file__).parent/'RESULTS.json').read_text());check(r)
    assert r['actual_imported_module_pins']['logical_alternatives.py']==PINS['yellow_files']['logical_alternatives.py']

def test_actual_pinned_yellow_gy17_current_scope():
    h=os.environ.get('G59_HKB_CORE');y=os.environ.get('G59_YELLOW_SOURCE')
    if not h or not y:pytest.skip('independently supplied exact GY17/HKB source required')
    h,m,used=load_pinned(h,y);r=run(h,m);check(r)
    assert len(used)==30

def test_no_arbitrary_verifier_or_postload_replacement():
    from types import SimpleNamespace
    from dataclasses import replace
    from .witness import yellow_fixture,DetachedScopeSession,orange_fixture
    from ..goa_orange_integration.role_refinement_batch import RoleBatchRequest
    h=os.environ.get('G59_HKB_CORE');y=os.environ.get('G59_YELLOW_SOURCE')
    if not h or not y:pytest.skip('independently supplied exact GY17/HKB source required')
    h,m,_=load_pinned(h,y);body,z=orange_fixture(23119,n=2,mode='easy');w,b,t,n=yellow_fixture(h,m,'conflict')
    pairs=tuple((x.anchor,k)for x,k in zip(z[0].candidates,('a','b'),strict=True))
    fake=SimpleNamespace(read_logical_alternatives=lambda *a,**kw:SimpleNamespace(status='invariant_conditional_over_selected',invariant_conditional_values=('forged',)))
    with pytest.raises(ValueError):DetachedScopeSession(body,w,pairs,fake,b)
    sess=DetachedScopeSession(body,w,pairs,m['_verifier'],b)
    req=RoleBatchRequest(z,9,'fixed')
    result=sess.evaluate(body,w,req,t,n);assert result.status=='yellow_no_conditional_agreement'
    original=m['logical_alternatives'].read_logical_alternatives
    try:
        m['logical_alternatives'].read_logical_alternatives=fake.read_logical_alternatives
        bad=sess.evaluate(body,w,req,t,n)
        assert bad.status=='yellow_verifier_contract_failure'and bad.orange_calls==0 and not bad.conditional_values
    finally:m['logical_alternatives'].read_logical_alternatives=original

def test_no_caller_assembled_exact_type_binding():
    from dataclasses import replace
    from types import FunctionType
    from .witness import yellow_fixture,DetachedScopeSession,orange_fixture
    import pytest
    h=os.environ.get('G59_HKB_CORE');y=os.environ.get('G59_YELLOW_SOURCE')
    if not h or not y:pytest.skip('independently supplied exact GY17/HKB source required')
    h,m,_=load_pinned(h,y);body,z=orange_fixture(23123,n=2,mode='easy');w,b,t,n=yellow_fixture(h,m,'same')
    pairs=tuple((x.anchor,k)for x,k in zip(z[0].candidates,('a','b'),strict=True))
    other=m['hkb_direct'].bind_hkb_read(h.read)
    assert other is not b and type(other)is type(b)
    with pytest.raises(ValueError):DetachedScopeSession(body,w,pairs,m['_verifier'],other)
    def fake(*args,**kwargs):raise AssertionError('unapproved read')
    fn=FunctionType(fake.__code__,h.read.__globals__)
    forged=replace(b,read_fn=fn,code_pins=(fn.__code__,*b.code_pins[1:]))
    assert m['hkb_direct']._binding_current(forged) # self-consistent caller pins insufficient
    with pytest.raises(ValueError):DetachedScopeSession(body,w,pairs,m['_verifier'],forged)
