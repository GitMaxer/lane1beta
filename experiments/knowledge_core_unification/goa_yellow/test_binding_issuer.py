"""Public GY18 graph/shared logical/nested revision receiver binding forgery.
Actual pinned HKB only; no arbitrary Python code injection or runtime patch.
"""
import os
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read,_binding_current
from .cognitive_menu import dispatch,GraphIntent,LogicalAlternativesIntent
from .extraction import GraphRequest

from .test_nested_revision_verify import fixture,make,run

@pytest.fixture
def actual():
    p=os.environ.get('GOA_HKB_CORE_PATH') or os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p:pytest.skip('actual pinned HKB required')
    h=load_core(p);return h,bind_hkb_read(h.read)

@pytest.mark.parametrize('solver',['direct_cover','weighted_cover'])
@pytest.mark.parametrize('forge',['copy','wrong_sha'])
def test_relaxed_interval_rejects_unissued_and_wrong_sha_binding(actual,solver,forge):
    h,b=actual
    w=h.Map({'a':'T','b':'T','c':'T'},
            (h.Role('f','T','T',False),),
            (h.Fact('p1','C','a','f','b','g1'),h.Fact('p2','C','a','f','c','g2')))
    q=GraphRequest('owner',w.version,'C',('f',),subjects=('a',),expected_scope_version=w.scope_versions['C'])
    i=GraphIntent(q,'kplex_interval',solver)
    good=dispatch(w,i,budget=100000,hkb_binding=b)
    assert good.status=='relaxed_hypothesis_interval'
    bad=replace(b) if forge=='copy' else replace(b,source_sha256='0'*64)
    assert bad is not b
    r=dispatch(w,i,budget=100000,hkb_binding=bad)
    assert r.status=='refused' and r.result is None

def test_logical_alternatives_reject_unissued_copy(actual):
    from .test_logical_alternatives import LogicalAlternativesTests
    h,b=actual;f=LogicalAlternativesTests();f.h=h;f.b=b
    w,t,n=f.make('same')
    good=dispatch(w,LogicalAlternativesIntent(t,'shared_fair'),budget=100000,hkb_binding=b,navigation=n)
    assert good.result is not None
    fake=replace(b);assert fake==b and fake is not b
    r=dispatch(w,LogicalAlternativesIntent(t,'shared_fair'),budget=100000,hkb_binding=fake,navigation=n)
    assert r.status=='refused'

def test_nested_revision_reject_unissued_copy(actual):
    h,b=actual;fake=replace(b)
    w,q,laws=fixture(h);c=make(h,w,q,laws,b);baseline=run(c);assert baseline.ok
    denied=run((fake,*c[1:]))
    assert not denied.ok and denied.handle is None and not denied.values
    assert _binding_current(b) and not _binding_current(fake)
    # Legitimate independent issuance remains supported.
    newer=bind_hkb_read(h.read);assert _binding_current(newer) and newer is not b

def test_issued_binding_lifetime_weak_and_copied_value_rejected(actual):
    import gc,weakref,copy
    from .hkb_direct import _ISSUED_BINDINGS
    h,_=actual;issued=bind_hkb_read(h.read);i=id(issued);ref=weakref.ref(issued)
    assert _binding_current(issued)
    assert not _binding_current(copy.copy(issued))
    del issued;gc.collect()
    assert ref() is None and _ISSUED_BINDINGS.get(i) is None
