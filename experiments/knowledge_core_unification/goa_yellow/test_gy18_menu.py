"""Public exact selected-group reuse and typed structural hypothesis intervals."""
import os
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .cognitive_menu import dispatch,LogicalAlternativesIntent,GraphIntent
from .shared_logical_alternatives import read_shared_logical_alternatives
from .extraction import GraphRequest

@pytest.fixture
def actual():
    path=os.environ.get('GOA_HKB_CORE_PATH')
    if not path:pytest.skip('actual pinned HKB required')
    from .test_logical_alternatives import LogicalAlternativesTests as _LogicalFixture
    h=load_core(path);b=bind_hkb_read(h.read);f=_LogicalFixture()
    f.h=h;f.b=b
    return h,b,f

def test_shared_selected_logical_public_exact(actual):
    _,b,f=actual
    for kind in ('same','flat_distinct','nested','recursive','recursive_unknown','conflict'):
        w,t,n=f.make(kind)
        for policy in ('shared_fair','shared_sequential'):
            i=LogicalAlternativesIntent(t,policy)
            for cap in (0,4096,100000):
                direct=read_shared_logical_alternatives(b,w,t,n,budget=cap,policy=policy)
                r=dispatch(w,i,budget=cap,hkb_binding=b,navigation=n)
                assert r.result==direct and r.charged==direct.work<=cap
                assert not r.execution_permitted

def test_relaxed_intervals_public_hypothesis_and_actual_bound(actual):
    h,b,_=actual
    # Functional conflict alongside same-slot nonexclusive facts.
    w=h.Map({'a':'T','b':'T','c':'T','d':'T'},
            (h.Role('f','T','T',True),h.Role('r','T','T',False)),
            (h.Fact('p1','C','a','f','b','g1'),h.Fact('p2','C','a','f','c','g2'),
             h.Fact('p3','C','a','r','d','g1'),h.Fact('p4','C','a','r','d','g2')))
    q=GraphRequest('owner',w.version,'C',('f','r'),subjects=('a',),expected_scope_version=w.scope_versions['C'])
    for purpose in ('kplex_interval','quasiclique_interval'):
        for method in ('direct_cover','weighted_cover'):
            i=GraphIntent(q,purpose,method)
            for cap in (0,64,256,1024,100000):
                r=dispatch(w,i,budget=cap,hkb_binding=b)
                assert r.charged<=cap and not r.execution_permitted
                if r.result is not None:
                    assert r.status=='relaxed_hypothesis_interval' and r.result.epistemic_kind=='hypothesis'
                    assert 0<=r.result.L<=r.result.U<=4
                    assert r.independently_certified==(r.result.L==r.result.U)
            assert r.status=='relaxed_hypothesis_interval'
            # The conflict pair cannot coexist, exact optimum <=3.
            assert r.result.L<=3<=r.result.U
            assert dispatch(w,i,budget=100000).status=='refused'
            assert dispatch(w,i,budget=100000,hkb_binding=b,audit_mode='legacy_shape').status=='refused'
            assert dispatch(w.revise(retract=('p1',)),i,budget=100000,hkb_binding=b).status=='refused'

def test_public_integrated_v3_demo(actual):
    from .integration_demo_v3 import run
    h,_,_=actual
    r=run(h)
    assert len(r['rows'])==36 and r['hkb_writes']==r['GOA_physical_ticks']==0
    assert all(not x['execution_permitted'] for x in r['rows'])
