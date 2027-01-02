"""Public GY17 entrypoints preserve exact detached operator results and caps."""
import os
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .test_navigation_clarification import fixture
from .cognitive_menu import (dispatch,LogicalReuseIntent,LogicalAlternativesIntent,
                             ClarificationIntent)
from .logical_orchestration import LogicalTask
from .proofs import Query
from .samecall_logical_reuse import orchestrate_reused
from .logical_alternatives import read_logical_alternatives
from .navigation_clarification import clarify_navigation

@pytest.fixture
def actual():
    path=os.environ.get('GOA_HKB_CORE_PATH')
    if not path:pytest.skip('actual pinned HKB required')
    from .test_logical_alternatives import LogicalAlternativesTests as _LogicalFixture
    h=load_core(path);b=bind_hkb_read(h.read);f=_LogicalFixture()
    f.h=h;f.b=b
    return h,b,f

def test_logical_reuse_public_exact(actual):
    _,b,f=actual
    for kind in ('same','flat_same','nested','recursive','recursive_unknown','conflict'):
        w,t,_=f.make(kind);task=LogicalTask(t.pin,t.laws,Query('a','head'))
        for cap in (0,128,4096,100000):
            direct=orchestrate_reused(b,w,task,budget=cap)
            r=dispatch(w,LogicalReuseIntent(task),budget=cap,hkb_binding=b)
            assert r.result==direct and r.charged==direct.work<=cap
            assert not r.execution_permitted
        assert dispatch(w,LogicalReuseIntent(task),budget=100000).status=='refused'

def test_selected_logical_public_exact(actual):
    _,b,f=actual
    for kind in ('same','flat_distinct','recursive','recursive_unknown','conflict'):
        w,t,n=f.make(kind);i=LogicalAlternativesIntent(t)
        for cap in (0,4096,100000):
            direct=read_logical_alternatives(b,w,t,n,budget=cap,policy='sequential')
            r=dispatch(w,i,budget=cap,hkb_binding=b,navigation=n)
            assert r.result==direct and r.charged==direct.work<=cap
            assert not r.execution_permitted
        assert dispatch(w,i,budget=100000,hkb_binding=b).status=='refused'

def test_clarification_public_scope_and_budget(actual):
    h,b,_=actual;w,n,batch,menu=fixture(h,987601,kind='trap')
    i=ClarificationIntent(n,menu)
    for cap in (0,4096,200000):
        direct=clarify_navigation(b,w,n,batch,menu=menu,total_work_units=cap,method='bounded_exact')
        r=dispatch(w,i,budget=cap,hkb_binding=b,navigation=batch)
        assert r.result==direct and r.charged==direct.work_units<=cap
        assert not r.execution_permitted
    assert not r.result.identity_verified and r.result.tree_independently_verified
    stale=w.revise(retract=('head0',))
    assert dispatch(stale,i,budget=200000,hkb_binding=b,navigation=batch).status=='refused'
    with pytest.raises(ValueError):replace(i,menu=(menu[0],menu[0]))
