import os
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,oracle,fixture
from .benchmark_regular_recursive import mixed,semantics,check_expanded
from .benchmark_regular_trie import fixture as sparse_fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_trie import certified_trie_regular
from .regular_prefix import certified_prefix_regular
from .regular_trie_verify import verify_trie_regular
from .regular_recursive import verify_regular,expand_regular_witness
@pytest.fixture(scope='module')
def hc():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p:pytest.skip('external pinned actual U16 core required')
    h=load_core(p);return h,bind_hkb_read(h.read)

def test_mixed_current_oracle(hc):
    c,b=hc
    for s in range(93150,93190):
        w,q,laws=mixed(c,s);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        expect=oracle(w,q,laws)
        for fn in (certified_trie_regular,certified_prefix_regular):
            r=fn(b,w,pin,q,laws,total_work_units=1000000,budget=FULL,shared_verify=True)
            assert r.complete and semantics(r.result)==expect
            assert verify_regular(b,w,laws,r.result,pin=pin,query=q,budget=FULL).ok
            for v in r.result.values:check_expanded(w,laws,r.result,expand_regular_witness(r.result,v.object),v)

def test_guard_and_unknown_cycle(hc):
    c,b=hc
    for seed,guarded,gs in ((False,False,()),(True,True,()),(True,True,((0,'yes'),(0,'no')))):
        w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=seed,guarded=guarded,guards=gs)
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        r=certified_trie_regular(b,w,pin,q,laws,total_work_units=1000000,budget=FULL)
        expected=oracle(w,q,laws)
        if expected[0]=='refused':assert not r.complete and r.result is None
        else:assert r.complete and semantics(r.result)==expected

def test_independent_verifier_rejects_omitted_alternative_and_tamper(hc):
    c,b=hc;w,q,laws=sparse_fixture(c,24,3,'shared',931899)
    pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    r=certified_trie_regular(b,w,pin,q,laws,total_work_units=1000000,budget=FULL)
    assert r.complete
    assert verify_trie_regular(b,w,laws,r.result,pin=pin,query=q,budget=FULL).ok
    assert len(r.result.tree)>1
    bad=replace(r.result,tree=r.result.tree[:-1])
    assert not verify_trie_regular(b,w,laws,bad,pin=pin,query=q,budget=FULL).ok
    if r.result.values:
        bad=replace(r.result,values=r.result.values[:-1])
        assert not verify_trie_regular(b,w,laws,bad,pin=pin,query=q,budget=FULL).ok
    for cap in range(0,r.work,137):
        x=certified_trie_regular(b,w,pin,q,laws,total_work_units=cap,budget=FULL)
        assert not x.complete and x.result is None and x.work<=cap

def test_stale_fit_and_ineligible(hc):
    c,b=hc
    for kw in ({'stale':True},{'functional':True}):
        w,q,laws=fixture(c,6,[(0,1)],direction='right',**kw);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        r=certified_trie_regular(b,w,pin,q,laws,total_work_units=1000000,budget=FULL)
        assert not r.complete and r.result is None

@pytest.mark.parametrize('cache_cap,min_prefix',[(0,1),(4096,1),(4096,2)])
def test_query_wide_prefix_current_only(hc,cache_cap,min_prefix):
    c,b=hc
    for s in range(93800,93820):
        w,q,laws=mixed(c,s);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        r=certified_prefix_regular(b,w,pin,q,laws,total_work_units=1000000,budget=FULL,query_wide=True,shared_verify=True,max_prefix_entries=cache_cap,min_shared_prefix=min_prefix)
        assert r.complete and semantics(r.result)==oracle(w,q,laws)
        assert verify_regular(b,w,laws,r.result,pin=pin,query=q,budget=FULL).ok

def test_wide_independent_omitted_path_and_value(hc):
    from .regular_prefix_verify import verify_prefix_regular
    c,b=hc;w,q,laws=sparse_fixture(c,48,3,'shared',991871)
    pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    r=certified_prefix_regular(b,w,pin,q,laws,total_work_units=1000000,budget=FULL,query_wide=True,shared_verify=True,min_shared_prefix=2)
    assert r.complete and len(r.result.tree)>1
    def verify(z):
        return verify_prefix_regular(b,w,laws,z,pin=pin,query=q,budget=FULL,query_wide=True,min_shared_prefix=2)
    assert verify(r.result).ok
    assert not verify(replace(r.result,tree=r.result.tree[:-1])).ok
    if r.result.values:assert not verify(replace(r.result,values=r.result.values[:-1])).ok
    for cap in (0,1,r.work//2,r.work-1):
        a=certified_prefix_regular(b,w,pin,q,laws,total_work_units=cap,budget=FULL,query_wide=True,shared_verify=True,min_shared_prefix=2)
        assert not a.complete and a.result is None and a.work<=cap
