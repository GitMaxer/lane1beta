"""Actual HKB multi-root packed/current logical proof verification."""
from dataclasses import replace
from collections import Counter
import os,random
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .benchmark_regular_recursive import mixed,check_expanded
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .regular_recursive import certified_regular_read,verify_regular,expand_regular_witness
from .multi_root_regular import certified_multi_root_regular_read,verify_multi_root_regular,export_multi_root_view

@pytest.fixture(scope='module')
def hc():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p:pytest.skip('requires pinned actual HKB')
    h=load_core(p);return h,bind_hkb_read(h.read)


def solve(b,w,queries,laws,method='packed',cap=1000000,budget=FULL):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    return certified_multi_root_regular_read(b,w,p,queries,laws,method=method,total_work_units=cap,budget=budget),p

def semantics(r):return tuple((a.query,a.status,tuple((v.object,v.status) for v in a.values),a.missing_guards) for a in r.roots)

def check(b,w,queries,laws,*,expand=True):
    out=[]
    for method in ('packed','scalar'):
        a,p=solve(b,w,queries,laws,method=method);assert a.complete,(method,a.reason)
        assert verify_multi_root_regular(b,w,laws,a.result,pin=p,queries=queries,budget=FULL).ok
        assert not a.result.hkb_support_qualified and not a.execution_permitted and not a.write_permitted
        for root in a.result.roots:
            z=certified_regular_read(b,w,p,root.query,laws,total_work_units=1000000,budget=FULL);assert z.complete
            assert (z.status,tuple((v.object,v.status) for v in z.result.values),z.result.missing_guards)==(root.status,tuple((v.object,v.status) for v in root.values),root.missing_guards)
            if expand:
                x=export_multi_root_view(a.result,root.query,total_work_units=1000000,budget=FULL);assert x.complete
                assert verify_regular(b,w,laws,x.view,pin=p,query=root.query,budget=FULL).ok
                for v in x.view.values:
                    witness=expand_regular_witness(x.view,v.object);check_expanded(w,laws,x.view,witness,v)
        out.append(a)
    assert semantics(out[0].result)==semantics(out[1].result)
    return out[0],p


def test_shared_root_identity_observed_vs_conditional_and_missing(hc):
    h,b=hc;w,q,laws=fixture(h,8,[(0,2),(1,2),(2,3),(3,2),(4,5)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes'),(3,'yes')),extra=(('x0','reach','x6','actual-root-a'),('x1','reach','x7','actual-root-b'),('x2','reach','x6','actual-shared'),('x3','reach','x5','actual-shared-other'),('x5','reach','x4','actual-disjoint')))
    qs=tuple(Query(f'x{i}','reach') for i in (0,1,2,4));a,p=check(b,w,qs,laws)
    roots={r.query.subject:r for r in a.result.roots}
    assert {v.object:v.status for v in roots['x0'].values}=={'x5':'conditional_law','x6':'observed'}
    assert {v.object:v.status for v in roots['x1'].values}=={'x5':'conditional_law','x6':'conditional_law','x7':'observed'}
    assert {v.object:v.status for v in roots['x2'].values}=={'x5':'conditional_law','x6':'observed'}
    assert not roots['x4'].values and roots['x4'].missing_guards==(('x4','g'),)
    # At least one shared group: roots x0/x1 arrive at x2 same wave, actual
    # current h observation differs only in per-root observed status.
    assert any(g.roots.bit_count()>1 for g in a.result.link_groups)
    assert any(g.roots.bit_count()>1 for g in a.result.acceptance_groups)


def test_conflict_atomic_unrelated_scope_and_local_actual_guard(hc):
    h,b=hc;w,q,laws=fixture(h,8,[(0,2),(1,3)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes'),(3,'yes'),(3,'no')),extra=(('x2','reach','x6','actual-safe'),))
    qs=(Query('x0','reach'),Query('x1','reach'))
    a,p=solve(b,w,qs,laws);assert not a.complete and a.status=='refused' and a.result is None
    direct=certified_regular_read(b,w,p,qs[0],laws,total_work_units=1000000,budget=FULL);assert direct.complete
    # Conflicting unreachable slot not in requested root closure, current
    # proof can still qualify the other explicit roots.
    a,p=check(b,w,(qs[0],Query('x4','reach')),laws);assert a.complete
    # Actual source spoof exposed through one root refuses whole batch.
    class Spoof(h.Fact):
        def __getattribute__(self,name):
            if name=='source':return 'fake-source'
            return super().__getattribute__(name)
    n=h.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f.key=='f0' else f for f in w.facts));assert n.version==w.version
    z,_=solve(b,n,(qs[0],Query('x4','reach')),laws);assert not z.complete and z.reason=='noncanonical_actual_fact_type'
    assert not verify_multi_root_regular(b,n,laws,a.result,pin=p,queries=(qs[0],Query('x4','reach')),budget=FULL).ok
    # Scope is pin-owned; other-scope row never enters current root answer.
    n=w.revise(add=(h.Fact('other','other','x4','reach','x7','foreign-source'),));a,np=check(b,n,(qs[0],Query('x4','reach')),laws);assert not a.result.roots[1].values
    assert not verify_multi_root_regular(b,n,laws,a.result,pin=p,queries=(qs[0],Query('x4','reach')),budget=FULL).ok


def test_caps_forged_root_masks_acceptance_and_stale_fit(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,2),(1,2),(2,3)],direction='right',seed=False,extra=(('x2','reach','x5','shared-seed'),))
    laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws);qs=(Query('x0','reach'),Query('x1','reach'))
    a,p=check(b,w,qs,laws)
    for cap in (0,1,16,a.work//2,a.work-1):
        z,_=solve(b,w,qs,laws,cap=cap);assert not z.complete and z.result is None and z.work<=cap
    assert solve(b,w,qs,laws,cap=a.work)[0].complete
    r=a.result
    def v(z):return verify_multi_root_regular(b,w,laws,z,pin=p,queries=qs,budget=FULL).ok
    assert not v(replace(r,link_groups=(replace(r.link_groups[0],roots=2),*r.link_groups[1:])))
    assert not v(replace(r,acceptance_groups=r.acceptance_groups[:-1]))
    assert not v(replace(r,roots=(replace(r.roots[0],values=()),*r.roots[1:])))
    assert not v(replace(r,execution_permitted=0))
    assert not v(replace(r,root_state_incidence=r.root_state_incidence+1))
    x=export_multi_root_view(r,qs[0],total_work_units=1000000,budget=FULL);assert x.complete
    for cap in (0,1,x.work//2,x.work-1):assert not export_multi_root_view(r,qs[0],total_work_units=cap,budget=FULL).complete
    assert export_multi_root_view(r,qs[0],total_work_units=x.work,budget=FULL).complete
    n=w.revise(add=(h.Fact('external-same-scope',S,'x4','edge','x5','external'),));z,_=solve(b,n,qs,laws);assert not z.complete and z.status=='refused'
    for bad in ((),(qs[0],qs[0]),(qs[0],Query('x1','step')),(Query('unknown','reach'),),(Query('x0','reach','x5'),)):
        z,_=solve(b,w,bad,laws);assert not z.complete and z.result is None


def test_fresh_mixed_typed_and_multiword_masks(hc):
    h,b=hc
    for i in range(24):
        seed=25011241+337*i;w,q,laws=mixed(h,seed);domain=w.schema[q.predicate].domain
        roots=tuple(Query(a,q.predicate) for a,k in w.entities.items() if k==domain)[:4];check(b,w,roots,laws)
    # More than 64 roots, all exact root membership masks still explicit.
    w,q,laws=fixture(h,70,[(i,i+1) for i in range(69)]+[(69,0)],direction='right',seed=False,extra=(('x0','reach','x69','actual-cycle-seed'),))
    qs=tuple(Query(f'x{i}','reach') for i in range(70));a,p=solve(b,w,qs,laws,cap=1000000);assert a.complete,a.reason
    assert len(a.result.roots)==70 and all(tuple(v.object for v in r.values)==('x69',) for r in a.result.roots)
    assert a.result.roots[0].values[0].status=='observed' and all(r.values[0].status=='conditional_law' for r in a.result.roots[1:])
    assert any(g.roots.bit_length()>64 for g in a.result.link_groups)
    for i in (0,35,69):
        x=export_multi_root_view(a.result,qs[i],total_work_units=1000000,budget=FULL);assert x.complete and verify_regular(b,w,laws,x.view,pin=p,query=qs[i],budget=FULL).ok
