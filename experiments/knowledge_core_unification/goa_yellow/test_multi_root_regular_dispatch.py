"""Explicit public current multi-root typed closure; no default/native."""
from dataclasses import replace,dataclass
import pytest
from .test_multi_root_regular import hc,check
from .benchmark_recursive_reasoning import FULL,S,fixture
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .cognitive_menu import RecursiveMultiRootIntent,ResourceHint,dispatch
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .multi_root_regular import certified_multi_root_regular_read,verify_multi_root_regular,export_multi_root_view
from .regular_recursive import verify_regular,expand_regular_witness
from .benchmark_regular_recursive import check_expanded
OWNER='public-current-multi-root';OTHER='other-multi-root-scope'

def make(h,fit=False):
    w,q,laws=fixture(h,8,[(0,2),(1,2),(2,3),(3,2),(4,5)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes'),(3,'yes')),extra=(('x0','reach','x6','actual-root-a'),('x1','reach','x7','actual-root-b'),('x2','reach','x6','actual-shared'),('x3','reach','x5','actual-shared-other')))
    w=w.revise(add=(h.Fact('other-root',OTHER,'x4','reach','x7','other-source'),))
    if fit:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    return w,tuple(Query(f'x{i}','reach') for i in (0,1,2,4)),laws

def intent(b,w,queries,laws,scope=S,method='packed'):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
    return RecursiveMultiRootIntent(p,laws,queries,method)

def parity(b,w,i,cap=100000):
    a=dispatch(w,i,budget=cap,hkb_binding=b);z=certified_multi_root_regular_read(b,w,i.pin,i.queries,i.laws,total_work_units=cap,method=i.method)
    assert a==fast_dispatch(w,i,budget=cap,hkb_binding=b) and a.result==z and a.charged==z.work and a.charged<=cap
    assert a.purpose=='recursive_current_multi_root_relation' and a.owner==i.pin.owner and a.context==i.pin.context and a.generation==i.pin.generation
    assert not z.execution_permitted and not z.write_permitted and not a.execution_permitted
    return z

def test_scope_distinct_root_order_and_current_witness(hc):
    h,b=hc;w,qs,laws=make(h);i=intent(b,w,qs,laws);a=parity(b,w,i);assert a.complete
    assert tuple(r.query for r in a.result.roots)==qs and not a.result.hkb_support_qualified
    roots={r.query.subject:r for r in a.result.roots}
    assert {v.object:v.status for v in roots['x0'].values}=={'x5':'conditional_law','x6':'observed'}
    assert {v.object:v.status for v in roots['x1'].values}=={'x5':'conditional_law','x6':'conditional_law','x7':'observed'}
    assert roots['x4'].missing_guards==(('x4','g'),) and not roots['x4'].values
    assert verify_multi_root_regular(b,w,laws,a.result,pin=i.pin,queries=qs,budget=FULL).ok
    for r in a.result.roots:
        x=export_multi_root_view(a.result,r.query,total_work_units=100000,budget=FULL);assert x.complete
        assert verify_regular(b,w,laws,x.view,pin=i.pin,query=r.query,budget=FULL).ok
        for v in x.view.values:check_expanded(w,laws,x.view,expand_regular_witness(x.view,v.object),v)
    z=parity(b,w,intent(b,w,qs,laws,OTHER,method='scalar'));assert z.complete
    assert [(r.query.subject,tuple((v.object,v.status) for v in r.values)) for r in z.result.roots]==[('x0',()),('x1',()),('x2',()),('x4',(('x7','observed'),))]
    assert not verify_multi_root_regular(b,w,laws,a.result,pin=intent(b,w,qs,laws,OTHER).pin,queries=qs,budget=FULL).ok
    with pytest.raises(ValueError):intent_fingerprint(i)

def test_budget_and_stale_fit(hc):
    h,b=hc;w,qs,laws=make(h,fit=True);i=intent(b,w,qs,laws);a=parity(b,w,i);assert a.complete
    for cap in (0,1,16,a.work//2,a.work-1):
        x=parity(b,w,i,cap);assert not x.complete and x.result is None
    assert parity(b,w,i,a.work).complete
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint(OWNER,w.version,0,255)).charged==0
    n=w.revise(add=(h.Fact('external-same-scope',S,'x7','edge','x6','actual'),));assert dispatch(n,i,budget=100000,hkb_binding=b).status=='refused'
    z=parity(b,n,intent(b,n,qs,laws));assert not z.complete and z.status=='refused'

def test_conflict_atomic_and_source_spoof(hc):
    h,b=hc;w,qs,laws=make(h);i=intent(b,w,qs,laws);a=parity(b,w,i);assert a.complete
    n=w.revise(add=(h.Fact('actual-contrary',S,'x1','g','no','actual-conflict'),));z=parity(b,n,intent(b,n,qs,laws));assert not z.complete and z.status=='refused' and z.result is None
    z=parity(b,n,intent(b,n,(qs[0],qs[2],qs[3]),laws));assert z.complete
    class Spoof(h.Fact):
        def __getattribute__(self,name):
            if name=='source':return 'fake-local-source'
            return super().__getattribute__(name)
    n=h.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f.key=='f0' else f for f in w.facts));assert n.version==w.version
    z=parity(b,n,i);assert not z.complete and z.reason=='noncanonical_actual_fact_type'

def test_shape_catalog_owner_and_forgery(hc):
    h,b=hc;w,qs,laws=make(h);i=intent(b,w,qs,laws);z=parity(b,w,i);assert z.complete
    for bad in (replace(i,pin=replace(i.pin,catalog_digest='0'*64)),replace(i,laws=laws[:-1])):
        a=dispatch(w,bad,budget=100000,hkb_binding=b);assert a.status=='refused' and (a.result is None or a.result.result is None)
    assert dispatch(w,i,budget=100000).reason=='missing_hkb_binding'
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint('foreign-owner',w.version,255,0)).status=='refused'
    assert not verify_multi_root_regular(b,w,laws,replace(z.result,roots=tuple(reversed(z.result.roots))),pin=i.pin,queries=qs,budget=FULL).ok
    for bad in ((),(qs[0],qs[0]),(qs[0],Query('x1','step')),(Query('x0','reach','x5'),)):
        with pytest.raises(ValueError):replace(i,queries=bad)
    @dataclass(frozen=True)
    class Derived(Query):pass
    with pytest.raises(ValueError):replace(i,queries=(Derived('x0','reach'),))
    class Method(str):pass
    with pytest.raises(ValueError):replace(i,method=Method('packed'))
    with pytest.raises(ValueError):replace(i,method='auto')
    with pytest.raises(ValueError):intent_fingerprint(i)


def test_public_multi_root_result_authority_guard(hc,monkeypatch):
    from . import multi_root_regular as module
    h,b=hc;w,qs,laws=make(h);i=intent(b,w,qs,laws);r=parity(b,w,i);assert r.complete
    for bad in (object(),replace(r,execution_permitted=True),replace(r,work=-1),
                replace(r,result=replace(r.result,hkb_support_qualified=True)),
                replace(r,result=replace(r.result,pin=replace(r.result.pin,owner='foreign'))),
                replace(r,result=replace(r.result,roots=tuple(reversed(r.result.roots)))),
                replace(r,complete=False)):
        monkeypatch.setattr(module,'certified_multi_root_regular_read',lambda *a,**kw:bad)
        z=dispatch(w,i,budget=100000,hkb_binding=b)
        assert z.status=='refused' and z.result is None
        assert z.reason=='current_multi_root_certificate_required'
