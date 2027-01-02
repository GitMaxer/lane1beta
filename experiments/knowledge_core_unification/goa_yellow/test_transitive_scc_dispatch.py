"""Explicit public nonlinear copy-SCC operator, actual current HKB."""
from dataclasses import replace,dataclass
import pytest
from .test_transitive_copy_scc import hc,fixture
from .benchmark_recursive_reasoning import FULL,S
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .cognitive_menu import RecursiveIntent,ResourceHint,dispatch
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .transitive_copy_scc import TransitiveSCCCertified,certified_transitive_scc_read,verify_transitive_scc,expand_transitive_witness,verify_expanded_transitive_witness
OWNER='transitive-explicit-owner';OTHER='other-transitive-scope'

def make(h,*,fit=False):
    w,q,laws=fixture(h,8,[(0,1),(1,2),(2,0),(2,3)],roles_n=3,guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes')),ternary=True,extra=(('x0','h0','x5','actual-direct'),('x3','p','y3','typed-left'),('y3','q','x4','typed-right')))
    w=w.revise(add=(h.Fact('other-actual',OTHER,'x0','h0','x7','other-source'),))
    if fit:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    return w,q,laws

def intent(b,w,q,laws,scope=S):
    pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
    return RecursiveIntent(pin,laws,q,'transitive_copy_scc')

def parity(b,w,i,cap=100000):
    a=dispatch(w,i,budget=cap,hkb_binding=b);direct=certified_transitive_scc_read(b,w,i.pin,i.query,i.laws,total_work_units=cap)
    assert a==fast_dispatch(w,i,budget=cap,hkb_binding=b) and a.result==direct and a.charged==direct.work and a.charged<=cap
    assert a.purpose=='recursive_conditional_relation' and a.owner==i.pin.owner and a.context==i.pin.context and a.generation==i.pin.generation
    assert not a.execution_permitted and type(direct) is TransitiveSCCCertified and not direct.execution_permitted and not direct.write_permitted
    return direct

def test_exact_public_current_scope_and_ordered_witness(hc):
    h,b=hc;w,q,laws=make(h);i=intent(b,w,q,laws)
    assert RecursiveIntent(i.pin,laws,q).operator=='delta'
    a=parity(b,w,i);assert a.complete and a.result.complete and not a.result.hkb_support_qualified
    assert {v.object:v.status for v in a.result.values}=={x:'observed' if x=='x5' else 'conditional_law' for x in ('x0','x1','x2','x3','x4','x5')}
    assert a.result.root_cycle.depth==3
    assert verify_transitive_scc(b,w,laws,a.result,pin=i.pin,query=q,budget=FULL).ok
    for t in ('x0','x4','x5'):
        x=expand_transitive_witness(a.result,t,total_work_units=100000,budget=FULL);assert x.complete
        assert verify_expanded_transitive_witness(b,w,laws,a.result,x,pin=i.pin,query=q,budget=FULL).ok
        assert x.nodes[-1].claim.object==t and not x.hkb_support_qualified and not x.execution_permitted
        for n in x.nodes:
            if n.kind=='observed':assert n.receipts and all(r.version==w.version and r.scope_version==w.scope_versions[S] and r.id!='other-actual' for r in n.receipts)
            else:assert not n.receipts and all(j<n.id for j in n.children)
    o=intent(b,w,q,laws,OTHER);z=parity(b,w,o);assert z.complete and [(x.object,x.status) for x in z.result.values]==[('x7','observed')]
    assert not verify_transitive_scc(b,w,laws,a.result,pin=o.pin,query=q,budget=FULL).ok
    with pytest.raises(ValueError):intent_fingerprint(i)

def test_no_fallback_unsupported_and_empty_ground(hc):
    h,b=hc;w,q,laws=make(h)
    for bad in (tuple(l for l in laws if l.key!='binary'),tuple(l for l in laws if l.key!='copy1'),tuple(replace(l,guard=('g','yes')) if l.key=='binary' else l for l in laws),tuple(replace(l,path=('edge','h1')) if l.key=='binary' else l for l in laws)):
        i=intent(b,w,q,bad);z=parity(b,w,i);assert not z.complete and z.status=='ineligible' and z.result is None
    # Generic default still reads its own supported linear/mixed semantics;
    # explicit specialization is not a hidden fallback.
    bad=tuple(l for l in laws if l.key!='binary');i=intent(b,w,q,bad)
    assert dispatch(w,RecursiveIntent(i.pin,bad,q),budget=100000,hkb_binding=b).result.complete
    w,q,laws=fixture(h,6,[],terminal=False);i=intent(b,w,q,laws);z=parity(b,w,i)
    assert z.complete and z.status=='unknown' and not z.result.values and z.result.root_cycle is None
    # No actual current grounding is created by cyclic copy/concat alone.
    n=w.revise(add=(h.Fact('direct',S,'x0','h0','x0','new-actual-root'),));ni=intent(b,n,q,laws);r=parity(b,n,ni)
    assert r.complete and r.result.root_cycle.depth==1 and [(x.object,x.status) for x in r.result.values]==[('x0','observed')]

def test_exact_caps_and_current_conflict_stale(hc):
    h,b=hc;w,q,laws=make(h,fit=True);i=intent(b,w,q,laws);r=parity(b,w,i);assert r.complete
    for cap in (0,1,16,r.work//2,r.work-1):
        x=parity(b,w,i,cap);assert not x.complete and x.result is None
    assert parity(b,w,i,r.work).complete
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint(OWNER,w.version,0,255)).charged==0
    n=w.revise(add=(h.Fact('external-same-scope',S,'x7','edge','x6','actual'),));assert dispatch(n,i,budget=100000,hkb_binding=b).status=='refused'
    ni=intent(b,n,q,laws);z=parity(b,n,ni);assert z.status=='refused' and z.result is None
    assert not verify_transitive_scc(b,n,laws,r.result,pin=ni.pin,query=q,budget=FULL).ok
    w,q,laws=make(h);n=w.revise(add=(h.Fact('actual-contrary-guard',S,'x1','g','no','contrary'),));ni=intent(b,n,q,laws);x=parity(b,n,ni);assert not x.complete and x.status=='refused'

def test_exact_query_catalog_resource_and_no_native(hc):
    h,b=hc;w,q,laws=make(h);i=intent(b,w,q,laws)
    for bad in (replace(i,pin=replace(i.pin,catalog_digest='0'*64)),replace(i,laws=laws[:-1])):
        x=dispatch(w,bad,budget=100000,hkb_binding=b);assert x.status=='refused' and (x.result is None or x.result.result is None)
    assert dispatch(w,i,budget=100000).reason=='missing_hkb_binding'
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint('foreign-owner',w.version,255,0)).status=='refused'
    with pytest.raises(ValueError):replace(i,query=Query('x0','h0','x1'))
    @dataclass(frozen=True)
    class DerivedQuery(Query):pass
    with pytest.raises(ValueError):replace(i,query=DerivedQuery('x0','h0'))
    class Method(str):pass
    with pytest.raises(ValueError):replace(i,operator=Method('transitive_copy_scc'))
    with pytest.raises(ValueError):replace(i,operator='auto_transitive')
    with pytest.raises(ValueError):intent_fingerprint(i)


def test_explicit_transitive_result_authority_guard(hc,monkeypatch):
    from . import transitive_copy_scc as module
    h,b=hc;w,q,laws=make(h);i=intent(b,w,q,laws);r=parity(b,w,i);assert r.complete
    @dataclass(frozen=True)
    class DerivedIntent(RecursiveIntent):pass
    with pytest.raises(ValueError):
        dispatch(w,DerivedIntent(i.pin,laws,q,'transitive_copy_scc'),budget=100000,hkb_binding=b)
    for bad in (object(),replace(r,execution_permitted=True),replace(r,work=-1),
                replace(r,result=replace(r.result,hkb_support_qualified=True)),
                replace(r,result=replace(r.result,pin=replace(r.result.pin,owner='foreign'))),
                replace(r,complete=False)):
        monkeypatch.setattr(module,'certified_transitive_scc_read',lambda *a,**kw:bad)
        z=dispatch(w,i,budget=100000,hkb_binding=b)
        assert z.status=='refused' and z.result is None
        assert z.reason=='current_transitive_scc_certificate_required'
