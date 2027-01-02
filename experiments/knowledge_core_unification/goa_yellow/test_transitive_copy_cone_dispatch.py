"""Explicit public root-only transitive cone, separate from generic/full SCC."""
from dataclasses import replace,dataclass
import pytest
from .test_transitive_copy_cone import hc,fixture
from .test_transitive_copy_scc import fixture as scc_fixture
from .benchmark_recursive_reasoning import FULL,S
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .cognitive_menu import RecursiveIntent,ResourceHint,dispatch
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .transitive_copy_cone import TransitiveCopyConeCertified,certified_transitive_copy_cone_read,verify_transitive_copy_cone,expand_copy_cone_witness,verify_expanded_copy_cone_witness
OWNER='root-cone-public-owner';OTHER='other-cone-scope'

def make(h,fit=False):
    w,q,laws=fixture(h,8,edges=((0,1),(1,2),(2,0)),guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes')),extra=(('x2','l0','x3','actual-lower'),('x3','p','y3','typed-left'),('y3','q','x4','typed-right'),('x0','h0','x5','actual-root')))
    w=w.revise(add=(h.Fact('other-lower',OTHER,'x0','l1','x7','other-source'),))
    if fit:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    return w,q,laws

def intent(b,w,q,laws,scope=S):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
    return RecursiveIntent(p,laws,q,'transitive_copy_cone')

def parity(b,w,i,cap=100000):
    a=dispatch(w,i,budget=cap,hkb_binding=b);z=certified_transitive_copy_cone_read(b,w,i.pin,i.query,i.laws,total_work_units=cap)
    assert a==fast_dispatch(w,i,budget=cap,hkb_binding=b) and a.result==z and a.charged==z.work and a.charged<=cap
    assert a.purpose=='recursive_conditional_relation' and a.owner==i.pin.owner and a.context==i.pin.context and a.generation==i.pin.generation
    assert type(z) is TransitiveCopyConeCertified and not z.execution_permitted and not z.write_permitted and not z.hkb_support_qualified and not a.execution_permitted
    return z

def test_root_only_scope_ordered_witness_and_old_scc_separate(hc):
    h,b=hc;w,q,laws=make(h);i=intent(b,w,q,laws);a=parity(b,w,i)
    assert RecursiveIntent(i.pin,laws,q).operator=='delta' and a.complete
    assert a.result.root_relation_only and not a.result.lower_roles_equal_root_claimed and not a.result.hkb_support_qualified
    assert a.result.root_copy_scc==('h0','h1') and a.result.lower_roles==('l0','l1')
    assert {v.object:v.status for v in a.result.compact.values}=={v:'observed' if v=='x5' else 'conditional_law' for v in ('x0','x1','x2','x3','x4','x5')}
    assert verify_transitive_copy_cone(b,w,laws,a.result,pin=i.pin,query=q,budget=FULL).ok
    for t in ('x0','x4','x5'):
        x=expand_copy_cone_witness(a.result,t,total_work_units=100000,budget=FULL);assert x.complete and x.nodes[-1].claim.predicate=='h0'
        assert verify_expanded_copy_cone_witness(b,w,laws,a.result,x,pin=i.pin,query=q,budget=FULL).ok
        assert all(not n.receipts if n.kind=='conditional_law' else all(r.version==w.version and r.scope_version==w.scope_versions[S] and r.id!='other-lower' for r in n.receipts) for n in x.nodes)
    o=intent(b,w,q,laws,OTHER);z=parity(b,w,o);assert z.complete and [(v.object,v.status) for v in z.result.compact.values]==[('x7','conditional_law')]
    assert not verify_transitive_copy_cone(b,w,laws,a.result,pin=o.pin,query=q,budget=FULL).ok
    li=replace(i,query=Query(q.subject,'l0'));z=parity(b,w,li);assert not z.complete and z.status=='ineligible'
    g=dispatch(w,replace(li,operator='delta'),budget=100000,hkb_binding=b).result;assert g.complete and set(v for v,_ in g.result.values)!=set(v.object for v in a.result.compact.values)
    x=dispatch(w,replace(i,operator='transitive_copy_scc'),budget=100000,hkb_binding=b);assert x.status=='ineligible' and x.result.result is None
    with pytest.raises(ValueError):intent_fingerprint(i)

def test_exact_grammar_no_default_or_fallback(hc):
    h,b=hc;w,q,laws=make(h)
    for key in ('root-binary','import0'):
        bad=tuple(l for l in laws if l.key!=key);z=parity(b,w,intent(b,w,q,bad));assert not z.complete and z.status=='ineligible'
    for key in ('root-binary','import0','cross-pure-concat'):
        bad=tuple(replace(l,guard=('g','yes')) if l.key==key else l for l in laws);z=parity(b,w,intent(b,w,q,bad));assert not z.complete and z.status=='ineligible'
    w,q,laws=scc_fixture(h,6,[(0,1),(1,2)],roles_n=3);i=intent(b,w,q,laws);z=parity(b,w,i)
    old=dispatch(w,replace(i,operator='transitive_copy_scc'),budget=100000,hkb_binding=b).result
    assert z.complete and old.complete and not z.result.lower_roles and z.result.compact.values==old.result.values
    assert RecursiveIntent(i.pin,laws,q).operator=='delta'

def test_exact_caps_stale_fit_actual_conflict_and_local_type(hc):
    h,b=hc;w,q,laws=make(h,fit=True);i=intent(b,w,q,laws);a=parity(b,w,i);assert a.complete
    for cap in (0,1,16,a.work//2,a.work-1):
        x=parity(b,w,i,cap);assert not x.complete and x.result is None
    assert parity(b,w,i,a.work).complete
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint(OWNER,w.version,0,255)).charged==0
    n=w.revise(add=(h.Fact('external-same-scope',S,'x7','edge','x6','actual'),));assert dispatch(n,i,budget=100000,hkb_binding=b).status=='refused'
    z=parity(b,n,intent(b,n,q,laws));assert not z.complete and z.status=='refused'
    w,q,laws=make(h);n=w.revise(add=(h.Fact('actual-contrary',S,'x1','g','no','actual-conflict'),));z=parity(b,n,intent(b,n,q,laws));assert not z.complete and z.status=='refused'
    class Spoof(h.Fact):
        def __getattribute__(self,name):
            if name=='source':return 'fake-local-source'
            return super().__getattribute__(name)
    n=h.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f.key=='f0' else f for f in w.facts));assert n.version==w.version
    z=parity(b,n,intent(b,w,q,laws));assert not z.complete and z.reason=='noncanonical_actual_fact_type'

def test_exact_catalog_owner_shape_and_forged_result(hc):
    h,b=hc;w,q,laws=make(h);i=intent(b,w,q,laws);z=parity(b,w,i);assert z.complete
    for bad in (replace(i,pin=replace(i.pin,catalog_digest='0'*64)),replace(i,laws=laws[:-1])):
        x=dispatch(w,bad,budget=100000,hkb_binding=b);assert x.status=='refused' and (x.result is None or x.result.result is None)
    assert dispatch(w,i,budget=100000).reason=='missing_hkb_binding'
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint('foreign-owner',w.version,255,0)).status=='refused'
    assert not verify_transitive_copy_cone(b,w,laws,replace(z.result,lower_roles_equal_root_claimed=True),pin=i.pin,query=q,budget=FULL).ok
    assert not verify_transitive_copy_cone(b,w,laws,replace(z.result,root_copy_scc=z.result.inbound_roles),pin=i.pin,query=q,budget=FULL).ok
    with pytest.raises(ValueError):replace(i,query=Query('x0','h0','x1'))
    @dataclass(frozen=True)
    class Derived(Query):pass
    with pytest.raises(ValueError):replace(i,query=Derived('x0','h0'))
    class Method(str):pass
    with pytest.raises(ValueError):replace(i,operator=Method('transitive_copy_cone'))
    with pytest.raises(ValueError):intent_fingerprint(i)


def test_explicit_cone_result_authority_guard(hc,monkeypatch):
    from . import transitive_copy_cone as module
    h,b=hc;w,q,laws=make(h);i=intent(b,w,q,laws);r=parity(b,w,i);assert r.complete
    @dataclass(frozen=True)
    class DerivedIntent(RecursiveIntent):pass
    with pytest.raises(ValueError):
        dispatch(w,DerivedIntent(i.pin,laws,q,'transitive_copy_cone'),budget=100000,hkb_binding=b)
    for bad in (object(),replace(r,execution_permitted=True),replace(r,work=-1),
                replace(r,result=replace(r.result,lower_roles_equal_root_claimed=True)),
                replace(r,result=replace(r.result,pin=replace(r.result.pin,owner='foreign'))),
                replace(r,result=replace(r.result,compact=replace(r.result.compact,hkb_support_qualified=True))),
                replace(r,complete=False)):
        monkeypatch.setattr(module,'certified_transitive_copy_cone_read',lambda *a,**kw:bad)
        z=dispatch(w,i,budget=100000,hkb_binding=b)
        assert z.status=='refused' and z.result is None
        assert z.reason=='current_transitive_cone_certificate_required'
