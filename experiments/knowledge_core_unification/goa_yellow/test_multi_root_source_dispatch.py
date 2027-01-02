"""Explicit public source sensitivity, strict current scope and no stock."""
from dataclasses import replace,dataclass
import pytest
from .test_multi_root_regular import hc
from .benchmark_recursive_reasoning import FULL,S,fixture
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .cognitive_menu import RecursiveSourceSensitivityIntent,ResourceHint,dispatch
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .multi_root_source_sensitivity import certified_multi_root_source_sensitivity,verify_multi_root_source_sensitivity,selected_source_witness
OWNER='public-current-source-sensitivity';OTHER='other-source-scope'

def make(h,fit=False):
    w,q,laws=fixture(h,8,[(0,2),(1,2),(2,3),(3,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes'),(3,'yes')),extra=(('x0','reach','x6','only-a'),('x1','reach','x7','only-b'),('x2','reach','x6','shared'),('x2','reach','x6','backup'),('x3','reach','x5','terminal')))
    w=w.revise(add=(h.Fact('other-root',OTHER,'x4','reach','x7','other-source'),))
    if fit:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    return w,tuple(Query(f'x{i}','reach') for i in (0,1,2,4)),laws,('only-a','shared','backup','e0','terminal','absent-label')
def intent(b,w,queries,laws,labels,scope=S,method='reverse',policy='observations_only'):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope);return RecursiveSourceSensitivityIntent(p,laws,queries,labels,policy,method)
def parity(b,w,i,cap=100000):
    a=dispatch(w,i,budget=cap,hkb_binding=b);z=certified_multi_root_source_sensitivity(b,w,i.pin,i.queries,i.laws,labels=i.labels,policy=i.policy,method=i.method,total_work_units=cap)
    assert a==fast_dispatch(w,i,budget=cap,hkb_binding=b) and a.result==z and a.charged==z.work and a.charged<=cap
    assert a.purpose=='recursive_current_single_source_sensitivity' and a.owner==i.pin.owner and a.context==i.pin.context and a.generation==i.pin.generation
    assert not z.execution_permitted and not z.write_permitted and not a.execution_permitted
    return z

def test_scope_observed_conditional_unknown_current_actual_witness(hc):
    h,b=hc;w,qs,laws,labels=make(h);i=intent(b,w,qs,laws,labels);a=parity(b,w,i);assert a.complete
    assert not a.result.source_authority and not a.result.hkb_support_qualified and tuple(r.query for r in a.result.outcomes)==qs
    v=next(v for v in a.result.outcomes[0].values if v.object=='x6');assert v.conditional&1 and not v.observed&1
    assert a.result.outcomes[-1].statuses==tuple('unknown' for _ in labels)
    x=selected_source_witness(a.result,qs[0],'x6','only-a',total_work_units=10000);assert x.complete and x.steps[0].production is not None
    assert verify_multi_root_source_sensitivity(b,w,i.pin,qs,laws,a.result,labels=labels,policy=i.policy,total_work_units=100000,budget=FULL).ok
    o=intent(b,w,qs,laws,labels,OTHER,method='scenario_forward');z=parity(b,w,o);assert z.complete
    assert not z.result.outcomes[0].values and z.result.outcomes[-1].values[0].object=='x7' and z.result.outcomes[-1].values[0].observed==(1<<len(labels))-1
    assert not verify_multi_root_source_sensitivity(b,w,o.pin,qs,laws,a.result,labels=labels,policy=i.policy,total_work_units=100000,budget=FULL).ok
    with pytest.raises(ValueError):intent_fingerprint(i)

def test_strict_actual_conflict_and_declared_source_policy(hc):
    h,b=hc;w,qs,laws,labels=make(h);labels=(*labels,'rule-label','contrary')
    laws=tuple(replace(l,sources=('rule-label',)) if l.key=='advance' else l for l in laws)
    i=intent(b,w,qs,laws,labels);a=parity(b,w,i);assert a.complete
    z=parity(b,w,replace(i,policy='observations_and_declared_law_sources'));assert z.complete and z.result.outcomes!=a.result.outcomes
    n=w.revise(add=(h.Fact('contrary',S,'x2','g','no','contrary'),));z=parity(b,n,intent(b,n,qs,laws,labels));assert not z.complete and z.result is None and 'conflict' in z.reason
    # The named exclusion which would erase the contrary source is still
    # refused, because strict current unfiltered closure precedes diagnosis.
    z=parity(b,n,intent(b,n,qs,laws,('contrary',)));assert not z.complete

def test_exact_cap_stale_fit_actual_fact_type(hc):
    h,b=hc;w,qs,laws,labels=make(h,fit=True);i=intent(b,w,qs,laws,labels);a=parity(b,w,i);assert a.complete
    for cap in (0,1,16,a.work//2,a.work-1):
        x=parity(b,w,i,cap);assert not x.complete and x.result is None
    assert parity(b,w,i,a.work).complete
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint(OWNER,w.version,0,255)).charged==0
    n=w.revise(add=(h.Fact('new-row',S,'x7','edge','x6','actual'),));assert dispatch(n,i,budget=100000,hkb_binding=b).status=='refused'
    z=parity(b,n,intent(b,n,qs,laws,labels));assert not z.complete and 'stale_law' in z.reason
    class Spoof(h.Fact):
        def __getattribute__(self,name):
            if name=='source':return 'fake-local-source'
            return super().__getattribute__(name)
    n=h.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f.key=='f0' else f for f in w.facts));assert n.version==w.version
    z=parity(b,n,i);assert not z.complete and 'noncanonical_actual_fact_type' in z.reason

def test_shape_catalog_owner_and_malformed_certificate(hc,monkeypatch):
    h,b=hc;w,qs,laws,labels=make(h);i=intent(b,w,qs,laws,labels);a=parity(b,w,i);assert a.complete
    for bad in (replace(i,pin=replace(i.pin,catalog_digest='0'*64)),replace(i,laws=laws[:-1])):
        x=dispatch(w,bad,budget=100000,hkb_binding=b);assert x.status=='refused' and (x.result is None or x.result.result is None)
    assert dispatch(w,i,budget=100000).reason=='missing_hkb_binding'
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint('foreign-owner',w.version,255,0)).status=='refused'
    for bad in ((),('x','x'),('x\x00',),tuple(str(x) for x in range(65))):
        with pytest.raises(ValueError):replace(i,labels=bad)
    for bad in ((),(qs[0],qs[0]),(qs[0],Query('x1','step')),(Query('x0','reach','x5'),)):
        with pytest.raises(ValueError):replace(i,queries=bad)
    @dataclass(frozen=True)
    class Derived(Query):pass
    with pytest.raises(ValueError):replace(i,queries=(Derived('x0','reach'),))
    class Method(str):pass
    with pytest.raises(ValueError):replace(i,method=Method('reverse'))
    with pytest.raises(ValueError):replace(i,policy='auto')
    from . import multi_root_source_sensitivity as mod
    for forged in (replace(a,work=True),replace(a,read_work=a.read_work+1),replace(a,result=replace(a.result,source_authority=True)),replace(a,result=replace(a.result,labels=tuple(reversed(labels))))):
        monkeypatch.setattr(mod,'certified_multi_root_source_sensitivity',lambda *args,**kwargs:forged)
        z=dispatch(w,i,budget=100000,hkb_binding=b);assert z.status=='refused' and z.reason=='current_source_sensitivity_certificate_required'
    with pytest.raises(ValueError):intent_fingerprint(i)
