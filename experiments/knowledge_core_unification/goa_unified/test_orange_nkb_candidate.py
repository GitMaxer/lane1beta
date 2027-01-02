"""Synthetic owner-local component contracts, zero organism ticks."""
from dataclasses import replace
import numpy as np
import pytest
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Event,Layout
from experiments.knowledge_core_unification.goa_orange_geometry.geometry import ProductChart
from experiments.knowledge_core_unification.goa_orange_integration.transport import Transport
from experiments.knowledge_core_unification.goa_orange_integration.region import SourcePin
from experiments.knowledge_core_unification.goa_unified.orange_nkb_candidate import OrangeNKBGeometry


def code(seed,layout=Layout()):
    rng=np.random.default_rng(seed)
    return HarmonicCode.from_fields(layout,[rng.normal(size=n)for n in layout.roles])


def acquire(o,key,c,tick,*,expected_revision=None,role=None):
    a=o.plan(c,(1.,),(0.,),(0.,)*4,1)
    # This is explicitly synthetic component evidence, not a physical event.
    e=Event(c.fingerprint,tick,0,1,1,1.,True,"test-fixture")
    assert o.acquire(key,c,a,e,expected_revision=expected_revision,role=role)


def fixture(curv=(0.,1.,-.5)):
    o=NativeKnowledgeCore(1,capacity=4)
    a=code(1);b=code(2)
    acquire(o,"a",a,1);acquire(o,"b",b,2)
    g=OrangeNKBGeometry(o,scope="test",context="ctx",chart_id="C",chart=ProductChart(o.layout.roles,curv))
    return o,g,a,b


def test_exact_current_typed_rank_is_candidate_only():
    o,g,a,b=fixture();before=o.fingerprint();s=g.capture()
    r=g.rank(s,a,weights=(2.,1.,1.),limit=2)
    assert r.candidates[0].page.key=="a" and r.candidates[0].weighted_squared_distance==0.
    assert r.candidates[1].page.key=="b" and r.candidates[1].weighted_squared_distance>0
    assert not r.authority and not r.execution_permitted and not r.factual_match_verified
    assert o.fingerprint()==before and s.values.tobytes()==np.stack([np.concatenate(p.code.fields)for p in o.pages]).tobytes()
    with pytest.raises(ValueError):s.values.setflags(write=True)
    with pytest.raises(ValueError):g.rank(replace(s),a)
    with pytest.raises(ValueError):g.rank(s,a,weights=(0.,1.,1.))


def test_stale_after_revision_even_unrelated_page():
    o,g,a,b=fixture();s=g.capture();new=b.replace("context",code(3).fields[2])
    acquire(o,"b",new,3,expected_revision=0,role="context")
    with pytest.raises(ValueError,match="stale"):g.rank(s,a)
    fresh=g.capture();assert g.rank(fresh,a).candidates[0].page.key=="a"
    assert fresh.pages[0]==s.pages[0] and fresh.pages[1]!=s.pages[1]


def test_foreign_same_hash_owner_and_retired_snapshot():
    o,g,a,b=fixture();s=g.capture()
    twin=NativeKnowledgeCore.from_state(o.state());assert twin.fingerprint()==o.fingerprint()
    foreign=OrangeNKBGeometry(twin,scope="test",context="ctx",chart_id="C",chart=s.chart)
    foreign.capture()
    with pytest.raises(ValueError):foreign.rank(s,a)
    new=g.capture()
    with pytest.raises(ValueError):g.rank(s,a)
    assert g.rank(new,a).owner_sha==o.fingerprint()


def test_revision_during_scoring_refused(monkeypatch):
    o,g,a,b=fixture();s=g.capture();orig=ProductChart.squared_components
    def change(chart,x,y):
        result=orig(chart,x,y);c=b.replace("context",code(9).fields[2])
        acquire(o,"b",c,3,expected_revision=0,role="context");return result
    monkeypatch.setattr(ProductChart,"squared_components",change)
    with pytest.raises(ValueError,match="stale"):g.rank(s,a)


def test_flat_route_is_candidate_never_mixed_curvature_or_cross_role():
    o,g,a,b=fixture((0.,0.,0.));s=g.capture();pins=g.source_pins(s)
    r=np.eye(64);t=np.zeros(64);t[0]=.2
    path=Transport("test","ctx","C","D",r,t,pins)
    out=g.transport_flat(s,"a",path,target_chart=ProductChart((24,24,16),(0.,0.,0.)))
    assert not out.authority and not out.execution_permitted and out.status=="unqualified_flat_transport_candidate"
    assert np.allclose(out.values,np.concatenate(a.fields)+t)
    mixed=ProductChart((24,24,16),(1.,0.,0.))
    with pytest.raises(ValueError,match="flat-only"):g.transport_flat(s,"a",path,target_chart=mixed)
    wrong=replace(path,pins=(SourcePin("a","wrong"),))
    with pytest.raises(ValueError):g.transport_flat(s,"a",wrong,target_chart=s.chart)
    r[[0,24]]=r[[24,0]]
    cross=replace(path,rotation=r)
    with pytest.raises(ValueError,match="cross-role"):g.transport_flat(s,"a",cross,target_chart=s.chart)


def test_chart_role_width_and_hemisphere_refusal():
    o,g,a,b=fixture()
    with pytest.raises(ValueError):OrangeNKBGeometry(o,scope="s",context="c",chart_id="C",chart=ProductChart((32,32),(0.,0.)))
    bad=OrangeNKBGeometry(o,scope="s",context="c",chart_id="C",chart=ProductChart((24,24,16),(4.,0.,0.)))
    with pytest.raises(ValueError,match="hemisphere"):bad.capture()
