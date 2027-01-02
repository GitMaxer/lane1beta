from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange_native_temporal_provenance.envelope import TemporalProvenanceSession,archived_windows,split_event
from experiments.knowledge_core_unification.goa_orange_native_prepared_compatibility.adapter import PreparedNativeCompatibility
from experiments.knowledge_core_unification.goa_orange_native_prepared_compatibility.test_compatibility import reads
from experiments.knowledge_core_unification.goa_orange_reading.hybrid_screen import HybridScreenSession
from experiments.knowledge_core_unification.goa_orange_reading.fixtures import activation
from experiments.knowledge_core_unification.goa_orange_integration.test_native_selection import Owner
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Event,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort


def port(b):
    o=Owner(b.zones);return NKB2GeometryPort(o,b,CoordinateView(o,b))


def fixture(seed=23101):
    rng=np.random.default_rng(seed);b=NativeKnowledgeCore(3,Layout(),capacity=6,seed=seed)
    for i,t in enumerate((10,10,19)):
        c=HarmonicCode.from_fields(b.layout,[rng.normal(size=d)for d in b.layout.roles]);a=b.plan(c,[float(j==i)for j in range(3)],[0.]*3,[.5]*4,1)
        assert b.acquire(f'p{i}',c,a,Event(c.fingerprint,t,i,1,1,.95,True))
    return port(b)


def capture(p,c):
    a=activation(p.bank,c);s=PreparedNativeCompatibility(p,HybridScreenSession,max_prepared_bytes=131072)
    r=reads(s.reader,c,a);x=s.select(p,r,code=c,activation=a);assert x.selection.status=='candidate_only'
    t=TemporalProvenanceSession(s);e=t.capture(p,x,activation=a,budget=p.bank.zones)
    return t,x,e,a


def test_exact_distinct_and_same_tick_page_event_labels_no_physical_clock():
    for seed in (23101,23103,23107):
        p=fixture(seed);raw=p.bank.fingerprint();c=HarmonicCode.from_fields(p.bank.layout,[page.code.fields[i]for i,page in enumerate(p.bank.pages)])
        s,x,e,a=capture(p,c)
        assert tuple(q.page_key for q in e.roles)==('p0','p1','p2')
        assert tuple(q.page_event_tick_label for q in e.roles)==(10,10,19)
        assert tuple(q.page_event_zone for q in e.roles)==(0,1,2)
        assert e.native_observed_windows==0 and e.physical_resonance_ticks==() and e.native_observe_mode=='observe'
        assert e.physical_clock_incarnation is None and not e.physical_origin_qualified and not e.execution_permitted
        for q,pin in zip(e.roles,x.selection.prepared.role_pins,strict=True):
            assert (q.page_key,q.page_revision,q.page_sha,q.field_sha,q.lane_sha,q.page_revision_event_key)==(pin.key,pin.page_revision,pin.page_sha,pin.field_sha,pin.lane_sha,pin.event)
            assert q.full_page_birth_tick_label==q.page_event_tick_label and q.role_physical_acquisition_tick is None and not q.execution_permitted
        a0=s.compare(p,e,'object',e,'relation',activation=a);assert a0.status=='distinct_event_records_same_tick_label'and a0.same_tick_label and not a0.same_page_event
        a1=s.compare(p,e,'object',e,'context',activation=a);assert a1.status=='distinct_record_labels'and not a1.same_tick_label
        assert a0.physical_time_order==a1.physical_time_order=='incomparable_unverified_clock_incarnation'
        assert p.bank.fingerprint()==raw and s.requalify(p,e,activation=a)is e
        assert s.compare(p,e,'object',replace(e),'object',activation=a).status=='incomparable_unbound_owner_clock'


def test_partial_role_cas_destroys_per_role_historical_origin_not_field_identity():
    p=fixture(23111);old=p.bank.pages[0];s,x,e,a=capture(p,old.code)
    assert tuple(q.page_key for q in e.roles)==('p0','p0','p0')
    assert s.compare(p,e,'object',e,'relation',activation=a).status=='same_current_page_record'
    assert all(q.full_page_birth_tick_label==10 for q in e.roles)
    rng=np.random.default_rng(77);c=old.code.replace('object',rng.normal(size=p.bank.layout.roles[0]));a1=p.bank.plan(c,[1.,0.,0.],[0.]*3,[.5]*4,1)
    assert p.bank.acquire(old.key,c,a1,Event(c.fingerprint,20,0,1,1,.95,True),expected_revision=old.revision,role='object')
    now=p.bank.pages[0];assert now.revision==1 and now.event!=old.event
    for i in (1,2):assert np.array_equal(old.code.fields[i],now.code.fields[i])
    with pytest.raises(ValueError):s.requalify(p,e,activation=a)
    n,y,f,b=capture(p,now.code)
    assert tuple(q.page_key for q in f.roles)==('p0','p0','p0')
    for i in (1,2):
        assert f.roles[i].field_sha==e.roles[i].field_sha and f.roles[i].lane_sha==e.roles[i].lane_sha
        assert f.roles[i].page_revision_event_key!=e.roles[i].page_revision_event_key
    assert all(q.page_event_tick_label==20 and q.full_page_birth_tick_label is None and q.role_physical_acquisition_tick is None and q.role_record_origin=='role_origin_unrecoverable_after_page_revision'for q in f.roles)
    assert n.compare(p,f,'object',e,'relation',activation=b).status=='incomparable_unbound_owner_clock'
    p.view.remember_context(p.view.address('p0','context'),50)
    with pytest.raises(ValueError):n.requalify(p,f,activation=b)


def test_cold_restore_equal_event_keys_not_equal_owner_and_invalid_labels_refuse():
    p=fixture(23113);c=p.bank.pages[0].code;s,x,e,a=capture(p,c);state=p.bank.state()
    clone=port(NativeKnowledgeCore.from_state(state));n,y,f,b=capture(clone,c)
    assert clone.bank._issuer is not p.bank._issuer and clone.view._issuer is not p.view._issuer
    assert clone.bank.fingerprint()==p.bank.fingerprint()and e.roles==f.roles and e.selection_pin==f.selection_pin
    assert s.compare(p,e,'object',f,'object',activation=a).status=='incomparable_unbound_owner_clock'
    with pytest.raises(ValueError):s.requalify(clone,e,activation=b)
    with pytest.raises(ValueError):s.requalify(p,e,activation=b)
    # from_state verifies page payload but does not authenticate Event.key.
    # Even otherwise selectable malformed/inconsistent archived labels fail
    # this stricter temporal diagnostic; plausible well-formed labels remain
    # stored references only, not physically authenticated provenance.
    base=state['pages'][0];source=base['event'].split(':')[2]
    for key in ('malformed',f'010:0:{source}',f'1000:0:{source}',f'10:1:{source}',f"10:0:{'0'*64}"):
        corrupt=dict(state,pages=[dict(base,event=key),*state['pages'][1:]])
        restored=port(NativeKnowledgeCore.from_state(corrupt));act=activation(restored.bank,c)
        co=PreparedNativeCompatibility(restored,HybridScreenSession,max_prepared_bytes=131072);rr=reads(co.reader,c,act);sel=co.select(restored,rr,code=c,activation=act)
        assert sel.selection.status=='candidate_only'
        with pytest.raises(ValueError):TemporalProvenanceSession(co).capture(restored,sel,activation=act)
    # Same numeric tick across distinct zones is valid stock; two current
    # pages with same (zone,tick), distinct source, cannot arise from stock
    # monotonic admission. Cold data restore permits it; wrapper refuses.
    duplicate=state['pages'][1];dup_source=duplicate['event'].split(':')[2]
    corrupt=dict(state,pages=[base,dict(duplicate,zone=0,event=f'10:0:{dup_source}'),state['pages'][2]])
    restored=port(NativeKnowledgeCore.from_state(corrupt));act=activation(restored.bank,c)
    co=PreparedNativeCompatibility(restored,HybridScreenSession,max_prepared_bytes=131072);rr=reads(co.reader,c,act);sel=co.select(restored,rr,code=c,activation=act)
    assert sel.selection.status=='candidate_only'
    with pytest.raises(ValueError):TemporalProvenanceSession(co).capture(restored,sel,activation=act)
    # A plausible altered tick below zone watermark is indistinguishable as
    # data-only checkpoint; temporal wrapper never grants physical origin.
    corrupt=dict(state,pages=[dict(base,event=f'9:0:{source}'),*state['pages'][1:]])
    restored=port(NativeKnowledgeCore.from_state(corrupt));_,_,plausible,_=capture(restored,c)
    assert all(q.page_event_tick_label==9 and q.role_physical_acquisition_tick is None and not q.physical_origin_qualified for q in plausible.roles)


def test_historical_actual_window_coordinates_are_distinct_from_page_event_labels():
    from experiments.knowledge_core_unification.goa_orange_native import role_bridge
    archive=Path(role_bridge.__file__).parent/'NATIVE_SMOKE_RESULTS.json'
    rows=archived_windows(archive.read_bytes());assert not rows['execution_permitted'] and len(rows['rows'])==16
    assert {r['experiment_seed']for r in rows['rows']}=={13023,13027}
    assert {r['page_event_tick_label']for r in rows['rows']}=={10,19}
    assert {r['window_start']for r in rows['rows']}=={22}
    assert {r['resonance_tick_label']for r in rows['rows']}=={23,24,25,26}
    assert all(r['physical_clock_incarnation']is None and r['physical_time_order']=='incomparable_unverified_clock_incarnation'for r in rows['rows'])
    # Same numeric resonance ticks recur across independent owners/requests.
    # Their ordering inside each archived window is all this record supports.
    assert len({(r['experiment_seed'],r['prompt'],r['resonance_tick_label'])for r in rows['rows']})==16
