import numpy as np
import pytest
from dataclasses import replace
from experiments.knowledge_core_unification.goa_orange_native_prepared_compatibility.adapter import PreparedNativeCompatibility,OrientationInput
from experiments.knowledge_core_unification.goa_orange_integration.test_native_selection import Owner
from experiments.knowledge_core_unification.goa_orange_integration.native_selection import select_native_roles
from experiments.knowledge_core_unification.goa_orange_reading.fixtures import make_bank,activation,records
from experiments.knowledge_core_unification.goa_orange_reading.reading import LocalReadingSession,LocalPhaseChart
from experiments.knowledge_core_unification.goa_orange_reading.hybrid_screen import HybridScreenSession
from experiments.knowledge_core_unification.goa_orange_reading.residual_screen import ResidualScreenSession
from experiments.knowledge_core_unification.goa_orange_reading.projection_screen import ProjectionScreenSession
from ziwago.memory.native_knowledge_core import HarmonicCode,Event,ROLES,digest
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

TYPES=(HybridScreenSession,ResidualScreenSession,ProjectionScreenSession)


def fixture(seed=23001,zones=1):
    b,_=make_bank(seed=seed,n=12,zones=zones);o=Owner(zones);v=CoordinateView(o,b);p=NKB2GeometryPort(o,b,v)
    code=HarmonicCode.from_fields(b.layout,[page.code.fields[i]for i,page in enumerate(b.pages[:3])])
    return p,code,activation(b,code)


def reads(session,code,act,*,orientations=(None,None,None),threshold=.2,limit=2,zones=None):
    rr=[]
    for i,o in enumerate(orientations):
        kw=dict(threshold=threshold,limit=limit,zones=zones)
        if o is not None:kw.update(chart=o.chart,delta=o.delta,phase_roles=o.phase_roles)
        if type(session)is ProjectionScreenSession:
            view=session.prepare_projection(code,act,active=(i,),project_roles=True)
            r=session.read_projected_C((),view,code,act,**kw).receipt
        else:
            view=session.prepare_role(i,code,act,packing='slab',storage='fp32')
            r=session.read_hybrid_C((view,),code,act,**kw).receipt
        rr.append(r)
    return tuple(rr)


def baseline(p,code,act,orientations=(None,None,None),**kw):
    s=LocalReadingSession(p.bank);rr=[]
    for i,o in enumerate(orientations):
        opts=dict(kw)
        if o is not None:opts.update(chart=o.chart,delta=o.delta,phase_roles=o.phase_roles)
        rr.append(s.read(code,act,active=(i,),progressive=False,**opts))
    return select_native_roles(p,s,tuple(rr),activation=act),tuple(rr)


def compare(x,y):
    assert x.status==y.status and x.sources==y.sources and x.margins==y.margins
    if x.prepared is not None:
        a,b=x.prepared,y.prepared
        assert a.atlas_digest==b.atlas_digest and a.selection_pin==b.selection_pin
        assert a.role_pins==b.role_pins and a.source==b.source
        assert a.lease.addresses==b.lease.addresses and a.lease.lineage==b.lease.lineage
        assert a.lease.bank_revision==b.lease.bank_revision and a.lease.context_epoch==b.lease.context_epoch
        assert a.lease.h.fingerprint==b.lease.h.fingerprint


def test_exact_stock_compatibility_with_three_prepared_types_and_zero_window_observe():
    for seed in (23001,23003,23007):
        p,c,a=fixture(seed);raw=p.bank.fingerprint();chart=LocalPhaseChart.gaussian(p.bank.layout,2,seed=seed)
        for orientation in ((None,None,None),tuple(OrientationInput(chart,(.01,.02),(r,))for r in ROLES)):
            expected,direct=baseline(p,c,a,orientation)
            assert expected.status=='candidate_only'
            for cls in TYPES:
                s=PreparedNativeCompatibility(p,cls,max_prepared_bytes=131072)
                r=reads(s.reader,c,a,orientations=orientation)
                assert tuple(map(records,r))==tuple(map(records,direct))
                with pytest.raises(ValueError):select_native_roles(p,s.reader,r,activation=a) # exact G05 gate unchanged
                out=s.select(p,r,code=c,activation=a,orientations=orientation)
                compare(out.selection,expected)
                assert not out.execution_permitted and out.prepared_qualification_calls==out.direct_qualification_calls==1
                assert out.direct_scoring_reads==3 and out.direct_metadata_pages==3*len(p.bank.pages)
                native_h=p.validate(out.selection.prepared.lease)
                assert out.selection.prepared.lease.h.fingerprint==native_h.fingerprint
                for i,pin in enumerate(out.selection.prepared.role_pins):
                    page=next(x for x in p.bank.pages if x.key==pin.key);sl=p.bank.layout.slices[i]
                    lane=np.zeros(64,np.float32);lane[sl]=page.payload[sl]
                    assert (pin.role,pin.page_revision,pin.page_sha,pin.event,pin.field_sha,pin.zone,pin.lane_sha)==(ROLES[i],page.revision,page.fingerprint,page.event,digest(page.payload[sl]),page.zone,digest(lane))
                    assert np.array_equal(native_h.fields[i],page.payload[sl])
                # This opens actual stock role_session/knowledge_session in
                # the minimal owner, but requests NO window and NO tick.
                with s.open_observe(p,out,activation=a) as captured:assert captured==[]
                assert len(captured)==1 and captured[0].mode=='observe'and captured[0].windows==()
                assert not captured[0].execution_permitted and not captured[0].native_utility_qualified
                assert captured[0].role_pins==out.selection.prepared.role_pins
                assert p.bank.fingerprint()==raw


def test_energy_pair_is_exact_but_cannot_be_a_singleton_role():
    p,c,a=fixture(23011);s=PreparedNativeCompatibility(p,ResidualScreenSession,max_prepared_bytes=131072);r=s.reader
    views=tuple(r.prepare_role(i,c,a,packing='slab',storage='fp32')for i in range(3))
    e=r.prepare_residual(c,a,coordinates=16,selection_policy='energy');d=LocalReadingSession(p.bank).read(c,a)
    energy=r.read_residual_C(views,e,c,a,reuse_query_context=True,lazy_pair_threshold=True).receipt
    assert records(energy)==records(d) and energy.active_roles==(0,1,2)
    rr=reads(r,c,a)
    with pytest.raises(ValueError):s.select(p,(rr[0],rr[1],energy),code=c,activation=a)
    with pytest.raises(ValueError):r.prepare_residual(c,a,active=(0,),selection_policy='energy')
    assert s.select(p,rr,code=c,activation=a).selection.status=='candidate_only'


def test_source_context_activation_and_foreign_receipt_refusals():
    for cls in TYPES:
        p,c,a=fixture(23013);s=PreparedNativeCompatibility(p,cls,max_prepared_bytes=131072);rr=reads(s.reader,c,a)
        out=s.select(p,rr,code=c,activation=a);assert out.selection.status=='candidate_only'
        changed=replace(a,features=a.features.copy());changed.features[0,0]+=np.float32(.1)
        with pytest.raises(ValueError):s.select(p,rr,code=c,activation=changed)
        with pytest.raises(ValueError):
            with s.open_observe(p,out,activation=changed):pass
        with pytest.raises(ValueError):s.select(p,(replace(rr[0]),rr[1],rr[2]),code=c,activation=a)
        with pytest.raises(ValueError):s.select(p,(rr[1],rr[0],rr[2]),code=c,activation=a)
        second=PreparedNativeCompatibility(p,cls,max_prepared_bytes=131072);wrong=reads(second.reader,c,a)
        with pytest.raises(ValueError):s.select(p,wrong,code=c,activation=a)
        with pytest.raises(ValueError):
            with second.open_observe(p,out,activation=a):pass
        other,other_code,other_act=fixture(23013)
        assert other_code.fingerprint==c.fingerprint
        with pytest.raises(ValueError):s.select(other,rr,code=c,activation=a)
        with pytest.raises(ValueError):s.select(p,rr,code=c,activation=other_act)
        same_bank_other_view=NKB2GeometryPort(p.owner,p.bank,CoordinateView(p.owner,p.bank))
        with pytest.raises(ValueError):s.select(same_bank_other_view,rr,code=c,activation=a)
        with pytest.raises(ValueError):
            with s.open_observe(p,replace(out),activation=a):pass
        chart=LocalPhaseChart.gaussian(p.bank.layout,2,seed=9);ori=(OrientationInput(chart,(.1,.2)),None,None)
        oriented=reads(s.reader,c,a,orientations=ori)
        with pytest.raises(ValueError):s.select(p,oriented,code=c,activation=a)
        # Context revision changes view but not bank revision; compatibility
        # cut must refuse, though LocalReadingSession alone remains current.
        p.view.remember_context(p.view.address(p.bank.pages[0].key,'context'),99)
        assert s.reader.qualify_results(*rr,activation=a)==rr
        with pytest.raises(ValueError):s.select(p,rr,code=c,activation=a)
        with pytest.raises(ValueError):
            with s.open_observe(p,out,activation=a):pass
        fresh=PreparedNativeCompatibility(p,cls,max_prepared_bytes=131072);fr=reads(fresh.reader,c,a);fo=fresh.select(p,fr,code=c,activation=a)
        assert fo.selection.prepared.lease.context_epoch==1
        # Stock actual acquire with same canonical field (synthetic Event),
        # exact proof revision changes even though geometry may be equal.
        old=p.bank.pages[0];pa=activation(p.bank,old.code)
        assert p.bank.acquire(old.key,old.code,pa,Event(old.code.fingerprint,200,old.zone,1,1,.95,True),expected_revision=old.revision,role='object')
        with pytest.raises(ValueError):fresh.select(p,fr,code=c,activation=a)
        with pytest.raises(ValueError):
            with fresh.open_observe(p,fo,activation=a):pass
        anew=activation(p.bank,c);current=PreparedNativeCompatibility(p,cls,max_prepared_bytes=131072);now=reads(current.reader,c,anew)
        got=current.select(p,now,code=c,activation=anew);base,_=baseline(p,c,anew);compare(got.selection,base)
        assert got.selection.prepared.role_pins[0]!=fo.selection.prepared.role_pins[0]
        pins=tuple(x.fingerprint for x in p.bank.pages)
        assert p.bank.learn(anew,Event(c.fingerprint,201,anew.zones[0],1,1,.95,True))
        assert tuple(x.fingerprint for x in p.bank.pages)==pins
        with pytest.raises(ValueError):current.select(p,now,code=c,activation=anew)
        with pytest.raises(ValueError):
            with current.open_observe(p,got,activation=anew):pass


def test_ambiguity_incompleteness_ties_and_subclass_boundary():
    class Untrusted(HybridScreenSession):pass
    p,c,a=fixture(23017,4)
    with pytest.raises(ValueError):PreparedNativeCompatibility(p,Untrusted,max_prepared_bytes=131072)
    for cls in TYPES:
        s=PreparedNativeCompatibility(p,cls,max_prepared_bytes=131072);rr=reads(s.reader,c,a,zones=())
        assert s.select(p,rr,code=c,activation=a).selection.status=='incomplete_role_read'
    p,c,a=fixture(23019);same=p.bank.pages[0];aa=activation(p.bank,same.code)
    assert p.bank.acquire('a-identical',same.code,aa,Event(same.code.fingerprint,99,0,1,1,.95,True))
    a=activation(p.bank,c)
    for cls in TYPES:
        s=PreparedNativeCompatibility(p,cls,max_prepared_bytes=131072);rr=reads(s.reader,c,a)
        x=s.select(p,rr,code=c,activation=a);assert x.selection.status=='ambiguous_role_candidate'
        with pytest.raises(ValueError):
            with s.open_observe(p,x,activation=a):pass
