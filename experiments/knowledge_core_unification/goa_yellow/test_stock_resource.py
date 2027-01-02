"""Detached resource-cap tests; no physical tick, event, or stock state write.

Fixture observations are deliberately labelled detached_fixture and accepted
only through the explicit test path. Optional stock API test reads a paused
OrganismPhysiology object in isolation; no live Flat/source join is claimed.
"""
from dataclasses import replace
import importlib.util
import math
from fractions import Fraction
import random
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from .adaptive_routing import resource_cap
from .cognitive_menu import RelationIntent, GraphIntent, ResourceHint, dispatch
from .extraction import GraphRequest, NavigationBatch, NavigationSeed
from .proofs import Query
from .goa_native import SnapshotPin
from .stock_resource import (ResourceLease,ZonalObservation,ResourceRequest,
    ArchiveEnergy,StockChemistryReader,bind_resource_request,dispatch_with_resource,
    intent_fingerprint,FIXTURE_ORIGIN,STOCK_ORIGIN)
from .test_extraction import FixtureMap,Role,Fact

SOURCE="a"*64


def world_fixture(Map=FixtureMap, RoleClass=Role, FactClass=Fact):
    return Map({"a":"A","b":"B","c":"B"},(RoleClass("r","A","B"),),
               (FactClass("f0","ctx","a","r","b","source0"),))


class Fixture:
    def __init__(self, *,atp=(1.,1.),ado=(0.,0.),world=None,intent=None,zones=(0,1)):
        self.world=world_fixture() if world is None else world
        self.intent=RelationIntent("owner",self.world.version,"ctx",Query("a","r","b")) if intent is None else intent
        self.native=object()
        self.snapshot=SnapshotPin("owner",self.world.version,"ctx",self.world.scope_versions["ctx"])
        self.request=bind_resource_request(self.intent,snapshot=self.snapshot,source_pin=SOURCE,zones=zones)
        self.observed=ZonalObservation(FIXTURE_ORIGIN,10,10,10.,"awake",2,zones,atp,ado)
        self.read_calls=0

    def current(self):return self.snapshot

    def join(self,request,native):return request==self.request and native is self.native

    def read(self,request):self.read_calls+=1;return self.observed

    def lease(self,*,reader=None,join=None):
        return ResourceLease.detached_fixture(self.native,reader=self.read if reader is None else reader,
            current_snapshot=self.current,qualify_owner=self.join if join is None else join)

    def query(self,budget=1024,**kwargs):
        lease=self.lease();ticket=lease.issue(self.request)
        opts=dict(budget=budget,lease=lease,ticket=ticket,source_pin=SOURCE,allow_fixture=True)
        opts.update(kwargs)
        return dispatch_with_resource(self.world,self.intent,**opts)


class ResourceControls(unittest.TestCase):
    def test_exact_conservative_q8_multi_zone_cap(self):
        f=Fixture(atp=(.501,.9),ado=(.199,.05));lease=f.lease();ticket=lease.issue(f.request)
        result=lease.consume(ticket,1000)
        self.assertEqual(result.atp_q8,(128,230));self.assertEqual(result.ado_q8,(51,13))
        self.assertEqual(result.zone_caps,tuple(resource_cap(1000,atp_q8=a,ado_q8=d) for a,d in zip(result.atp_q8,result.ado_q8)))
        self.assertEqual(result.effective_budget,min(result.zone_caps))
        for cap,a,d in zip(result.zone_caps,f.observed.atp,f.observed.ado):
            self.assertLessEqual(cap,math.floor(1000*a*(1-d)))
        self.assertFalse(result.execution_permitted)
        self.assertEqual(result.origin,FIXTURE_ORIGIN)
        self.assertEqual(f.read_calls,2)

    def test_quantization_never_overstates_exact_binary_fraction(self):
        g=random.Random(20270102)
        samples=[(g.random(),g.random()) for _ in range(128)]
        samples += [(0.,0.),(1.,1.),(1.,0.),(math.nextafter(1.,0.),math.nextafter(0.,1.)),
                    (math.nextafter(.5,0.),math.nextafter(.25,1.))]
        for a,d in samples:
            f=Fixture(atp=(a,1.),ado=(d,0.));l=f.lease();q=l.consume(l.issue(f.request),1000003)
            exact=1000003*Fraction.from_float(a)*(1-Fraction.from_float(d))
            self.assertLessEqual(q.effective_budget,exact)
            self.assertLessEqual(q.effective_budget,q.base_budget)
        # Phase is observed and pinned, not used as a truth/plasticity gate.
        f=Fixture(atp=(.5,1.),ado=(.25,0.));f.observed=replace(f.observed,phase='nrem')
        l=f.lease();q=l.consume(l.issue(f.request),1024)
        self.assertEqual(q.effective_budget,384)
        self.assertFalse(q.execution_permitted)

    def test_zero_and_invalid_resource_values(self):
        for atp,ado in (((0.,1.),(0.,0.)),((1.,1.),(0.,1.))):
            f=Fixture(atp=atp,ado=ado);lease=f.lease();q=lease.consume(lease.issue(f.request),1024)
            self.assertEqual(q.effective_budget,0)
        for atp,ado in (((float('nan'),1.),(0.,0.)),((1.,1.),(float('inf'),0.)),
                        ((-1.,1.),(0.,0.)),((1.,1.),(0.,1.001)),((True,1.),(0.,0.))):
            with self.subTest(atp=atp,ado=ado),self.assertRaises(ValueError):
                Fixture(atp=atp,ado=ado)
        f=Fixture()
        with self.assertRaises(ValueError):replace(f.observed,cortex_tick=11)
        with self.assertRaises(ValueError):replace(f.observed,zones=(0,0))
        with self.assertRaises(ValueError):replace(f.observed,phase='unknown')

    def test_no_quantized_proxy_for_exact_clock_and_pool_state(self):
        f=Fixture(atp=(.501,1.),ado=(.199,0.));original=f.observed
        mutations=(replace(original,tick=11,cortex_tick=11),replace(original,time_ms=10.01),
                   replace(original,phase='nrem'),replace(original,atp=(.502,1.)),
                   replace(original,ado=(.198,0.)),replace(original,zone_count=3))
        for new in mutations:
            with self.subTest(new=new),self.assertRaisesRegex(ValueError,'changed or ticket tampered'):
                L=f.lease();ticket=L.issue(f.request);f.observed=new
                try:L.consume(ticket,1000)
                finally:f.observed=original
            with self.assertRaisesRegex(ValueError,'replayed'):L.consume(ticket,1000)

    def test_foreign_source_generation_context_and_owner(self):
        f=Fixture();orig=f.snapshot
        for key in ('owner','generation','context','scope_version'):
            l=f.lease();ticket=l.issue(f.request);f.snapshot=replace(orig,**{key:'other'})
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'foreign/stale'):
                l.consume(ticket,1000)
            f.snapshot=orig
        l=f.lease(join=lambda *_:False)
        with self.assertRaisesRegex(ValueError,'foreign/stale'):l.issue(f.request)
        l=f.lease()
        with self.assertRaisesRegex(ValueError,'foreign/stale'):
            l.issue(replace(f.request,source_pin='b'*64))

    def test_tampered_or_replayed_lease_and_origin(self):
        f=Fixture();l=f.lease();t=l.issue(f.request)
        with self.assertRaisesRegex(ValueError,'outstanding'):l.issue(f.request)
        with self.assertRaisesRegex(ValueError,'foreign/replayed'):l.consume(replace(t),100)
        with self.assertRaisesRegex(ValueError,'foreign/replayed'):l.consume(t,100)
        t=l.issue(f.request);object.__setattr__(t,'seal','b'*64)
        with self.assertRaisesRegex(ValueError,'tampered'):l.consume(t,100)
        l=f.lease(reader=lambda _:replace(f.observed,origin=STOCK_ORIGIN))
        with self.assertRaisesRegex(ValueError,'unqualified'):l.issue(f.request)

    def test_caller_hint_archive_energy_and_fixture_not_live_cap(self):
        f=Fixture();L=f.lease();ticket=L.issue(f.request)
        with self.assertRaisesRegex(ValueError,'not live'):
            dispatch_with_resource(f.world,f.intent,budget=1024,lease=L,ticket=ticket,source_pin=SOURCE)
        hint=ResourceHint('owner',f.world.version,256,0)
        archive=ArchiveEnergy('c'*64,12,(0,1),(.9,.5))
        self.assertEqual(archive.origin,'archive_energy_only')
        self.assertFalse(hasattr(archive,'atp') or hasattr(archive,'ado') or hasattr(archive,'cap'))
        for x in (hint,archive):
            with self.subTest(x=type(x)),self.assertRaisesRegex(ValueError,'live resource lease'):
                dispatch_with_resource(f.world,f.intent,budget=1024,lease=f.lease(),ticket=x,source_pin=SOURCE)

    def test_actual_energy_only_archive_not_reconstructed(self):
        from .archive_receipt_audit import _load, SMOKE, SMOKE_SHA
        root=Path(os.environ.get('GOA_ARCHIVE_ROOT',Path(__file__).resolve().parents[3]))
        raw=_load(root,SMOKE,SMOKE_SHA);window=raw['windows'][0]
        archive=ArchiveEnergy(SMOKE_SHA,window['start'],tuple(window['active']),
            tuple(window['energy'][z] for z in window['active']))
        self.assertEqual(archive.origin,'archive_energy_only')
        self.assertEqual(archive.energy,tuple(window['energy'][z] for z in window['active']))
        self.assertFalse(hasattr(archive,'atp') or hasattr(archive,'ado'))
        f=Fixture()
        with self.assertRaisesRegex(ValueError,'live resource lease'):
            dispatch_with_resource(f.world,f.intent,budget=1024,lease=f.lease(),ticket=archive,source_pin=SOURCE)

    def test_intent_navigation_and_source_exact_binding(self):
        f=Fixture();L=f.lease();ticket=L.issue(f.request)
        different=replace(f.intent,query=Query('a','r','c'))
        with self.assertRaisesRegex(ValueError,'source/intent'):
            dispatch_with_resource(f.world,different,budget=1024,lease=L,ticket=ticket,source_pin=SOURCE,allow_fixture=True)
        L=f.lease();ticket=L.issue(f.request)
        with self.assertRaisesRegex(ValueError,'source/intent'):
            dispatch_with_resource(f.world,f.intent,budget=1024,lease=L,ticket=ticket,source_pin='b'*64,allow_fixture=True)
        cue=(1.,)+(0.,)*63
        req=GraphRequest('owner',f.world.version,'ctx',('r',),1,cue=cue,active_zones=(0,),expected_scope_version=f.snapshot.scope_version)
        intent=GraphIntent(req);n1=NavigationBatch('owner',f.world.version,'ctx',(NavigationSeed('a',0,cue),))
        n2=replace(n1,candidates=(NavigationSeed('c',0,cue),))
        self.assertNotEqual(intent_fingerprint(intent,n1),intent_fingerprint(intent,n2))
        with self.assertRaisesRegex(ValueError,'resource zones'):
            bind_resource_request(intent,snapshot=f.snapshot,source_pin=SOURCE,zones=(1,),navigation=n1)

    def test_resource_changes_hard_cap_not_fact_or_knowledge(self):
        w=world_fixture();before=w.version
        high=Fixture(world=w).query(1024)
        low=Fixture(world=w,atp=(.5,.9),ado=(.25,.1)).query(1024)
        none=Fixture(world=w,atp=(0.,1.),ado=(0.,0.)).query(1024)
        self.assertEqual((high.quota.effective_budget,low.quota.effective_budget,none.quota.effective_budget),(1024,384,0))
        self.assertEqual((high.result.status,low.result.status),('fact','fact'))
        self.assertEqual(high.result.result.result.witnesses,low.result.result.result.witnesses)
        self.assertEqual(none.result.status,'unresolved');self.assertEqual(none.result.charged,0)
        self.assertIsNone(none.result.result.result)
        for x in (high,low,none):
            self.assertLessEqual(x.result.charged,x.quota.effective_budget)
            self.assertFalse(x.execution_permitted or x.result.execution_permitted)
        self.assertEqual(w.version,before)

    def test_owner_state_advance_during_detached_dispatch_refuses(self):
        f=Fixture();n=[0]
        def advancing_reader(request):
            n[0]+=1
            if n[0]==3:return replace(f.observed,tick=11,cortex_tick=11)
            return f.observed
        L=f.lease(reader=advancing_reader);ticket=L.issue(f.request)
        with self.assertRaisesRegex(ValueError,'changed during detached query'):
            dispatch_with_resource(f.world,f.intent,budget=1024,lease=L,ticket=ticket,source_pin=SOURCE,allow_fixture=True)

    def test_exact_actual_hkb_map_no_write_same_fact_across_resource_caps(self):
        path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not path or not Path(path).is_file():self.skipTest('set GOA_HKB_ULTIMATE_CORE')
        name='goa_resource_hkb_fixture';spec=importlib.util.spec_from_file_location(name,path)
        mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
        w=world_fixture(mod.Map,mod.Role,mod.Fact);before=w.version;before_dump=w.dump()
        a=Fixture(world=w).query(1024);b=Fixture(world=w,atp=(.5,1.),ado=(.25,0.)).query(1024)
        self.assertEqual((a.result.status,b.result.status),('fact','fact'))
        self.assertEqual(a.result.result.result.witnesses,b.result.result.result.witnesses)
        self.assertEqual(w.version,before);self.assertEqual(w.dump(),before_dump)

    def test_optional_actual_stock_physiology_api_initial_state_fixture(self):
        # Synthetic paused owner scaffold. Even if torch is available, this
        # does not make an authenticated production source join or physical tick.
        try:from ziwago.organism.physiology import OrganismPhysiology
        except ImportError:self.skipTest('stock torch physiology dependency unavailable')
        f=Fixture();c=OrganismPhysiology(2)
        scaffold=SimpleNamespace(chemistry=c,moe_cortex=SimpleNamespace(n_columns=2,global_clock_tick=0))
        before=(c.tick,c.time_ms,c.zone_atp.tolist(),c.zone_ado.tolist())
        reader=StockChemistryReader(scaffold);obs=reader.read(f.request)
        self.assertEqual((obs.tick,obs.cortex_tick,obs.atp,obs.ado),(0,0,(1.,1.),(0.,0.)))
        self.assertEqual((c.tick,c.time_ms,c.zone_atp.tolist(),c.zone_ado.tolist()),before)
        scaffold.moe_cortex.global_clock_tick=1
        with self.assertRaisesRegex(ValueError,'clock'):reader.read(f.request)
