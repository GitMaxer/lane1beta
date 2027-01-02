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
from .navigation_read import NavigationIntent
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
    def __init__(self, *,atp=(1.,1.),ado=(0.,0.),world=None,intent=None,zones=(0,1),navigation=None):
        self.world=world_fixture() if world is None else world
        self.intent=RelationIntent("owner",self.world.version,"ctx",Query("a","r","b")) if intent is None else intent
        self.native=object()
        self.snapshot=SnapshotPin("owner",self.world.version,"ctx",self.world.scope_versions["ctx"])
        self.navigation=navigation
        self.request=bind_resource_request(self.intent,snapshot=self.snapshot,source_pin=SOURCE,zones=zones,navigation=navigation)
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
        opts=dict(budget=budget,lease=lease,ticket=ticket,source_pin=SOURCE,allow_fixture=True,navigation=self.navigation)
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

    def navigation_fixture(self, *,same=False,single=False,max_candidates=64):
        w=FixtureMap({"a":"A","x":"A","off":"A","b":"B","c":"B"},(Role("r","A","B"),),
                     (Fact("fa","ctx","a","r","b","source-a"),
                      Fact("fx","ctx","x","r","b" if same else "c","source-x"),
                      Fact("fo","ctx","off","r","c","source-off")))
        cue=(1.,)+(0.,)*63
        q=GraphRequest('owner',w.version,'ctx',('r',),1,cue=cue,active_zones=(0,),
                       expected_scope_version=w.scope_versions['ctx'])
        candidates=(NavigationSeed('a',0,cue),NavigationSeed('off',1,cue)) if single else (
            NavigationSeed('a',0,cue),NavigationSeed('x',0,cue),NavigationSeed('off',1,cue))
        nav=NavigationBatch('owner',w.version,'ctx',candidates)
        return w,NavigationIntent(q,max_candidates=max_candidates),nav

    def test_navigation_resource_cap_preserves_exact_alternatives_and_active_zones(self):
        w,intent,nav=self.navigation_fixture();before=w.version
        high=Fixture(world=w,intent=intent,navigation=nav,zones=(0,),atp=(1.,),ado=(0.,)).query(2048)
        low=Fixture(world=w,intent=intent,navigation=nav,zones=(0,),atp=(.5,),ado=(0.,)).query(2048)
        zero=Fixture(world=w,intent=intent,navigation=nav,zones=(0,),atp=(0.,),ado=(0.,)).query(2048)
        self.assertEqual((high.quota.effective_budget,low.quota.effective_budget,zero.quota.effective_budget),(2048,1024,0))
        self.assertEqual((high.result.status,low.result.status),('ambiguous','ambiguous'))
        self.assertEqual(high.result.result.alternatives,low.result.result.alternatives)
        self.assertEqual(tuple(a.subject for a in high.result.result.alternatives),('a','x'))
        self.assertEqual(tuple(a.values for a in high.result.result.alternatives),(('b',),('c',)))
        for r in (high,low,zero):
            self.assertEqual(r.result.purpose,'navigation_alternatives')
            self.assertFalse(r.result.result.identity_verified or r.execution_permitted)
            self.assertTrue(all(not a.identity_verified for a in r.result.result.alternatives))
            self.assertLessEqual(r.result.charged,r.quota.effective_budget)
        self.assertEqual(zero.result.status,'unresolved');self.assertEqual(zero.result.charged,0)
        self.assertEqual(w.version,before)

    def test_navigation_agreement_single_and_truncation_not_identity(self):
        for opts,status in (({'same':True},'invariant_over_selected'),
                            ({'single':True},'single_candidate_alternative'),
                            ({'same':True,'max_candidates':1},'alternatives_incomplete')):
            w,intent,nav=self.navigation_fixture(**opts)
            r=Fixture(world=w,intent=intent,navigation=nav,zones=(0,),atp=(1.,),ado=(0.,)).query(2048)
            self.assertEqual(r.result.status,status)
            self.assertFalse(r.result.result.identity_verified)
            self.assertTrue(all(not a.identity_verified for a in r.result.result.alternatives))

    def test_navigation_current_batch_and_explicit_active_zone_binding(self):
        w,i,n=self.navigation_fixture();f=Fixture(world=w,intent=i,navigation=n,zones=(0,),atp=(1.,),ado=(0.,))
        for nav in (None,replace(n,owner='other'),replace(n,generation='old'),replace(n,context='other')):
            with self.subTest(nav=nav),self.assertRaises(ValueError):
                bind_resource_request(i,snapshot=f.snapshot,source_pin=SOURCE,zones=(0,),navigation=nav)
        for request,zones in ((i.request,(1,)),(replace(i.request,active_zones=()),(0,)),
                              (replace(i.request,expected_scope_version='old'),(0,))):
            with self.subTest(zones=zones),self.assertRaises(ValueError):
                bind_resource_request(replace(i,request=request),snapshot=f.snapshot,source_pin=SOURCE,zones=zones,navigation=n)
        # Same query, but a relabelled/reordered source batch cannot reuse cap.
        changed=(replace(n,candidates=n.candidates[::-1]),
                 replace(n,candidates=(replace(n.candidates[0],zone=1),*n.candidates[1:])),
                 replace(n,candidates=(replace(n.candidates[0],vector=(0.,1.)+(0.,)*62),*n.candidates[1:])))
        for nav in changed:
            L=f.lease();ticket=L.issue(f.request)
            with self.assertRaisesRegex(ValueError,'source/intent'):
                dispatch_with_resource(w,i,budget=2048,lease=L,ticket=ticket,source_pin=SOURCE,navigation=nav,allow_fixture=True)
        # Bound entire supplied batch, independently of selection prefix.
        full=replace(n,candidates=n.candidates[:1]*256)
        self.assertNotEqual(intent_fingerprint(i,full),intent_fingerprint(i,n))
        with self.assertRaises(ValueError):intent_fingerprint(i,replace(full,candidates=full.candidates+(n.candidates[0],)))

    def test_actual_hkb_conditional_support_mode_resource_cap_preserves_status(self):
        path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not path or not Path(path).is_file():self.skipTest('set GOA_HKB_ULTIMATE_CORE')
        name='goa_resource_support_hkb_fixture';spec=importlib.util.spec_from_file_location(name,path)
        h=importlib.util.module_from_spec(spec);sys.modules[name]=h;spec.loader.exec_module(h)
        w=h.Map({'s':'T','a':'T','b':'T'},tuple(h.Role(r,'T','T') for r in ('x','y','head')),
                (h.Fact('x','ctx','s','x','a','body1'),h.Fact('y','ctx','a','y','b','body2'),
                 h.Fact('h','ctx','s','head','b','independent')))
        laws=(h.Law('law',('x','y'),'head'),);before=w.version
        for mode in ('support_scalar','support_masked','support_blockers'):
            i=RelationIntent('owner',w.version,'ctx',Query('s','head'),laws,True,mode)
            high=Fixture(world=w,intent=i).query(8192)
            low=Fixture(world=w,intent=i,atp=(.5,1.),ado=(0.,0.)).query(8192)
            self.assertEqual((high.result.status,low.result.status),('conditional_supported','conditional_supported'))
            self.assertTrue(high.result.result.path.independent_plan and low.result.result.path.independent_plan)
            self.assertEqual(high.result.result.support.values,low.result.result.support.values)
            self.assertFalse(high.result.execution_permitted or low.result.execution_permitted)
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
