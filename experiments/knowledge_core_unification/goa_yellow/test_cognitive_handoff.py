"""Current cognitive result handoff acceptance/refusal; detached fixtures only."""
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys
import unittest
import numpy as np

from .cognitive_menu import RelationIntent, GraphIntent, dispatch
from .navigation_read import NavigationIntent
from .extraction import GraphRequest, NavigationBatch, NavigationSeed
from .proofs import Query
from .goa_native import NativeBinding, native_page_geometry
from .cognitive_handoff import preflight_cognitive, CognitiveHandoffOwner
from .test_extraction import FixtureMap, Fact, Role
from .test_stock_role_transport import LocalOwner
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, Layout, HarmonicCode, Event

SOURCE='a'*64
CUE=(1.,-.25)+(0.,)*62


def load_hkb():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE') or os.environ.get('GOA_HKB_CORE_PATH')
    if not p or not Path(p).is_file():return None
    name='goa_cognitive_handoff_hkb_fixture';spec=importlib.util.spec_from_file_location(name,p)
    h=importlib.util.module_from_spec(spec);sys.modules[name]=h;spec.loader.exec_module(h);return h


class Fixture:
    def __init__(self, *,hkb=None,kind='direct',extra=False):
        self.hkb=hkb
        if kind=='direct':
            Map,R,F=(FixtureMap,Role,Fact) if hkb is None else (hkb.Map,hkb.Role,hkb.Fact)
            self.world=Map({'s':'T','b':'T'},(R('head','T','T'),),(F('h','ctx','s','head','b','independent'),))
            self.intent=RelationIntent('owner',self.world.version,'ctx',Query('s','head','b'))
            self.budget=512;pages=('h',)
        else:
            h=hkb;entities={x:'T' for x in ('s','a','b','g','wrong')};roles=tuple(h.Role(r,'T','T') for r in ('x','y','head','guard'))
            facts=[h.Fact('x','ctx','s','x','a','body1'),h.Fact('y','ctx','a','y','b','body2'),
                   h.Fact('g','ctx','s','guard','g','guard-source')]
            if extra:facts.append(h.Fact('x2','ctx','s','x','a','body3'))
            if kind!='inferred':facts.append(h.Fact('h','ctx','s','head','wrong' if kind=='collision' else 'b',
                                                    'body1' if kind=='dependent' else 'independent'))
            self.world=h.Map(entities,roles,tuple(facts));law=h.Law('law',('x','y'),'head',('guard','g'),('fit',))
            self.intent=RelationIntent('owner',self.world.version,'ctx',Query('s','head'),(law,),True,'support_masked')
            self.budget=4096;pages=('x','y')
        self.result=dispatch(self.world,self.intent,budget=self.budget)
        self.bank=NativeKnowledgeCore(1,Layout(),capacity=4);self.native=LocalOwner(1);self.resolve_calls=[]
        # Stock Page geometry is real stock computation on a synthetic event
        # fixture, not a physical acquisition or production identity join.
        rng=np.random.default_rng(99)
        for i,k in enumerate(pages):
            code=HarmonicCode.from_fields(self.bank.layout,tuple(rng.normal(size=n) for n in self.bank.layout.roles))
            a=self.bank.plan(code,(1.,),(0.,),(0.,)*4,1)
            assert self.bank.acquire('page-'+k,code,a,Event(code.fingerprint,i+1,0,1,1,.9,True))
        self.before=self.bank.fingerprint();self.graph_before=self.world.version

    def join(self,snapshot,source,owner,bank,intent):
        return snapshot.generation==self.world.version and source==SOURCE and owner is self.native and bank is self.bank and intent==self.intent

    def qualify(self,world,law,q,witness):
        if self.hkb is None:return False
        answer=self.hkb.read(world,(law,),self.intent.context,q.subject)
        return answer.status=='supported' and answer.values==(witness.object,)

    def resolve(self,fact):
        self.resolve_calls.append(fact.id)
        p=next((x for x in self.bank.pages if x.key=='page-'+fact.id),None)
        if p is None:return ()
        b=NativeBinding(fact,p.key,p.revision,p.fingerprint,p.event,p.zone,
                        (('object',0),('relation',0),('context',0)),.1)
        return native_page_geometry(b,p)

    def preflight(self,**kwargs):
        opts=dict(source_pin=SOURCE,cue64=CUE,uncertainty=.1,verification_budget=8192,
                  native_owner=self.native,native_bank=self.bank,qualify_owner=self.join,qualify_law=self.qualify)
        opts.update(kwargs)
        return preflight_cognitive(self.world,self.intent,self.result,**opts)

    def owner(self,**kwargs):
        opts=dict(get_map=lambda:self.world,intent=self.intent,result=self.result,source_pin=SOURCE,cue64=CUE,
                  uncertainty=.1,verification_budget=8192,native_owner=self.native,native_bank=self.bank,
                  qualify_owner=self.join,resolve_lanes=self.resolve,qualify_law=self.qualify)
        opts.update(kwargs)
        return CognitiveHandoffOwner(**opts)


class DirectHandoff(unittest.TestCase):
    def test_strict_fact_current_direct_view_replay(self):
        f=Fixture();a=f.preflight()
        self.assertEqual((a.status,a.request.status),('fact','fact'))
        self.assertEqual(tuple(p.id for p in a.request.support),('h',))
        self.assertIsNone(a.independent_head)
        self.assertTrue(a.direct_view_work>0)
        self.assertLessEqual(a.work_units,a.verification_budget)
        self.assertFalse(a.execution_permitted)
        self.assertEqual(f.resolve_calls,[])
        o=f.owner();r=o.readout();ticket=r.issue(o.request);plan=r.consume_native(ticket)
        self.assertEqual(tuple(e.pin.kind for e in plan.entries),('object','relation','context'))
        self.assertTrue(all(e.pin.fact.id=='h' for e in plan.entries));self.assertFalse(plan.execution_permitted)
        self.assertEqual(f.resolve_calls,['h','h'])
        self.assertEqual(f.bank.fingerprint(),f.before);self.assertEqual(f.world.version,f.graph_before)

    def test_replay_budget_includes_direct_view_and_owner_join(self):
        f=Fixture()
        for opts in ({'verification_budget':1},{'qualify_owner':None},{'native_owner':None},
                     {'source_pin':'b'*64},{'native_bank':object()}):
            with self.subTest(opts=opts),self.assertRaises(ValueError):f.preflight(**opts)
        wrong=replace(f.result,reason='fabricated')
        with self.assertRaisesRegex(ValueError,'replay differs'):
            preflight_cognitive(f.world,f.intent,wrong,source_pin=SOURCE,cue64=CUE,uncertainty=.1,
                verification_budget=8192,native_owner=f.native,native_bank=f.bank,qualify_owner=f.join)

    def test_navigation_single_alternative_never_identity_handoff(self):
        f=Fixture();cue=(1.,)+(0.,)*63
        q=GraphRequest('owner',f.world.version,'ctx',('head',),1,cue=cue,active_zones=(0,),expected_scope_version=f.world.scope_versions['ctx'])
        nav=NavigationBatch('owner',f.world.version,'ctx',(NavigationSeed('s',0,cue),))
        i=NavigationIntent(q);r=dispatch(f.world,i,budget=1024,navigation=nav)
        self.assertEqual(r.status,'single_candidate_alternative');self.assertFalse(r.result.identity_verified)
        for intent in (i,GraphIntent(q)):
            with self.assertRaisesRegex(ValueError,'navigation is not identity'):
                preflight_cognitive(f.world,intent,r,source_pin=SOURCE,cue64=CUE,uncertainty=.1,
                    verification_budget=8192,native_owner=f.native,native_bank=f.bank,qualify_owner=lambda *_:True)

    def test_stale_graph_and_native_bank_refuse_live_geometry_lease(self):
        f=Fixture();o=f.owner();r=o.readout();ticket=r.issue(o.request)
        f.world.version='new-generation'
        with self.assertRaisesRegex(ValueError,'foreign/stale'):r.consume(ticket)
        f=Fixture();o=f.owner();r=o.readout();ticket=r.issue(o.request)
        page,=f.bank.pages;a=f.bank.plan(page.code,(1.,),(0.,),(0.,)*4,1)
        self.assertTrue(f.bank.learn(a,Event(page.code.fingerprint,2,0,1,1,.9,True)))
        with self.assertRaisesRegex(ValueError,'unverified/conflicting'):r.consume(ticket)


class ActualConditionalHandoff(unittest.TestCase):
    def setUp(self):
        self.h=load_hkb()
        if self.h is None:self.skipTest('set GOA_HKB_ULTIMATE_CORE')

    def test_current_supported_witness_and_head_separate_from_geometry(self):
        f=Fixture(hkb=self.h,kind='supported');a=f.preflight()
        self.assertEqual((a.status,a.request.status),('conditional_supported','derived'))
        self.assertEqual(tuple(p.id for p in a.request.support),('x','y'))
        self.assertEqual(tuple(p.id for p in a.request.guards),('g',))
        self.assertEqual(a.independent_head.id,'h');self.assertEqual(a.independent_head.source,'independent')
        self.assertEqual(a.support_law,'law');self.assertEqual(a.direct_view_work,0)
        self.assertFalse(a.execution_permitted)
        o=f.owner();r=o.readout();ticket=r.issue(o.request);plan=r.consume_native(ticket)
        self.assertEqual(tuple(e.pin.fact.id for e in plan.entries),('x','x','x','y','y','y'))
        self.assertEqual(f.resolve_calls,['x','y','x','y'])
        self.assertFalse(plan.execution_permitted)
        self.assertEqual(f.bank.fingerprint(),f.before);self.assertEqual(f.world.version,f.graph_before)

    def test_all_support_modes_and_actual_direct_map(self):
        direct=Fixture(hkb=self.h);admitted=direct.preflight()
        self.assertEqual(admitted.status,'fact');self.assertEqual(direct.world.version,direct.graph_before)
        f=Fixture(hkb=self.h,kind='supported');witnesses=[]
        for mode in ('support_scalar','support_masked','support_blockers'):
            f.intent=replace(f.intent,mode=mode);f.result=dispatch(f.world,f.intent,budget=4096)
            a=f.preflight();self.assertEqual(a.status,'conditional_supported')
            witnesses.append((a.request.support,a.request.guards,a.independent_head))
        self.assertTrue(all(x==witnesses[0] for x in witnesses))
        self.assertEqual(f.bank.fingerprint(),f.before);self.assertEqual(f.world.version,f.graph_before)

    def test_support_gate_refuses_unqualified_law_and_source_subset_change(self):
        f=Fixture(hkb=self.h,kind='supported')
        for law in (None,lambda *_:False):
            with self.assertRaisesRegex(ValueError,'law qualification'):f.preflight(qualify_law=law)
        f=Fixture(hkb=self.h,kind='supported',extra=True)
        self.assertEqual(f.result.status,'conditional_supported')
        with self.assertRaisesRegex(ValueError,'differs from base ordered proof'):f.preflight()

    def test_no_bare_derived_dependent_inferred_collision_or_visible(self):
        for kind in ('dependent','inferred','collision'):
            f=Fixture(hkb=self.h,kind=kind)
            with self.assertRaisesRegex(ValueError,'only current strict facts'):f.preflight()
        f=Fixture(hkb=self.h,kind='supported')
        i=replace(f.intent,mode='strict_path');r=dispatch(f.world,i,budget=4096)
        self.assertEqual(r.status,'derived')
        for intent,result in ((i,r),(replace(f.intent,mode='hkb_visible'),f.result)):
            with self.assertRaisesRegex(ValueError,'only current strict facts'):
                preflight_cognitive(f.world,intent,result,source_pin=SOURCE,cue64=CUE,uncertainty=.1,
                    verification_budget=8192,native_owner=f.native,native_bank=f.bank,qualify_owner=lambda *_:True,
                    qualify_law=f.qualify)

    def test_independent_head_revision_invalidates_ticket(self):
        f=Fixture(hkb=self.h,kind='supported');o=f.owner();r=o.readout();ticket=r.issue(o.request)
        old=f.world.records['h'];f.world=f.world.revise(retract=(old.key,),add=(replace(old,source='new-head'),))
        with self.assertRaisesRegex(ValueError,'foreign/stale'):r.consume(ticket)
        self.assertEqual(f.bank.fingerprint(),f.before)
