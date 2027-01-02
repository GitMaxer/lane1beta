"""Public stock preflight work cap / clock-incarnation tests with synthetic
acquisition fixtures. No native tick, actual Event or HKB write claimed.
"""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import os,unittest,numpy as np
from .goa_native import NativeBinding,MAX_NATIVE_PREFLIGHT_CAPACITY
from .test_nested_handoff import Harness,load
from .test_source_association import SourceHarness
from .test_recursive_handoff import prep,export
from .benchmark_proofs_hkb import load_core
from .benchmark_recursive_reasoning import fixture,FULL
from .recursive_reasoning import recursive_reason
from .recursive_source_association import RecursiveSourceGuard,RecursiveAssociationBatch,RecursiveAssociationRow,RecursiveNativeInput
from .observed_source_contract import ObservedSourceClaim
from .nested_handoff import DAGSource
from .law_catalog import CatalogBudget
from .live_cut_guard import FIXTURE
from .test_stock_role_transport import LocalOwner
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,Event,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView

class RecursiveFixture:
    def __init__(self):
        p=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_CORE_PATH');core=load_core(p)
        self.args=prep(core,fixture(core,3,[(0,1),(1,2)],direction='right'))
        self.result=recursive_reason(*self.args,budget=FULL)
        self.opts=dict(selected_object='x2',cue64=(1.,)+(0.,)*63,verification_budget=FULL,catalog_budget=CatalogBudget())
        self.env=export(self.args,self.result,'x2',cue64=self.opts['cue64'])
        self.owner=LocalOwner(1);self.owner.chemistry=SimpleNamespace(tick=7);self.owner.moe_cortex.global_clock_tick=7
        self.bank=NativeKnowledgeCore(1,Layout(),capacity=len(self.env.receipts));rng=np.random.default_rng(42);captures=[]
        for i,leaf in enumerate(self.env.receipts):
            h=HarmonicCode.from_fields(self.bank.layout,tuple(rng.normal(size=n) for n in self.bank.layout.roles))
            a=self.bank.plan(h,(1.,),(0.,),(0.,)*4,1);e=Event(h.fingerprint,i+1,0,1,1,.9,True)
            assert self.bank.acquire('page-'+leaf.fact.id,h,a,e);captures.append((h,e))
        self.view=CoordinateView(self.owner,self.bank);rows=[];items=[]
        for leaf,(h,e) in zip(self.env.receipts,captures):
            page=next(p for p in self.bank.pages if p.event==e.key)
            lease=self.view.compose(*(self.view.address(page.key,r) for r in ROLES));a=self.bank.plan(h,(1.,),(0.,),(0.,)*4,1)
            bind=NativeBinding(leaf.fact,page.key,page.revision,page.fingerprint,page.event,page.zone,tuple((r,0) for r in ROLES),a.weights[0])
            occ=tuple((n,i,self.env.nodes[n].rank) for n,i in leaf.occurrences)
            src=DAGSource(leaf.fact.id,leaf.independence_group,sha256(leaf.fact.id.encode()).hexdigest(),lease.h.fingerprint,tuple((x.key,x.role,x.revision,x.page_sha,x.event,x.field_sha) for x in lease.addresses),a.zones,a.weights,a.energy,lease.lineage,lease.context_epoch)
            rows.append(RecursiveAssociationRow(occ,ObservedSourceClaim(leaf.fact,src,e,sha256(('fixture:'+leaf.fact.id).encode()).hexdigest())))
            items.append(RecursiveNativeInput(occ,bind,lease,a))
        self.authority=object();self.clock=object();self.items=tuple(items);self.rows=tuple(rows)
        env=self.env
        self.batch=RecursiveAssociationBatch(FIXTURE,self.authority,self.clock,self.args[1],self.owner,self.bank,10,7,7,self.bank.revision,env.snapshot,env.catalog_pin,env.proof_certificate,env.seal,env.selected,env.alternatives,self.rows)
    def guard(self,**kwargs):
        o=dict(read_batch=lambda:self.batch,authenticate_acquisition=lambda b,r,p:r in self.rows and r.source.event.key==p.event,authority=self.authority,clock=self.clock,owner=self.owner,bank=self.bank,view=self.view,allow_fixture=True)
        o.update(kwargs);return RecursiveSourceGuard(**o)
    def issue(self,g):return g.issue(*self.args,self.result,self.env,self.items,**self.opts)

class TestPreflightCapacity(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('exact HKB core required')
    def test_inventory_cost_is_external_and_bounded_before_first_scan(self):
        h=Harness(self.core);s=SourceHarness(self.core);r=RecursiveFixture()
        original=NativeKnowledgeCore.pages.fget;seen=[]
        def pages(bank):
            seen.append(bank)
            return original(bank)
        with patch.object(NativeKnowledgeCore,'pages',property(pages)):
            h.issue(h.guard());n=len(seen);self.assertGreater(n,len(h.env.leaves));seen.clear()
            s.admit();m=len(seen);self.assertEqual(m,len(s.x.env.leaves));seen.clear()
            r.issue(r.guard());q=len(seen);self.assertGreater(q,len(r.env.receipts));seen.clear()
            # Declared current capacity uses cheap public bank field, not
            # inventory enumeration. Actual small bank can conservatively
            # refuse high declared capacity; no caller-crafted page list.
            for x,build in ((h,lambda:h.guard(max_bank_capacity=1)),(s.x,lambda:s.adapter(max_bank_capacity=1)),(r,lambda:r.guard(max_bank_capacity=1))):
                with self.assertRaisesRegex(ValueError,'capacity'):build()
                self.assertEqual(seen,[])
            with self.assertRaisesRegex(ValueError,'capacity'):h.guard(max_bank_capacity=MAX_NATIVE_PREFLIGHT_CAPACITY+1)
            self.assertEqual(seen,[])
            g=h.guard();h.bank.capacity+=1
            with self.assertRaisesRegex(ValueError,'capacity'):h.issue(g)
            self.assertEqual(seen,[])
        print('GOA_NATIVE_PREFLIGHT_PAGE_CALLS',dict(nested=n,nested_leaves=len(h.env.leaves),external=m,external_leaves=len(s.x.env.leaves),recursive=q,recursive_leaves=len(r.env.receipts)))
    def test_same_tick_clock_component_and_capacity_mutation(self):
        for kind in ('chemistry','cortex','capacity'):
            with self.subTest(kind=kind):
                h=Harness(self.core);g=h.guard();t=h.issue(g)
                if kind=='chemistry':h.owner.chemistry=SimpleNamespace(tick=7)
                elif kind=='cortex':h.owner.moe_cortex=SimpleNamespace(global_clock_tick=7)
                else:h.bank.capacity+=1
                with self.assertRaisesRegex(ValueError,'capacity|incarnation'):g.consume(t)
                with self.assertRaises(ValueError):g.consume(t)
                s=SourceHarness(self.core);a=s.adapter()
                if kind=='chemistry':s.x.owner.chemistry=SimpleNamespace(tick=7)
                elif kind=='cortex':s.x.owner.moe_cortex=SimpleNamespace(global_clock_tick=7)
                else:s.x.bank.capacity+=1
                with self.assertRaisesRegex(ValueError,'capacity|incarnation'):s.admit(a)
                r=RecursiveFixture();g=r.guard();t=r.issue(g)
                if kind=='chemistry':r.owner.chemistry=SimpleNamespace(tick=7)
                elif kind=='cortex':r.owner.moe_cortex=SimpleNamespace(global_clock_tick=7)
                else:r.bank.capacity+=1
                with self.assertRaisesRegex(ValueError,'capacity|incarnation'):g.consume(t)
                with self.assertRaises(ValueError):g.consume(t)
