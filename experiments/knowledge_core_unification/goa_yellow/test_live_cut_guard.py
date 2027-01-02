"""Detached exact Map identity/clock ABA tests using stock NKB role plans.
No physical ticks or authenticated production source receipts are generated.
"""
from dataclasses import replace
from types import SimpleNamespace
import os,importlib.util,sys,unittest
from .live_cut_guard import LiveCutGuard,OwnerCut,CutTicket,FIXTURE
from .test_stock_role_transport import Fixture
from .test_goa_native_bridge import world_fixture

class Harness:
    def __init__(self,world=None):
        self.f=Fixture(world=world);self.f.native.chemistry=SimpleNamespace(tick=13)
        self.f.native.moe_cortex.global_clock_tick=13
        self.match=self.f.match();self.authority=object();self.clock=object()
        f=self.f;m=self.match
        self.cut=OwnerCut(FIXTURE,self.authority,self.clock,f.world,f.native,f.bank,101,13,13,
            m.request.snapshot,m.request.fingerprint,'a'*64,m.seal,m.source,m.lineage,m.bank_revision,
            m.context_epoch,tuple((a.key,a.role,a.revision,a.page_sha,a.event) for a in f.lease.addresses))
    def guard(self,**kwargs):
        f=self.f
        opts=dict(capture_current=lambda:self.cut,authority=self.authority,clock=self.clock,
            owner=f.native,bank=f.bank,view=f.coordinates,lease=f.lease,allow_fixture=True)
        opts.update(kwargs)
        return LiveCutGuard(**opts)

class LiveCut(unittest.TestCase):
    def test_exact_stock_plan_once(self):
        x=Harness();g=x.guard();t=g.issue(x.match)
        self.assertIs(g.consume(t),x.cut)
        self.assertFalse(t.execution_permitted)
        with self.assertRaises(ValueError):g.consume(t)
        with self.assertRaises(ValueError):g.issue(x.match)
        self.assertEqual(x.f.before,x.f.bank.fingerprint())
    def test_equal_digest_new_object_and_same_object_aba(self):
        for variant in ('replacement','restored'):
            x=Harness();g=x.guard();t=g.issue(x.match)
            if variant=='replacement':
                b=world_fixture();self.assertEqual(b.version,x.cut.world.version)
                self.assertIsNot(b,x.cut.world);x.cut=replace(x.cut,world=b)
            else:
                # A→B→A exact pointer restoration, producer advances monotonic cut.
                a=x.cut;self.assertIs(a.world,x.f.world)
                x.cut=replace(a,world=world_fixture(with_head=False),epoch=a.epoch+1)
                x.cut=replace(a,epoch=a.epoch+2)
            with self.assertRaises(ValueError):g.consume(t)
    def test_foreign_source_clock_and_page_controls(self):
        for key,value in [('epoch',102),('authority',object()),('clock',object()),
                          ('owner',object()),('bank',object()),('tick',14),('cortex_tick',14),
                          ('source_receipt','b'*64),('stock_seal','e'*64),('activation_source','c'*64),('request_pin','d'*64),
                          ('lineage','foreign'),('bank_revision',99),('context_epoch',99),('addresses',()),
                          ('epoch',-1),('source_receipt','invalid')]:
            with self.subTest(key=key,value=value):
                x=Harness();g=x.guard();t=g.issue(x.match);x.cut=replace(x.cut,**{key:value})
                with self.assertRaises(ValueError):g.consume(t)
                with self.assertRaises(ValueError):g.consume(t)
    def test_actual_stock_clock_move_and_forged_ticket(self):
        for what in ('clock','forgery','permutation'):
            x=Harness();g=x.guard();t=g.issue(x.match)
            if what=='clock':x.f.native.moe_cortex.global_clock_tick+=1
            elif what=='permutation':x.cut=replace(x.cut,addresses=x.cut.addresses[::-1])
            else:t=CutTicket(t.cut,t.match)
            with self.assertRaises(ValueError):g.consume(t)
    def test_capture_drift_and_fixture_rejection(self):
        x=Harness();cut=x.cut;rows=iter((cut,replace(cut,epoch=102)))
        with self.assertRaises(ValueError):x.guard(capture_current=lambda:next(rows)).issue(x.match)
        with self.assertRaises(ValueError):x.guard(allow_fixture=False).issue(x.match)
    def test_exact_pinned_hkb_map_optional(self):
        file=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_CORE_PATH')
        if not file:self.skipTest('set HKB_CORE_FILE to exact pinned read-only HKB core')
        spec=importlib.util.spec_from_file_location('cut_hkb_core',file);m=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=m;spec.loader.exec_module(m)
        a=world_fixture(m.Map,m.Role,m.Fact);b=world_fixture(m.Map,m.Role,m.Fact)
        self.assertEqual(a.version,b.version);self.assertIsNot(a,b)
        x=Harness(a);g=x.guard();t=g.issue(x.match)
        x.cut=replace(x.cut,world=b,epoch=x.cut.epoch+2)
        with self.assertRaises(ValueError):g.consume(t)
        y=Harness(a);g=y.guard();t=g.issue(y.match);self.assertIs(g.consume(t).world,a)
