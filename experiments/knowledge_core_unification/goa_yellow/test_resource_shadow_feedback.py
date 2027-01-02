import os,unittest
from dataclasses import replace,asdict
try:
    from .resource_shadow_feedback import *
    from .structural_shadow_feedback import StructuralUtility
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .goa_native import SnapshotPin
    from .stock_resource import ZonalObservation
    from .adaptive_routing import resource_cap
except ImportError:
    from resource_shadow_feedback import *
    from structural_shadow_feedback import StructuralUtility
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.goa_native import SnapshotPin
    from experiments.knowledge_core_unification.goa_yellow.stock_resource import ZonalObservation
    from experiments.knowledge_core_unification.goa_yellow.adaptive_routing import resource_cap

SOURCE='a'*64
@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class ResourceShadowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def setUp(self):self.m={f'{p}_owner_{i}':p for p in ('fit','cal','gate','held') for i in range(2)}
    def make(self,owner='fit_owner_0',n=9):
        h=self.h;w=h.Map({'p':'T',**{f'o{i}':'T' for i in range(n)}},(h.Role('rel','T','T',False),),tuple(h.Fact(f'f{i}','C','p','rel',f'o{i}','coobserved') for i in range(n)))
        req=GraphRequest(owner,w.version,'C',('rel',),subjects=('p',),expected_scope_version=w.scope_versions['C']);g=GraphIntent(req,'compatibility_interval','escrow_cover')
        return w,g
    def collector(self,origin=FIXTURE_ORIGIN):return ResourceShadowFeedback(self.b,self.m,utility=StructuralUtility('compatibility_interval',2,16384),challenger='incremental_partition',resource_origin=origin)
    def fixture(self,w,g,atp=(.501,.9),ado=(.199,.05)):
        q=g.request;s=SnapshotPin(q.owner,q.generation,q.context,q.expected_scope_version);zones=(0,1)
        a=bind_resource_request(g,snapshot=s,source_pin=SOURCE,zones=zones);b=bind_resource_request(replace(g,solver='incremental_partition'),snapshot=s,source_pin=SOURCE,zones=zones)
        state={'snapshot':s,'obs':ZonalObservation(FIXTURE_ORIGIN,10,10,10.,'awake',2,zones,atp,ado),'calls':0,'change_at':None}
        native=object()
        def read(_):
            state['calls']+=1
            if state['change_at']==state['calls']:state['obs']=replace(state['obs'],atp=(.502,.9))
            return state['obs']
        lease=ResourceLease.detached_fixture(native,reader=read,current_snapshot=lambda:state['snapshot'],qualify_owner=lambda r,o:o is native and r in (a,b))
        return lease,a,b,state
    def observe(self,c,w,g,f,cap=100000,allow=True):
        lease,a,b,_=f;return c.observe_lease(w,g,cap=cap,lease=lease,champion_request=a,challenger_request=b,source_pin=SOURCE,allow_fixture=allow)
    def test_exact_frozen_fixture_cap_and_pair(self):
        w,g=self.make();f=self.fixture(w,g);c=self.collector();version=w.version;r=self.observe(c,w,g,f)
        self.assertEqual(r.status,'recorded',r.reason);a=r.receipt
        expected=resource_cap(a.resource_base,atp_q8=128,ado_q8=51)
        self.assertEqual(a.effective_cap,expected);self.assertEqual(a.resource_base,100000-a.resource_fee_per_arm);self.assertEqual(a.resource_origin,FIXTURE_ORIGIN)
        self.assertEqual((a.champion_exact,a.challenger_exact),(1,1));self.assertEqual(r.charged,a.champion_work+a.challenger_work)
        self.assertLessEqual(a.champion_dispatch+FEEDBACK_FEE,a.effective_cap);self.assertLessEqual(a.challenger_dispatch+FEEDBACK_FEE,a.effective_cap)
        self.assertEqual(w.version,version);self.assertEqual(f[3]['calls'],10);self.assertTrue(c.audit_receipt(a));self.assertNotIn(SOURCE,str(asdict(a)));self.assertNotIn('coobserved',str(asdict(a)))
        self.assertEqual(self.observe(c,w,g,f).reason,'replayed_request');self.assertFalse(c.audit_receipt(replace(a,effective_cap=100000)))
    def test_hint_separate_not_stock_authority(self):
        w,g=self.make();hint=ResourceHint(g.request.owner,w.version,128,64)
        c=self.collector(HINT_ORIGIN);a=c.observe_hint(w,g,cap=100000,hint=hint);self.assertEqual(a.status,'recorded',a.reason)
        self.assertEqual(a.receipt.effective_cap,resource_cap(100000-HINT_FEE,atp_q8=128,ado_q8=64));self.assertEqual(a.receipt.resource_origin,HINT_ORIGIN)
        self.assertEqual(self.collector(STOCK_ORIGIN).observe_hint(w,g,cap=100000,hint=hint).reason,'external_hint_is_not_stock_authority')
        f=self.fixture(w,g);self.assertEqual(self.observe(self.collector(STOCK_ORIGIN),w,g,f).reason,'unqualified_resource_origin_or_quota')
        self.assertEqual(self.observe(self.collector(),w,g,self.fixture(w,g),allow=False).reason,'explicit_fixture_mode_required')
        self.assertEqual(self.collector().observe(w,g,cap=100000).reason,'explicit_resource_lease_or_hint_required')
        self.assertEqual(self.collector(HINT_ORIGIN).observe_hint(w,g,cap=100000,hint=replace(hint,owner='foreign')).reason,'foreign_or_invalid_resource_hint')
    def test_same_q8_exact_cut_changed_between_arms(self):
        w,g=self.make();f=self.fixture(w,g);f[3]['change_at']=3;c=self.collector();r=self.observe(c,w,g,f)
        self.assertEqual(r.status,'refused');self.assertEqual(r.reason,'resource_state_moved_between_arms');self.assertIsNone(r.receipt);self.assertIn('integrity',c.review().reason)
        # ATP .501 and .502 both floor to128: quantized equality is not enough.
        self.assertEqual(int(.501*256),int(.502*256))
    def test_changed_during_dispatch_no_receipt(self):
        w,g=self.make();f=self.fixture(w,g);f[3]['change_at']=7;c=self.collector();r=self.observe(c,w,g,f)
        self.assertEqual(r.status,'refused');self.assertIsNone(r.receipt);self.assertGreater(r.charged,2*(LEASE_BASE_FEE+2*LEASE_ZONE_FEE));self.assertLessEqual(r.charged,200000);self.assertIn('integrity',c.review().reason)
    def test_stale_foreign_source_and_intent(self):
        w,g=self.make();f=self.fixture(w,g);lease,a,b,state=f;c=self.collector()
        bad=w.revise(retract=('f0',));self.assertEqual(self.observe(c,bad,g,f).reason,'foreign_or_stale_generation')
        self.assertEqual(c.observe_lease(w,g,cap=100000,lease=lease,champion_request=a,challenger_request=replace(b,source_pin='b'*64),source_pin=SOURCE,allow_fixture=True).reason,'different_resource_owner_cut_or_source')
        self.assertEqual(c.observe_lease(w,g,cap=100000,lease=lease,champion_request=a,challenger_request=a,source_pin=SOURCE,allow_fixture=True).reason,'foreign_resource_intent')
        state['snapshot']=replace(state['snapshot'],owner='foreign');r=self.observe(c,w,g,f);self.assertEqual(r.status,'refused');self.assertIsNone(r.receipt)
    def test_resource_zero_and_monotonic_hint_caps(self):
        w,g=self.make();c=self.collector();r=self.observe(c,w,g,self.fixture(w,g,atp=(0.,1.)))
        self.assertEqual(r.reason,'resource_budget_no_pair');self.assertIsNone(r.receipt);self.assertLessEqual(r.charged,200000)
        caps=[]
        for a in (64,128,256):
            c=self.collector(HINT_ORIGIN);r=c.observe_hint(w,g,cap=100000,hint=ResourceHint(g.request.owner,w.version,a,64));self.assertEqual(r.status,'recorded',r.reason);caps.append(r.receipt.effective_cap)
        self.assertEqual(caps,sorted(caps));self.assertTrue(all(x<=100000 for x in caps))
    def test_frozen_holdouts_and_reset(self):
        c=self.collector()
        for part in ('fit','cal','gate','held'):
            for i in range(2):
                for n in (7,9):
                    w,g=self.make(f'{part}_owner_{i}',n);r=self.observe(c,w,g,self.fixture(w,g));self.assertEqual(r.status,'recorded',r.reason)
            self.assertTrue(c.freeze())
        review=c.review();self.assertEqual(review.recommendation,'escrow_cover');self.assertFalse(review.runtime_activation);self.assertEqual(review.gate_counts[:3],(4,4,4))
        r=c.frozen('held')[0];c.drift_reset(self.m);self.assertFalse(c.audit_receipt(r));self.assertEqual(c.phase,'fit')

if __name__=='__main__':unittest.main()
