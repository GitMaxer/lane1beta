import os,unittest
from dataclasses import replace,asdict
try:
    from .structural_shadow_feedback import *
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .test_fact_compatibility import fixture
except ImportError:
    from structural_shadow_feedback import *
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.test_fact_compatibility import fixture

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class StructuralShadowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def setUp(self):self.m={f'{part}_private_owner_{i}':part for part in ('fit','cal','gate','held') for i in range(2)}
    def make(self,owner,n=7,purpose='compatibility_interval',solver='escrow_cover'):
        h=self.h;entities={'p':'T',**{f'o{i}':'T' for i in range(n)}}
        w=h.Map(entities,(h.Role('rel','T','T',False),),tuple(h.Fact(f'f{i:02d}','C','p','rel',f'o{i}','coobserved') for i in range(n)))
        q=GraphRequest(owner,w.version,'C',('rel',),subjects=('p',),expected_scope_version=w.scope_versions['C'])
        return w,GraphIntent(q,purpose,solver)
    def test_actual_interval_dispatch_and_freeze(self):
        for challenger in ('incremental_partition','hybrid_three'):
            c=StructuralShadowFeedback(self.b,self.m,utility=StructuralUtility('compatibility_interval',2,16384),challenger=challenger)
            for part in ('fit','cal','gate','held'):
                for i in range(2):
                    for n in (7,9):
                        w,g=self.make(f'{part}_private_owner_{i}',n);v=w.version;r=c.observe(w,g,cap=100000)
                        self.assertEqual(r.status,'recorded',r.reason);a=r.receipt
                        self.assertEqual((a.champion_lower,a.champion_upper),(n,n));self.assertEqual((a.challenger_lower,a.challenger_upper),(n,n));self.assertEqual(a.champion_exact,1);self.assertEqual(a.challenger_valid,1)
                        self.assertGreater(a.champion_build,0);self.assertGreater(a.challenger_build,0);self.assertGreater(a.challenger_audit,0)
                        self.assertEqual(r.charged,a.champion_work+a.challenger_work);self.assertLessEqual(r.charged,200000);self.assertEqual(w.version,v);self.assertTrue(c.audit_receipt(a))
                        self.assertNotIn(g.request.owner,str(asdict(a)));self.assertNotIn(v,str(asdict(a)));self.assertNotIn('coobserved',str(asdict(a)))
                self.assertTrue(c.freeze())
            review=c.review();self.assertEqual(review.recommendation,'escrow_cover');self.assertFalse(review.runtime_activation);self.assertEqual(review.gate_counts[:3],(4,4,4))
    def test_exact_max_never_credits_plain_witness(self):
        c=StructuralShadowFeedback(self.b,self.m,utility=StructuralUtility('maximum_compatibility',0),challenger='reference_color')
        w,g=self.make('fit_private_owner_0',7,'maximum_compatibility','independent_certificate')
        r=c.observe(w,g,cap=100000);self.assertEqual(r.status,'recorded',r.reason)
        a=r.receipt;self.assertEqual(a.champion_exact,1);self.assertEqual(a.challenger_exact,0);self.assertIsNone(a.challenger_lower);self.assertEqual(a.challenger_accepted,0)
        v,q=self.make('fit_private_owner_0',9)
        self.assertEqual(c.observe(v,q,cap=100000).reason,'wrong_objective_or_champion')
        with self.assertRaises(ValueError):StructuralUtility('maximum_compatibility',1)
    def test_deferred_no_positive_quality_and_threshold(self):
        c=StructuralShadowFeedback(self.b,self.m,utility=StructuralUtility('compatibility_interval',2),challenger='incremental_partition')
        w,g=self.make('fit_private_owner_0',30)
        r=c.observe(w,g,cap=512);self.assertEqual(r.status,'recorded',r.reason);self.assertEqual(r.receipt.champion_valid,0);self.assertEqual(r.receipt.challenger_accepted,0);self.assertLessEqual(r.charged,1024)
        # Utility unit tests: gap 1 tolerated, but not exact; gap 3 rejected.
        spec=StructuralUtility('compatibility_interval',2,32768,0)
        self.assertEqual(spec.evaluate(4,5,0,100)[:3],(1,0,1));self.assertEqual(spec.evaluate(4,7,0,100)[:3],(1,0,0));self.assertEqual(spec.evaluate(None,None,0,100)[:3],(0,0,0))
        self.assertEqual(StructuralUtility('compatibility_interval',0).evaluate(4,5,0,100)[:3],(1,0,0))
    def test_actual_partial_interval_not_exact(self):
        # A nontrivial compatibility graph from a known actual HKB fixture,
        # scan bounded caps only to exercise a legitimate incomplete interval.
        h=self.h;w=fixture(h);req=GraphRequest('fit_private_owner_0',w.version,'C',('born_in','in_region','likes'),2,subjects=('p',),expected_scope_version=w.scope_versions['C'])
        g=GraphIntent(req,'compatibility_interval','escrow_cover');found=False
        for cap in (256,512,768,1024,1536,2048,3072,4096,8192):
            c=StructuralShadowFeedback(self.b,self.m,utility=StructuralUtility('compatibility_interval',128),challenger='hybrid_three');r=c.observe(w,g,cap=cap)
            if r.receipt and r.receipt.champion_valid and not r.receipt.champion_exact:
                self.assertGreater(r.receipt.champion_upper,r.receipt.champion_lower);self.assertEqual(r.receipt.champion_accepted,1)
                exact=StructuralShadowFeedback(self.b,self.m,utility=StructuralUtility('compatibility_interval',0),challenger='hybrid_three');e=exact.observe(w,g,cap=cap)
                self.assertEqual(e.receipt.champion_valid,1);self.assertEqual(e.receipt.champion_exact,0);self.assertEqual(e.receipt.champion_accepted,0);found=True;break
        self.assertTrue(found)
    def test_tampered_actual_certificate_latches_veto(self):
        from unittest.mock import patch
        c=StructuralShadowFeedback(self.b,self.m,utility=StructuralUtility('compatibility_interval',1),challenger='incremental_partition')
        w,g=self.make('fit_private_owner_0');real=dispatch
        def corrupt(world,intent,**kwargs):
            r=real(world,intent,**kwargs)
            if intent.solver=='escrow_cover' and r.status=='compatibility_interval':
                return replace(r,audit_receipt=replace(r.audit_receipt,upper=r.audit_receipt.upper+1))
            return r
        with patch(StructuralShadowFeedback.__module__+'.dispatch',side_effect=corrupt):
            a=c.observe(w,g,cap=100000)
        self.assertEqual(a.status,'refused');self.assertIsNone(a.receipt);self.assertIn('integrity',c.review().reason)
        self.assertFalse(c.review().eligible_for_review);self.assertEqual(c.recommendation,'escrow_cover')

    def test_replay_wrong_owner_stale_and_tamper(self):
        c=StructuralShadowFeedback(self.b,self.m,utility=StructuralUtility('compatibility_interval',1),challenger='incremental_partition')
        w,g=self.make('fit_private_owner_0');r=c.observe(w,g,cap=32768);a=r.receipt;self.assertIsNotNone(a)
        self.assertEqual(c.observe(w,g,cap=32768).reason,'replayed_request');self.assertFalse(c.audit_receipt(replace(a,challenger_upper=100)))
        self.assertFalse(c.audit_receipt(replace(a,champion_exact=0)));self.assertFalse(c.audit_receipt(replace(a,seal='0'*64)))
        self.assertEqual(c.observe(w,a,cap=32768).reason,'wrong_objective_or_champion')
        result=dispatch(w,g,budget=32768,hkb_binding=self.b);self.assertEqual(c.observe(w,result,cap=32768).reason,'wrong_objective_or_champion')
        bad=replace(result,result=None,independently_certified=True);self.assertEqual(c.observe(w,bad,cap=32768).reason,'wrong_objective_or_champion')
        changed=w.revise(retract=('f00',));self.assertEqual(c.observe(changed,g,cap=32768).reason,'foreign_or_stale_generation')
        v,j=self.make('held_private_owner_0');self.assertEqual(c.observe(v,j,cap=32768).reason,'foreign_owner_or_frozen_split')
        self.assertFalse(c.freeze());self.assertFalse(c.review().eligible_for_review);c.drift_reset(self.m);self.assertFalse(c.audit_receipt(a));self.assertEqual(c.phase,'fit')

if __name__=='__main__':unittest.main()
