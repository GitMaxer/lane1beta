import os,unittest
from dataclasses import replace,asdict
try:
    from .shadow_feedback import *
    from .benchmark_proofs_hkb import load_core
    from .benchmark_recursive_reasoning import fixture,oracle,S
    from .hkb_direct import bind_hkb_read
    from .cognitive_menu import RelationIntent
except ImportError:
    from shadow_feedback import *
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import fixture,oracle,S
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import RelationIntent
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class ShadowFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def setUp(self):
        self.manifest={f'{part}_private_owner_{i}':part for part in SPLITS for i in range(2)}
        self.c=ShadowFeedback(self.b,self.manifest,challenger='regular_right',min_per_group=2,min_group_pairs=2)
    def make(self,owner,n=7,direction='right',seed=True):
        w,q,laws=fixture(self.h,n,[(i,i+1) for i in range(n-1)],direction=direction,seed=seed)
        pin,_=caller_catalog_pin(self.b,w,laws,owner=owner,context=S)
        return w,RecursiveIntent(pin,laws,q,CHAMPION)
    def test_actual_public_receipts_and_freeze(self):
        receipts=[]
        for part in SPLITS:
            self.assertEqual(self.c.phase,part)
            for i in range(2):
                owner=f'{part}_private_owner_{i}'
                for n in (7,9):
                    w,intent=self.make(owner,n);version=w.version
                    a=self.c.observe(w,intent,cap=32768)
                    self.assertEqual(a.status,'recorded',a.reason);r=a.receipt;receipts.append(r)
                    self.assertEqual(r.champion_certified,1);self.assertEqual(r.challenger_certified,1);self.assertLessEqual(a.charged,65536)
                    self.assertEqual(a.charged,r.champion_work+r.challenger_work);self.assertEqual(w.version,version)
                    self.assertTrue(self.c.audit_receipt(r));self.assertNotIn(owner,str(asdict(r)));self.assertNotIn(version,str(asdict(r)));self.assertNotIn(intent.query.subject,str(asdict(r)))
                    self.assertFalse(a.execution_permitted or a.write_permitted)
            self.assertTrue(self.c.freeze());self.assertEqual(len(self.c.frozen(part)),4)
        r=self.c.review();self.assertEqual(r.recommendation,CHAMPION);self.assertFalse(r.runtime_activation)
        self.assertEqual(r.gate_counts,(4,4,4));self.assertEqual(r.held_counts,(4,4,4))
        self.assertEqual(len({x.group for x in receipts}),8)
        self.assertFalse(r.eligible_for_review);self.assertIn('subgroup_regression',r.reason)
    def test_positive_review_readiness_not_activation(self):
        try:from .benchmark_regular_recursive import scaling
        except ImportError:from experiments.knowledge_core_unification.goa_yellow.benchmark_regular_recursive import scaling
        # Deliberately tiny deterministic contract fixture, not evidence that
        # any learned policy transfers. Exact same eligible right grammar.
        for part in SPLITS:
            for i in range(2):
                for n in (12,18):
                    w,q,laws=scaling(self.h,n,'branch',3)
                    pin,_=caller_catalog_pin(self.b,w,laws,owner=f'{part}_private_owner_{i}',context=S)
                    a=self.c.observe(w,RecursiveIntent(pin,laws,q,CHAMPION),cap=32768)
                    self.assertEqual(a.status,'recorded',a.reason)
                    self.assertGreater(a.receipt.challenger_quality_utility,a.receipt.champion_quality_utility)
            self.assertTrue(self.c.freeze())
        r=self.c.review();self.assertTrue(r.eligible_for_review);self.assertFalse(r.runtime_activation);self.assertEqual(r.recommendation,CHAMPION)

    def test_wrong_owner_objective_and_replay(self):
        w,i=self.make('fit_private_owner_0');a=self.c.observe(w,i,cap=32768)
        self.assertEqual(a.status,'recorded');self.assertEqual(self.c.observe(w,i,cap=32768).reason,'replayed_request')
        self.assertEqual(self.c.observe(w,a.receipt,cap=32768).reason,'wrong_objective_or_champion')
        self.assertFalse(self.c.audit_receipt(replace(a.receipt,challenger_certified=0)))
        self.assertFalse(self.c.audit_receipt(replace(a.receipt,seal='0'*64)))
        self.assertFalse(self.c.audit_receipt(replace(a.receipt,challenger_dispatch=0)))
        self.assertFalse(self.c.audit_receipt(replace(a.receipt,split='held')))
        v,j=self.make('held_private_owner_0')
        self.assertEqual(self.c.observe(v,j,cap=32768).reason,'foreign_owner_or_frozen_split')
        self.assertEqual(self.c.observe(w,replace(i,operator='delta'),cap=32768).reason,'wrong_objective_or_champion')
        self.assertEqual(self.c.observe(w,RelationIntent(i.pin.owner,i.pin.generation,S,i.query),cap=32768).reason,'wrong_objective_or_champion')
        self.assertFalse(self.c.freeze());self.assertFalse(self.c.review().eligible_for_review)
    def test_current_generation_catalog_and_grammar(self):
        w,i=self.make('fit_private_owner_0');changed=w.revise(retract=('f0',))
        self.assertEqual(self.c.observe(changed,i,cap=32768).reason,'foreign_or_stale_generation')
        self.assertIn('foreign_catalog_pin',self.c.observe(w,replace(i,pin=replace(i.pin,catalog_digest='x')),cap=32768).reason)
        v,j=self.make('fit_private_owner_0',direction='left')
        self.assertIn('not_eligible',self.c.observe(v,j,cap=32768).reason)
        self.assertFalse(self.c.freeze())
    def test_low_cap_never_credits_uncertified(self):
        w,i=self.make('fit_private_owner_0',n=35)
        found=False
        for cap in (0,128,192,256,512,1024,2048,4096):
            a=self.c.observe(w,i,cap=cap);self.assertLessEqual(a.charged,cap*2)
            if a.receipt:
                self.assertEqual(a.receipt.challenger_certified,0);self.assertEqual(a.receipt.champion_certified,0);found=True;break
        self.assertTrue(found)
        self.assertFalse(self.c.review().eligible_for_review)
    def test_drift_reset_invalidates_receipt_and_splits(self):
        w,i=self.make('fit_private_owner_0');r=self.c.observe(w,i,cap=32768).receipt
        self.assertTrue(self.c.audit_receipt(r));self.c.drift_reset(self.manifest)
        self.assertFalse(self.c.audit_receipt(r));self.assertEqual(self.c.phase,'fit');self.assertFalse(self.c.review().eligible_for_review)
        v=self.c.observe(w,i,cap=32768);self.assertEqual(v.status,'recorded');self.assertNotEqual(v.receipt.group,r.group);self.assertNotEqual(v.receipt.epoch,r.epoch)
    def test_no_external_result_ingestion(self):
        w,i=self.make('fit_private_owner_0');r=dispatch(w,i,budget=32768,hkb_binding=self.b)
        self.assertEqual(self.c.observe(w,r,cap=32768).reason,'wrong_objective_or_champion')
        self.assertFalse(self.c.audit_receipt(r));self.assertFalse(self.c.freeze())

if __name__=='__main__':unittest.main()
