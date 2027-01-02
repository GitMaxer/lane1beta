import os,unittest
from dataclasses import replace
try:
    from .clarification_depth_sequence import *
    from .navigation_clarification import clarify_navigation
    from .test_navigation_clarification import fixture,oracle,verify_tree
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
except ImportError:
    from clarification_depth_sequence import *
    from experiments.knowledge_core_unification.goa_yellow.navigation_clarification import clarify_navigation
    from experiments.knowledge_core_unification.goa_yellow.test_navigation_clarification import fixture,oracle,verify_tree
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class DepthSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def run_case(self,kind='trap',n=8):return fixture(self.h,353101,n,kind)
    def test_exact_depth_escalation_actual_current_tree_and_savings(self):
        w,i,n,menu=self.run_case();offers=(DepthOffer(1,'bounded_exact',100000),DepthOffer(2,'bounded_exact',100000),DepthOffer(3,'bounded_exact',100000))
        r=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=offers,total_work_units=300000)
        self.assertEqual(r.status,'qualified_sequence',r.reason);self.assertEqual(len(r.stages),3);self.assertTrue(all(x.qualified for x in r.stages));self.assertFalse(r.identity_verified or r.execution_permitted or r.write_permitted)
        self.assertFalse(r.stages[0].reused_menu);self.assertTrue(r.stages[1].reused_menu and r.stages[2].reused_menu);self.assertTrue(r.stages[1].reused_navigation)
        self.assertEqual(r.stages[1].navigation_work,0);self.assertEqual(r.stages[1].menu_work,0);self.assertGreater(r.stages[1].independent_replay_work,0)
        cold=0
        for x in r.stages:
            y=clarify_navigation(self.b,w,i,n,menu=menu,total_work_units=100000,method=x.method,limits=ClarificationBudget(max_depth=x.depth));self.assertTrue(y.final_current_pin_verified,y.reason);cold+=y.work_units
            self.assertEqual(x.tree,y.tree);self.assertEqual(x.conditional_worst_remaining,oracle(w,menu,x.tree.candidates,x.depth));self.assertEqual(x.conditional_worst_remaining,verify_tree(w,menu,x.tree))
        self.assertLess(r.work_units,cold);self.assertEqual(r.work_units,sum(x.work for x in r.stages))
    def test_low_cap_deferral_preserves_earlier_qualified_tree(self):
        w,i,n,menu=self.run_case('mixed');r=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=(DepthOffer(1,'greedy',100000),DepthOffer(3,'bounded_exact',16)),total_work_units=100016)
        self.assertTrue(r.stages[0].qualified);self.assertFalse(r.stages[1].qualified);self.assertIsNone(r.stages[1].tree);self.assertEqual(r.best_stage,0)
    def test_incomplete_first_navigation_then_retry(self):
        w,i,n,menu=self.run_case('balanced',6);r=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=(DepthOffer(1,'greedy',128),DepthOffer(2,'bounded_exact',100000)),total_work_units=100128)
        self.assertFalse(r.stages[0].qualified);self.assertTrue(r.stages[1].qualified,r.stages[1].reason);self.assertFalse(r.stages[1].reused_menu)
    def test_wildcards_and_unanswered_no_identity(self):
        w,i,n,menu=self.run_case('source_conflict');r=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=(DepthOffer(1,'greedy',100000),DepthOffer(3,'bounded_exact',100000)),total_work_units=200000)
        self.assertTrue(r.final_current_pin_verified);self.assertTrue(any(p.unresolved_subjects for p in r.partitions))
        def visit(t):
            self.assertEqual(t.abstain_candidates,t.candidates);self.assertFalse(t.identity_verified)
            for _,x in t.observed_children:visit(x)
        for s in r.stages:
            if s.qualified:visit(s.tree)
    def test_stale_menu_batch_and_external_receipt_refused(self):
        w,i,n,menu=self.run_case();offers=(DepthOffer(1,'greedy',100000),)
        r=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=offers,total_work_units=100000);self.assertTrue(r.final_current_pin_verified)
        with self.assertRaises((ValueError,TypeError)):clarify_depth_sequence(self.b,w,i,r,menu=menu,offers=offers,total_work_units=100000)
        with self.assertRaises(TypeError):clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=offers,total_work_units=100000,prior=r)
        bad=replace(menu[0],scope_version='stale');r=clarify_depth_sequence(self.b,w,i,n,menu=(bad,*menu[1:]),offers=offers,total_work_units=100000);self.assertEqual(r.status,'refused');self.assertFalse(r.final_current_pin_verified)
        r=clarify_depth_sequence(self.b,w,i,replace(n,generation='foreign'),menu=menu,offers=offers,total_work_units=100000);self.assertEqual(r.status,'refused')
    def test_tampered_menu_or_later_tree_refused(self):
        from unittest.mock import patch
        import sys
        mod=sys.modules[clarify_depth_sequence.__module__];w,i,n,menu=self.run_case('balanced',6)
        real=mod._menu_views
        def corrupt(*a,**kw):
            parts,pins=real(*a,**kw);p=parts[0];o=p.observations[0]
            return (replace(p,observations=(replace(o,values=('invented',)),*p.observations[1:])),*parts[1:]),pins
        offers=(DepthOffer(1,'greedy',100000),DepthOffer(3,'bounded_exact',100000))
        with patch.object(mod,'_menu_views',side_effect=corrupt):r=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=offers,total_work_units=200000)
        self.assertEqual(r.status,'refused');self.assertFalse(r.final_current_pin_verified);self.assertIsNone(r.best_stage);self.assertFalse(r.partitions)
        real_v=mod._verify_conditional_tree;calls=[0]
        def later(*a,**kw):
            calls[0]+=1
            if calls[0]==2:raise mod._Invalid('test_tampered_later_tree')
            return real_v(*a,**kw)
        with patch.object(mod,'_verify_conditional_tree',side_effect=later):r=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=offers,total_work_units=200000)
        self.assertEqual(r.status,'refused');self.assertTrue(all(not s.qualified and s.tree is None for s in r.stages));self.assertIsNone(r.best_stage)

    def test_hard_caps_and_independent_actual_replay_each(self):
        w,i,n,menu=self.run_case('random',6)
        for cap in (0,16,128,1024,8192,16384,32768,100000):
            r=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=(DepthOffer(1,'greedy',cap//2),DepthOffer(3,'bounded_exact',cap)),total_work_units=cap)
            self.assertLessEqual(r.work_units,cap)
            for s in r.stages:
                self.assertEqual(s.work,s.navigation_work+s.menu_work+s.search_work+s.independent_replay_work+s.identity_work)
                if s.qualified:self.assertGreater(s.independent_replay_work,0);self.assertEqual(s.conditional_worst_remaining,verify_tree(w,menu,s.tree))
                else:self.assertIsNone(s.tree)

if __name__=='__main__':unittest.main()
