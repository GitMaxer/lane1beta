"""Public explicit finite width≤2 typed count; no automatic planning/native."""
import os,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternBudget
from .observed_treewidth import TreewidthIntent,TreewidthBudget,read_treewidth_count
from .test_observed_treewidth import fixture
from .test_observed_conjunctive import raw_oracle
from .cognitive_menu import dispatch,ObservedTreewidthCountIntent,ResourceHint
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .extraction import NavigationBatch
from .law_catalog import MAX_WORK

class TestPublicTreewidth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_public_order_count_parity(self):
        for j,k in enumerate(('path5','star6','articulation','edge_chain','bridge','cycle_tail','repeated_self')):
            for regime in ('dense','filtered'):
                w,p,order=fixture(self.c,823110+j,4,k,regime);truth,slots=raw_oracle(w,p)
                chosen=tuple(dict.fromkeys([x.subjects for x in truth[:2]]+[tuple(v.subjects[-1] for v in p.variables)]))
                for method in ('bucket','stream_hash'):
                    for obj in ('count','selected','all'):
                        t=TreewidthIntent(p,order,method=='bucket',chosen if obj=='selected' else (),obj=='all')
                        i=ObservedTreewidthCountIntent(t,method)
                        for cap in (0,1,128,4096,16384,1000000):
                            direct=read_treewidth_count(self.b,w,t,budget=cap,method=method)
                            r=dispatch(w,i,budget=cap,hkb_binding=self.b)
                            self.assertEqual(r.result,direct);self.assertEqual(r.charged,direct.work_units)
                            self.assertLessEqual(r.charged,r.effective_budget);self.assertFalse(r.execution_permitted or r.independently_certified)
                            self.assertEqual(r.purpose,'finite_observed_width2_count')
                            if direct.count_independently_verified:
                                self.assertEqual((direct.pattern_count,direct.slots),(len(truth),slots))
                                self.assertTrue(direct.decomposition_independently_verified);self.assertLessEqual(direct.width,2)
                            else:self.assertFalse(direct.tables or direct.current_edges)
                            if direct.expansion_independently_verified:self.assertEqual(direct.expanded_patterns,truth)
                        self.assertEqual(dispatch(w,i,budget=1000000,hkb_binding=self.b),fast_dispatch(w,i,budget=1000000,hkb_binding=self.b))
    def test_width_current_binding_and_no_stock_default_planner(self):
        w,p,order=fixture(self.c,73301,8,'star6','complete');task=TreewidthIntent(p,order,True,expand_all=True)
        i=ObservedTreewidthCountIntent(task,limits=TreewidthBudget(pattern=PatternBudget(max_rows=32768,max_patterns=1)))
        r=dispatch(w,i,budget=1000000,hkb_binding=self.b)
        self.assertTrue(r.result.count_independently_verified and r.result.tables_independently_verified)
        self.assertEqual(r.result.pattern_count,8**6);self.assertFalse(r.result.expansion_independently_verified)
        with self.assertRaises(ValueError):ObservedTreewidthCountIntent(task,'auto')
        with self.assertRaises(ValueError):ObservedTreewidthCountIntent(task,'stream_hash')
        with self.assertRaises(ValueError):intent_fingerprint(i)
        with self.assertRaises(ValueError):dispatch(w,i,budget=1000000,hkb_binding=self.b,navigation=NavigationBatch(p.owner,p.generation,p.context,()))
        self.assertEqual(dispatch(w,i,budget=1000000).status,'refused')
        self.assertEqual(dispatch(w,i,budget=1000000,hkb_binding=replace(self.b)).status,'refused')
        self.assertEqual(dispatch(w,i,budget=MAX_WORK+1,hkb_binding=self.b).status,'refused')
        wrong=replace(i,task=replace(task,elimination_order=('x0',)+tuple(x for x in order if x!='x0')))
        self.assertEqual(dispatch(w,wrong,budget=1000000,hkb_binding=self.b).status,'refused')
        x=w.revise(add=(self.c.Fact('later','foreign','s0-0','r0','s1-0','new-source'),))
        self.assertEqual(x.scope_versions[p.context],p.scope_version)
        self.assertEqual(dispatch(x,i,budget=1000000,hkb_binding=self.b).status,'refused')
        bad=replace(i,task=replace(task,pattern=replace(p,scope_version='wrong')))
        self.assertEqual(dispatch(w,bad,budget=1000000,hkb_binding=self.b).status,'refused')
        r=dispatch(w,i,budget=1000000,hkb_binding=self.b,resources=ResourceHint(p.owner,p.generation,10,250))
        self.assertLess(r.effective_budget,1000000);self.assertLessEqual(r.charged,r.effective_budget)
        self.assertEqual(r.result,read_treewidth_count(self.b,w,task,budget=r.effective_budget,method=i.method,limits=i.limits))
if __name__=='__main__':unittest.main()
