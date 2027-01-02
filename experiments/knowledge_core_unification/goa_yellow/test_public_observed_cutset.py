"""Public explicit finite conditioned cutset count; no automatic cutset/native."""
import os,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternBudget
from .observed_treewidth import TreewidthBudget
from .observed_cutset import CutsetIntent,CutsetBudget,read_cutset_count
from .test_observed_cutset import raw_condition_oracle
from .test_observed_cutset_groups import group_fixture,raw_groups
from .cognitive_menu import dispatch,ObservedCutsetCountIntent,ResourceHint
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .extraction import NavigationBatch
from .law_catalog import MAX_WORK

class TestPublicCutset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_public_count_conditions_witness_parity(self):
        for j,k in enumerate(('k4','k4_tail','k4_forest','overlap','wheel','two_cutset','k4_two','star6','articulation','self_cross')):
            for regime in ('duplicate_classes','duplicate_filtered'):
                w,p,cutset,order=group_fixture(self.c,823110+j,3,k,regime);truth,slots,conditions=raw_condition_oracle(w,p,cutset,order)
                groups,valid_groups,_,_=raw_groups(w,p,cutset)
                chosen=tuple(dict.fromkeys([x.subjects for x in truth[:2]]+[tuple(v.subjects[-1] for v in p.variables)]))
                for method in ('condition_bucket','condition_stream','condition_grouped'):
                    for obj in ('count','selected','all'):
                        t=CutsetIntent(p,cutset,order,True,chosen if obj=='selected' else (),obj=='all')
                        i=ObservedCutsetCountIntent(t,method)
                        for cap in (0,1,128,4096,16384,1000000):
                            direct=read_cutset_count(self.b,w,t,budget=cap,method=method)
                            r=dispatch(w,i,budget=cap,hkb_binding=self.b)
                            self.assertEqual(r.result,direct);self.assertEqual(r.charged,direct.work_units)
                            self.assertLessEqual(r.charged,r.effective_budget);self.assertFalse(r.execution_permitted or r.independently_certified)
                            self.assertEqual(r.purpose,'finite_observed_cutset_count')
                            if direct.count_independently_verified:
                                self.assertEqual((direct.pattern_count,direct.slots),(len(truth),slots))
                                self.assertTrue(direct.condition_coverage_independently_verified and direct.decomposition_independently_verified)
                                self.assertEqual(direct.conditions_checked,direct.cutset_universe)
                                if method=='condition_grouped':
                                    self.assertTrue(direct.class_membership_independently_verified);self.assertEqual((direct.group_count,direct.residual_computations),(groups,valid_groups))
                            else:self.assertFalse(direct.conditions or direct.current_edges)
                            if direct.condition_output_independently_verified:self.assertEqual(tuple((c.values,c.observed_guard_compatible,c.pattern_count,c.component_counts) for c in direct.conditions),conditions)
                            if direct.expansion_independently_verified:self.assertEqual(direct.expanded_patterns,truth)
                        self.assertEqual(dispatch(w,i,budget=1000000,hkb_binding=self.b),fast_dispatch(w,i,budget=1000000,hkb_binding=self.b))
    def test_explicit_bounds_scope_no_stock_and_source_witness(self):
        w,p,cutset,order=group_fixture(self.c,73301,6,'k4','complete')
        a=tuple(v.subjects[0] for v in p.variables);b=(p.variables[0].subjects[1],)+a[1:]
        task=CutsetIntent(p,cutset,order,True,(a,b))
        i=ObservedCutsetCountIntent(task,'condition_grouped')
        r=dispatch(w,i,budget=1000000,hkb_binding=self.b)
        self.assertTrue(r.result.class_membership_independently_verified and r.result.selection_independently_verified);self.assertEqual(r.result.group_count,1)
        self.assertNotEqual(r.result.selected[0].observed.atom_edge_ids,r.result.selected[1].observed.atom_edge_ids)
        with self.assertRaises(ValueError):ObservedCutsetCountIntent(task,'auto')
        with self.assertRaises(ValueError):ObservedCutsetCountIntent(task,'direct_stream')
        with self.assertRaises(ValueError):intent_fingerprint(i)
        with self.assertRaises(ValueError):dispatch(w,i,budget=1000000,hkb_binding=self.b,navigation=NavigationBatch(p.owner,p.generation,p.context,()))
        self.assertEqual(dispatch(w,i,budget=1000000).status,'refused')
        self.assertEqual(dispatch(w,i,budget=1000000,hkb_binding=replace(self.b)).status,'refused')
        self.assertEqual(dispatch(w,i,budget=MAX_WORK+1,hkb_binding=self.b).status,'refused')
        limited=replace(i,limits=CutsetBudget(max_condition_output=1))
        z=dispatch(w,limited,budget=1000000,hkb_binding=self.b)
        self.assertTrue(z.result.count_independently_verified);self.assertFalse(z.result.condition_output_independently_verified or z.result.conditions)
        limited=replace(i,limits=CutsetBudget(max_groups=0))
        self.assertFalse(dispatch(w,limited,budget=1000000,hkb_binding=self.b).result.count_independently_verified)
        x=w.revise(add=(self.c.Fact('later','foreign','s0-0','r0','s1-0','new-source'),))
        self.assertEqual(x.scope_versions[p.context],p.scope_version)
        self.assertEqual(dispatch(x,i,budget=1000000,hkb_binding=self.b).status,'refused')
        bad=replace(i,task=replace(task,pattern=replace(p,scope_version='wrong')))
        self.assertEqual(dispatch(w,bad,budget=1000000,hkb_binding=self.b).status,'refused')
        hint=ResourceHint(p.owner,p.generation,10,250)
        r=dispatch(w,i,budget=1000000,hkb_binding=self.b,resources=hint)
        self.assertLess(r.effective_budget,1000000);self.assertLessEqual(r.charged,r.effective_budget)
        self.assertEqual(r.result,read_cutset_count(self.b,w,task,budget=r.effective_budget,method=i.method,limits=i.limits))
        x,p2,c2,o2=group_fixture(self.c,77371,4,'k4_tail','duplicate_classes')
        invalid=ObservedCutsetCountIntent(CutsetIntent(p2,('x5',),('x0','x1','x2','x3','x4')),'condition_bucket')
        self.assertEqual(dispatch(x,invalid,budget=1000000,hkb_binding=self.b).status,'refused')
if __name__=='__main__':unittest.main()
