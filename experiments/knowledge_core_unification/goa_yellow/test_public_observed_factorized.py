"""Public explicit count/block/selected/all current HKB finite objectives."""
import os,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternBudget
from .observed_factorized import FactorizedIntent,FactorizedBudget,read_factorized_patterns
from .test_observed_factorized import fanout_fixture,factor_truth
from .test_observed_conjunctive import raw_oracle
from .cognitive_menu import dispatch,ObservedFactorizedIntent,ResourceHint
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .extraction import NavigationBatch
from .law_catalog import MAX_WORK

class TestPublicFactorized(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_public_objective_parity(self):
        for j,k in enumerate(('triangle','triangle_filtered','triangle_sparse','square','square_separator_sparse','path3','path4')):
            w,p=fanout_fixture(self.c,851310+j,6,k)
            sep=('x1',) if k=='path3' else ('x1','x2') if k=='path4' else ('x0','x1') if len(p.variables)==3 else ('x0','x2')
            for strict in (False,True):
                p=replace(p,strict_singleton=strict);truth,slots=raw_oracle(w,p)
                chosen=tuple(dict.fromkeys([x.subjects for x in truth[:2]]+[tuple(v.subjects[-1] for v in p.variables)]))
                for obj in ('count','blocks_selected','blocks_all'):
                    task=FactorizedIntent(p,sep,obj!='count',chosen if obj=='blocks_selected' else (),obj=='blocks_all')
                    methods=(('separator','full_cartesian'),('separator_adaptive','support_keys'),('enumerate','support_keys'))
                    if obj=='count':methods+=(('enumerate_independent','full_cartesian'),)
                    for method,qualification in methods:
                        i=ObservedFactorizedIntent(task,method,qualification)
                        for cap in (0,1,128,4096,16384,1000000):
                            direct=read_factorized_patterns(self.b,w,task,budget=cap,method=method,qualification=qualification)
                            r=dispatch(w,i,budget=cap,hkb_binding=self.b)
                            self.assertEqual(r.result,direct);self.assertEqual(r.charged,direct.work_units)
                            self.assertLessEqual(r.charged,r.effective_budget);self.assertFalse(r.execution_permitted or r.independently_certified)
                            self.assertEqual(r.purpose,'finite_observed_factorized_count')
                            if direct.count_independently_verified:self.assertEqual((direct.pattern_count,direct.slots),(len(truth),slots))
                            else:self.assertFalse(direct.blocks or direct.current_edges)
                            if direct.blocks_independently_verified:self.assertEqual(direct.blocks,factor_truth(p,sep,truth))
                            if direct.expansion_independently_verified:self.assertEqual(direct.expanded_patterns,truth)
                        self.assertEqual(dispatch(w,i,budget=1000000,hkb_binding=self.b),fast_dispatch(w,i,budget=1000000,hkb_binding=self.b))
    def test_bounds_current_binding_no_native_and_count_survives_expansion(self):
        w,p=fanout_fixture(self.c,187331,8,'square');task=FactorizedIntent(p,('x0','x2'),True,expand_all=True)
        limits=FactorizedBudget(pattern=PatternBudget(max_rows=32768,max_patterns=1))
        i=ObservedFactorizedIntent(task,'separator_adaptive','support_keys',limits)
        r=dispatch(w,i,budget=1000000,hkb_binding=self.b)
        self.assertTrue(r.result.count_independently_verified and r.result.blocks_independently_verified)
        self.assertFalse(r.result.expansion_independently_verified or r.result.expanded_patterns)
        limited=replace(i,limits=replace(limits,max_count=1))
        self.assertFalse(dispatch(w,limited,budget=1000000,hkb_binding=self.b).result.count_independently_verified)
        with self.assertRaises(ValueError):ObservedFactorizedIntent(task,'enumerate_independent')
        with self.assertRaises(ValueError):ObservedFactorizedIntent(replace(task,include_blocks=False,expand_all=False),'enumerate_independent','support_keys')
        with self.assertRaises(ValueError):intent_fingerprint(i)
        with self.assertRaises(ValueError):dispatch(w,i,budget=1000000,hkb_binding=self.b,navigation=NavigationBatch(p.owner,p.generation,p.context,()))
        self.assertEqual(dispatch(w,i,budget=1000000).status,'refused')
        self.assertEqual(dispatch(w,i,budget=1000000,hkb_binding=replace(self.b)).status,'refused')
        self.assertEqual(dispatch(w,i,budget=MAX_WORK+1,hkb_binding=self.b).status,'refused')
        x=w.revise(add=(self.c.Fact('later','foreign','s0-0','r0','s1-0','new-source'),))
        self.assertEqual(x.scope_versions[p.context],p.scope_version)
        self.assertEqual(dispatch(x,i,budget=1000000,hkb_binding=self.b).status,'refused')
        bad=replace(i,task=replace(task,pattern=replace(p,scope_version='wrong')))
        self.assertEqual(dispatch(w,bad,budget=1000000,hkb_binding=self.b).status,'refused')
        hint=ResourceHint(p.owner,p.generation,10,250)
        r=dispatch(w,i,budget=1000000,hkb_binding=self.b,resources=hint)
        self.assertLess(r.effective_budget,1000000);self.assertLessEqual(r.charged,r.effective_budget)
        direct=read_factorized_patterns(self.b,w,task,budget=r.effective_budget,method=i.method,qualification=i.qualification,limits=i.limits)
        self.assertEqual(r.result,direct)

if __name__=='__main__':unittest.main()
