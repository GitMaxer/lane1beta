"""Public explicit finite observed conjunctive read, no stock or truth."""
import os,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternBudget,PatternVariable,PatternAtom,read_observed_patterns
from .test_observed_conjunctive import fixture,raw_oracle
from .cognitive_menu import dispatch,ObservedConjunctiveIntent,ResourceHint
from .fast_menu import dispatch as fast_dispatch
from .extraction import NavigationBatch
from .stock_resource import intent_fingerprint
from .law_catalog import MAX_WORK

class TestPublicObservedConjunctive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_public_parity(self):
        for j,k in enumerate(('path','triangle','square','skew_triangle','skew_square','repeated','self','functional','filtered','missing','conflict')):
            w,p=fixture(self.c,147300+j,8,k)
            for strict in (False,True):
                p=replace(p,strict_singleton=strict);truth,slots=raw_oracle(w,p)
                for method in ('hash','hash_mrv'):
                    i=ObservedConjunctiveIntent(p,method)
                    for cap in (0,1,128,1024,4096,16384,1000000):
                        direct=read_observed_patterns(self.b,w,p,budget=cap,method=method)
                        r=dispatch(w,i,budget=cap,hkb_binding=self.b)
                        self.assertEqual(r.result,direct);self.assertEqual(r.charged,direct.work_units)
                        self.assertLessEqual(r.charged,r.effective_budget);self.assertFalse(r.execution_permitted or r.independently_certified)
                        self.assertEqual(r.purpose,'finite_observed_conjunctive_patterns')
                        if direct.complete_observed_enumeration:self.assertEqual((direct.patterns,direct.slots),(truth,slots))
                        else:self.assertFalse(direct.patterns or direct.current_edges)
                    self.assertEqual(dispatch(w,i,budget=1000000,hkb_binding=self.b),fast_dispatch(w,i,budget=1000000,hkb_binding=self.b))
    def test_explicit_bounds_scope_binding_and_no_stock(self):
        w,p=fixture(self.c,173002,8,'triangle');i=ObservedConjunctiveIntent(p,'hash_mrv')
        class OtherString(str):pass
        for method in ('bitset','bitset_mrv','leapfrog','unknown',OtherString('hash')):
            with self.assertRaises(ValueError):ObservedConjunctiveIntent(p,method)
        with self.assertRaises(ValueError):intent_fingerprint(i)
        with self.assertRaises(ValueError):dispatch(w,i,budget=1000000,hkb_binding=self.b,navigation=NavigationBatch(p.owner,p.generation,p.context,()))
        self.assertEqual(dispatch(w,i,budget=1000000).status,'refused')
        self.assertEqual(dispatch(w,i,budget=1000000,hkb_binding=replace(self.b)).status,'refused')
        self.assertEqual(dispatch(w,i,budget=MAX_WORK+1,hkb_binding=self.b).status,'refused')
        x=w.revise(add=(self.c.Fact('later','foreign','s0-0','r0','s1-0','g-new'),))
        self.assertEqual(x.scope_versions[p.context],p.scope_version)
        self.assertEqual(dispatch(x,i,budget=1000000,hkb_binding=self.b).status,'refused')
        bad=ObservedConjunctiveIntent(replace(p,scope_version='wrong'))
        self.assertEqual(dispatch(w,bad,budget=1000000,hkb_binding=self.b).status,'refused')
        bad=ObservedConjunctiveIntent(replace(p,variables=(replace(p.variables[0],subjects=('unknown',)),)+p.variables[1:]))
        self.assertEqual(dispatch(w,bad,budget=1000000,hkb_binding=self.b).status,'refused')
        bad=ObservedConjunctiveIntent(replace(p,atoms=(replace(p.atoms[0],role='unknown'),)+p.atoms[1:]))
        self.assertEqual(dispatch(w,bad,budget=1000000,hkb_binding=self.b).status,'refused')
        cap=1000000;hint=ResourceHint(p.owner,p.generation,10,250)
        r=dispatch(w,i,budget=cap,hkb_binding=self.b,resources=hint)
        self.assertLess(r.effective_budget,cap);self.assertLessEqual(r.charged,r.effective_budget)
        direct=read_observed_patterns(self.b,w,p,budget=r.effective_budget,method='hash_mrv')
        self.assertEqual(r.result,direct)

if __name__=='__main__':unittest.main()
