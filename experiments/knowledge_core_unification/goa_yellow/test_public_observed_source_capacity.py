"""Public explicit source-label allocation; no HKB truth or native execution."""
import os,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternBudget,PatternVariable
from .observed_distinct_sources import qualify_distinct_sources
from .observed_source_capacity import qualify_source_capacity
from .test_observed_distinct_sources import check as distinct_check
from .test_observed_source_capacity import check as capacity_check
from .benchmark_observed_distinct_sources_random import make
from . import cognitive_menu as menu
from .cognitive_menu import dispatch,ObservedSourceAllocationIntent,ResourceHint
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .extraction import NavigationBatch
from .law_catalog import MAX_WORK
class TestPublicObservedSourceCapacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_parity(self):
        for j,regime in enumerate(('dense_hall','sparse_hall','guaranteed','dense_guaranteed','random','filtered','missing','conflict','strict')):
            for n in (2,5,8):
                w,q=make(self.c,823110+j*100+n,n,regime)
                for obj,methods,fn,check in (('distinct',('augment','augment_free_first'),qualify_distinct_sources,distinct_check),('capacity',('kuhn','kuhn_free_first'),qualify_source_capacity,capacity_check)):
                    for method in methods:
                        i=ObservedSourceAllocationIntent(q,obj,method)
                        for cap in (0,1,128,512,1024,4096,100000):
                            expected=fn(self.b,w,q,budget=cap,method=method)
                            r=dispatch(w,i,budget=cap,hkb_binding=self.b)
                            self.assertEqual(r.result,expected)
                            self.assertEqual(r.charged,expected.work_units)
                            self.assertLessEqual(r.charged,r.effective_budget)
                            self.assertFalse(r.execution_permitted or r.independently_certified)
                            self.assertEqual(r.purpose,'finite_observed_source_label_'+obj)
                            check(w,q,r.result,cap)
                        self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=self.b),fast_dispatch(w,i,budget=100000,hkb_binding=self.b))
    def test_admission_stale_and_caps(self):
        w,q=make(self.c,9281,8,'dense_hall');p=q.pattern;i=ObservedSourceAllocationIntent(q,'capacity','kuhn')
        r=dispatch(w,i,budget=100000,hkb_binding=self.b);self.assertTrue(r.result.capacity_independently_verified)
        self.assertGreater(r.result.shortage,0)
        for obj,mode in (('auto','kuhn'),('capacity','augment'),('distinct','kuhn'),('capacity','subset_dp')):
            with self.assertRaises(ValueError):ObservedSourceAllocationIntent(q,obj,mode)
        class Alias(str):pass
        with self.assertRaises(ValueError):ObservedSourceAllocationIntent(q,Alias('capacity'),'kuhn')
        with self.assertRaises(ValueError):ObservedSourceAllocationIntent(q,'capacity',Alias('kuhn'))
        with self.assertRaises(ValueError):intent_fingerprint(i)
        with self.assertRaises(ValueError):dispatch(w,i,budget=100000,hkb_binding=self.b,navigation=NavigationBatch(p.owner,p.generation,p.context,()))
        self.assertEqual(dispatch(w,i,budget=100000).status,'refused')
        self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=replace(self.b)).status,'refused')
        self.assertEqual(dispatch(w,i,budget=MAX_WORK+1,hkb_binding=self.b).status,'refused')
        x=w.revise(add=(self.c.Fact('later','foreign','x0','r0','x1','foreign2'),))
        self.assertEqual(x.scope_versions[p.context],p.scope_version)
        self.assertEqual(dispatch(x,i,budget=100000,hkb_binding=self.b).status,'refused')
        stale=replace(i,task=replace(q,pattern=replace(p,scope_version='wrong')))
        self.assertEqual(dispatch(w,stale,budget=100000,hkb_binding=self.b).status,'refused')
        malformed=replace(i,task=replace(q,pattern=replace(p,variables=(replace(p.variables[0],subjects=p.variables[0].subjects+('unknown',)),)+p.variables[1:])))
        self.assertEqual(dispatch(w,malformed,budget=100000,hkb_binding=self.b).status,'refused')
        bad_role=replace(i,task=replace(q,pattern=replace(p,atoms=(replace(p.atoms[0],role='unknown'),)+p.atoms[1:])))
        self.assertEqual(dispatch(w,bad_role,budget=100000,hkb_binding=self.b).status,'refused')
        source=replace(i,task=replace(q,pattern=replace(p,atoms=(replace(p.atoms[0],source_group='absent'),)+p.atoms[1:])))
        z=dispatch(w,source,budget=100000,hkb_binding=self.b);self.assertTrue(z.result.qualified);self.assertIsNone(z.result.capacity);self.assertFalse(z.result.capacity_independently_verified)
        limited=replace(i,limits=PatternBudget(max_rows_per_slot=0))
        self.assertFalse(dispatch(w,limited,budget=100000,hkb_binding=self.b).result.qualified)
        hint=ResourceHint(p.owner,p.generation,10,250)
        z=dispatch(w,i,budget=100000,hkb_binding=self.b,resources=hint)
        self.assertLess(z.effective_budget,100000);self.assertEqual(z.result,qualify_source_capacity(self.b,w,q,budget=z.effective_budget,method=i.method))
        with patch.object(menu,'qualify_source_capacity',return_value=replace(r.result,current_pin_verified=False)):
            self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=self.b).status,'refused')
        with patch.object(menu,'qualify_source_capacity',return_value=replace(r.result,capacity_independently_verified=False)):
            self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=self.b).status,'refused')
if __name__=='__main__':unittest.main()
