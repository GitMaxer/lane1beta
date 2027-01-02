"""Public explicit source-label allocation stability, not joint feasibility."""
import os,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternBudget
from .observed_source_stability import qualify_source_stability
from .test_observed_source_stability import raw_stability,check
from .benchmark_observed_distinct_sources_random import make
from .benchmark_observed_source_stability import rich
from . import cognitive_menu as menu
from .cognitive_menu import dispatch,ObservedSourceAllocationIntent,ResourceHint
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
from .extraction import NavigationBatch
from .law_catalog import MAX_WORK
class TestPublicObservedSourceStability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_explicit_public_parity(self):
        for j,regime in enumerate(('dense_hall','sparse_hall','guaranteed','dense_guaranteed','random','filtered','missing','conflict','strict','rich_classes','rich_heterogeneous')):
            for n in (2,5,8):
                w,q=rich(self.c,823110+j*100+n,n,regime,32) if regime.startswith('rich_') else make(self.c,823110+j*100+n,n,regime)
                truth=raw_stability(w,q,True);i=ObservedSourceAllocationIntent(q,'stability','alternating')
                for cap in (0,1,128,512,1024,4096,32768,100000):
                    expected=qualify_source_stability(self.b,w,q,budget=cap)
                    r=dispatch(w,i,budget=cap,hkb_binding=self.b)
                    self.assertEqual(r.result,expected)
                    self.assertEqual(r.charged,expected.work_units)
                    self.assertLessEqual(r.charged,r.effective_budget)
                    self.assertFalse(r.execution_permitted or r.independently_certified)
                    self.assertEqual(r.purpose,'finite_observed_source_label_stability')
                    check(w,q,r.result,cap,truth)
                self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=self.b),fast_dispatch(w,i,budget=100000,hkb_binding=self.b))
    def test_admission_stale_caps_and_no_joint_claim(self):
        w,q=make(self.c,9281,8,'dense_hall');p=q.pattern;i=ObservedSourceAllocationIntent(q,'stability','alternating')
        r=dispatch(w,i,budget=100000,hkb_binding=self.b);self.assertTrue(r.result.stability_independently_verified)
        self.assertGreater(r.result.allocation.shortage,0);self.assertFalse(r.result.jointly_feasible_allowed_edges)
        for obj,mode in (('auto','alternating'),('stability','forced'),('stability','forced_classes'),('capacity','alternating')):
            with self.assertRaises(ValueError):ObservedSourceAllocationIntent(q,obj,mode)
        class Alias(str):pass
        with self.assertRaises(ValueError):ObservedSourceAllocationIntent(q,Alias('stability'),'alternating')
        with self.assertRaises(ValueError):ObservedSourceAllocationIntent(q,'stability',Alias('alternating'))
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
        bad_role=replace(i,task=replace(q,pattern=replace(p,atoms=(replace(p.atoms[0],role='unknown'),)+p.atoms[1:])))
        self.assertEqual(dispatch(w,bad_role,budget=100000,hkb_binding=self.b).status,'refused')
        source=replace(i,task=replace(q,pattern=replace(p,atoms=(replace(p.atoms[0],source_group='absent'),)+p.atoms[1:])))
        z=dispatch(w,source,budget=100000,hkb_binding=self.b);self.assertTrue(z.result.qualified);self.assertIsNone(z.result.allocation.capacity);self.assertFalse(z.result.stability_independently_verified)
        limited=replace(i,limits=PatternBudget(max_rows_per_slot=0))
        self.assertFalse(dispatch(w,limited,budget=100000,hkb_binding=self.b).result.qualified)
        hint=ResourceHint(p.owner,p.generation,10,250)
        z=dispatch(w,i,budget=100000,hkb_binding=self.b,resources=hint)
        self.assertLess(z.effective_budget,100000);self.assertEqual(z.result,qualify_source_stability(self.b,w,q,budget=z.effective_budget))
        for bad in (replace(r.result,current_pin_verified=False),replace(r.result,stability_independently_verified=False),replace(r.result,jointly_feasible_allowed_edges=True),replace(r.result,occurrences=r.result.occurrences[:-1])):
            with patch.object(menu,'qualify_source_stability',return_value=bad):
                self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=self.b).status,'refused')
if __name__=='__main__':unittest.main()
