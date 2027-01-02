import os,unittest
from dataclasses import replace
try:
    from .samecall_logical_reuse import *
    from .test_logical_orchestration import LogicalTests
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin
    from .benchmark_recursive_portfolio import mk,sem
except ImportError:
    from samecall_logical_reuse import *
    from test_logical_orchestration import LogicalTests
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
    from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_portfolio import mk,sem

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class SamecallReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read);cls.fixture=LogicalTests();cls.fixture.h=cls.h;cls.fixture.b=cls.b
    def test_exact_acyclic_observed_union_and_diagnostics(self):
        for k in ('direct','flat_union','flat','nested','unknown','nested_unknown','conflict','nested_conflict','derived_conflict','guard_missing'):
            w,t=self.fixture.make(k);a=orchestrate(self.b,w,t,budget=100000);b=orchestrate_reused(self.b,w,t,budget=100000)
            self.assertTrue(b.primary_qualified,(k,b.reason));self.assertEqual((a.status,a.values,a.operator),(b.status,b.values,b.operator))
            c=orchestrate_reused(self.b,w,replace(t,diagnostics='both'),budget=100000);self.assertEqual(b.primary,c.primary);self.assertEqual(b.values,c.values)
            self.assertLessEqual(c.work,100000);self.assertFalse(c.execution_permitted or c.write_permitted)
    def test_recursive_specialist_and_generic_current_verifier(self):
        for family in ('narrow_left','narrow_right','left_regular','right_regular','both_regular','mixed_general'):
            w,q,laws=mk(self.h,family,13,323111);pin,_=caller_catalog_pin(self.b,w,laws,owner='owner',context='scope');t=LogicalTask(pin,laws,q)
            a=orchestrate(self.b,w,t,budget=100000);b=orchestrate_reused(self.b,w,t,budget=100000)
            self.assertTrue(b.primary_qualified,(family,b.reason));self.assertEqual((a.status,a.values,a.primary.operator),(b.status,b.values,b.primary.operator));self.assertGreater(b.primary.verification_work,0)
            # Independently verified selection/SCC parity despite private reused
            # producer admission and different accounting/certificate digests.
            self.assertEqual(a.primary.admission.selected_laws,b.primary.admission.selected_laws);self.assertEqual(a.primary.admission.recursive_roles,b.primary.admission.recursive_roles)
    def test_unrelated_cyclic_background_no_new_truth(self):
        w,t=self.fixture.make('flat_union');h=self.h
        roles=(*w.roles,h.Role('bgA','T','T',False),h.Role('bgB','T','T',False));laws=(*t.laws,h.Law('bg1',('bgB',),'bgA',fit_versions=(('scope','stale'),)),h.Law('bg2',('bgA',),'bgB'))
        v=h.Map(dict(w.entities),roles,w.facts);pin,_=caller_catalog_pin(self.b,v,laws,owner='owner',context='scope')
        r=orchestrate_reused(self.b,v,replace(t,pin=pin,laws=laws),budget=100000);self.assertTrue(r.primary_qualified,r.reason);self.assertEqual(r.operator,'flat');self.assertEqual(r.values,(('c','conditional'),('d','observed')))
    def test_stale_omission_foreign_and_no_external_receipt(self):
        w,t=self.fixture.make('stale');a=orchestrate_reused(self.b,w,replace(t,diagnostics='both'),budget=100000);self.assertFalse(a.primary_qualified);self.assertIsNone(a.diagnostic)
        w,t=self.fixture.make('flat_union')
        for bad in (replace(t,laws=()),replace(t,pin=replace(t.pin,catalog_digest='a'*64))):
            r=orchestrate_reused(self.b,w,bad,budget=100000);self.assertFalse(r.primary_qualified);self.assertIsNone(r.primary)
        a=orchestrate_reused(self.b,w,t,budget=100000);self.assertTrue(a.primary_qualified)
        with self.assertRaises((ValueError,TypeError)):orchestrate_reused(self.b,w,a,budget=100000)
        with self.assertRaises(TypeError):orchestrate_reused(self.b,w,t,budget=100000,certificate=a.primary)
        changed=w.revise(retract=('f0',));self.assertFalse(orchestrate_reused(self.b,changed,t,budget=100000).primary_qualified)
    def test_independent_verifier_rejects_omitted_reused_endpoint(self):
        for family in ('narrow_right','right_regular','left_regular','mixed_general'):
            w,q,laws=mk(self.h,family,13,323111);pin,_=caller_catalog_pin(self.b,w,laws,owner='owner',context='scope');t=LogicalTask(pin,laws,q)
            r=orchestrate_reused(self.b,w,t,budget=100000);self.assertTrue(r.primary_qualified);p=r.primary;x=p.result
            self.assertTrue(x.values)
            check={'narrow':verify_linear,'right_regular':verify_regular,'left_global':verify_left_regular,'generic':verify_recursive}[p.operator]
            kw={'pin':pin,'query':q,'budget':RecursiveBudget()}
            if p.operator=='generic':kw['completeness_mode']='closure'
            self.assertTrue(check(self.b,w,laws,x,**kw).ok)
            self.assertFalse(check(self.b,w,laws,replace(x,values=x.values[:-1]),**kw).ok)
    def test_tiny_caps_no_partial_value(self):
        w,q,laws=mk(self.h,'mixed_general',13,323111);pin,_=caller_catalog_pin(self.b,w,laws,owner='owner',context='scope');t=LogicalTask(pin,laws,q)
        for cap in (0,1,16,128,512,1024,32768):
            r=orchestrate_reused(self.b,w,t,budget=cap);self.assertLessEqual(r.work,cap)
            if not r.primary_qualified:self.assertEqual(r.values,());self.assertIsNone(r.primary)

if __name__=='__main__':unittest.main()
