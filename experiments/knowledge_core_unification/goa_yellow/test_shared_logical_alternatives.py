import os,unittest
from dataclasses import replace
try:
    from .shared_logical_alternatives import *
    from .test_logical_alternatives import LogicalAlternativesTests
    from .logical_alternatives import read_logical_alternatives
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin
    from .extraction import GraphRequest,NavigationSeed
except ImportError:
    from shared_logical_alternatives import *
    from test_logical_alternatives import LogicalAlternativesTests
    from logical_alternatives import read_logical_alternatives
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
    from experiments.knowledge_core_unification.goa_yellow.extraction import GraphRequest,NavigationSeed

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class SharedLogicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read);cls.fixture=LogicalAlternativesTests();cls.fixture.h=cls.h;cls.fixture.b=cls.b
    def test_exact_parity_all_intents_and_distinct_proofs(self):
        for k in ('same','flat_same','flat_distinct','nested','recursive','recursive_unknown','conflict','unknown'):
            w,t,n=self.fixture.make(k);a=read_logical_alternatives(self.b,w,t,n,budget=100000,policy='sequential')
            for pol in SHARED_POLICIES:
                b=read_shared_logical_alternatives(self.b,w,t,n,budget=100000,policy=pol)
                self.assertEqual((a.status,a.invariant_conditional_values,a.every_candidate_qualified),(b.status,b.invariant_conditional_values,b.every_candidate_qualified),(k,b.reason));self.assertGreater(b.declaration_work,0)
                self.assertEqual(tuple((x.subject,x.values,x.status,x.head_observations) for x in a.alternatives),tuple((x.subject,x.values,x.status,x.head_observations) for x in b.alternatives))
                self.assertEqual(len({id(x.logical_read.primary) for x in b.alternatives}),len(b.alternatives))
                self.assertTrue(all(x.logical_read.admission_work==0 for x in b.alternatives));self.assertFalse(b.identity_verified or b.write_permitted or b.execution_permitted)
    def test_observed_only_catalog_competitors_not_evaluated(self):
        w,t,n=self.fixture.make('flat_same');t=replace(t,intent='observed_fact_only')
        r=read_shared_logical_alternatives(self.b,w,t,n,budget=100000)
        self.assertEqual(r.status,'ambiguous_or_unresolved');self.assertEqual(r.invariant_conditional_values,())
        self.assertTrue(all(x.logical_read.primary.competing_law_keys and not x.logical_read.primary.laws_evaluated for x in r.alternatives))
    def test_incomplete_or_foreign_batch_and_forged_catalog(self):
        w,t,n=self.fixture.make('flat_same');a=read_shared_logical_alternatives(self.b,w,t,n,budget=100000);self.assertTrue(a.every_candidate_qualified)
        r=read_shared_logical_alternatives(self.b,w,replace(t,navigation=replace(t.navigation,max_seeds=1)),n,budget=100000);self.assertFalse(r.selected_batch_complete);self.assertEqual(r.declaration_work,0);self.assertFalse(r.invariant_conditional_values)
        r=read_shared_logical_alternatives(self.b,w,replace(t,laws=()),n,budget=100000);self.assertFalse(r.every_candidate_qualified);self.assertTrue(all(x.logical_read is None and not x.values for x in r.alternatives))
        with self.assertRaises((ValueError,TypeError)):read_shared_logical_alternatives(self.b,w,t,a.navigation,budget=100000)
        with self.assertRaises(TypeError):read_shared_logical_alternatives(self.b,w,t,n,budget=100000,declaration=a)
        changed=w.revise(retract=('f0',));r=read_shared_logical_alternatives(self.b,changed,t,n,budget=100000);self.assertEqual(r.status,'refused')
    def test_pool_cap_and_shared_declaration_savings(self):
        w,t,n=self.fixture.make('flat_same');h=self.h
        roles=(*w.roles,h.Role('bgLeaf','T','T',False),*(h.Role(f'bg{i}','T','T',False) for i in range(48)))
        laws=(*t.laws,*(h.Law(f'noise{i}',('bgLeaf',),f'bg{i}') for i in range(48)))
        w=h.Map(dict(w.entities),roles,w.facts);pin,_=caller_catalog_pin(self.b,w,laws,owner='owner',context='C');q=replace(t.navigation.request,generation=w.version,expected_scope_version=w.scope_versions['C']);t=replace(t,pin=pin,laws=laws,navigation=replace(t.navigation,request=q));n=replace(n,generation=w.version)
        a=read_logical_alternatives(self.b,w,t,n,budget=100000,policy='sequential');b=read_shared_logical_alternatives(self.b,w,t,n,budget=100000)
        self.assertEqual(a.invariant_conditional_values,b.invariant_conditional_values);self.assertLess(b.work,a.work)
        for cap in (0,128,1024,4096,8192,16384):
            r=read_shared_logical_alternatives(self.b,w,t,n,budget=cap);self.assertLessEqual(r.work,cap)
            if r.invariant_conditional_values:self.assertTrue(r.every_candidate_qualified and r.selected_batch_complete)
    def test_wrong_subject_proof_rejected_by_original_verifier(self):
        w,t,n=self.fixture.make('recursive');r=read_shared_logical_alternatives(self.b,w,t,n,budget=100000);a,b=r.alternatives
        try:from .linear_recursive import verify_linear
        except ImportError:from experiments.knowledge_core_unification.goa_yellow.linear_recursive import verify_linear
        p=a.logical_read.primary;self.assertEqual(p.operator,'narrow')
        v=verify_linear(self.b,w,t.laws,p.result,pin=t.pin,query=Query(b.subject,'head'));self.assertFalse(v.ok)

if __name__=='__main__':unittest.main()
