import os
import unittest
from .benchmark_pipeline import load_actual
from .hkb_direct import bind_hkb_read
from .proofs import Query
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .qualified_catalog_read import read_qualified_catalog
from .cognitive_menu import dispatch,NestedIntent,GraphIntent,ResourceHint
from .extraction import GraphRequest

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact pinned HKB core')
class TestQualifiedCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH']);cls.binding=bind_hkb_read(cls.h.read)
    def fixture(self,competitor=False):
        h=self.h
        w=h.Map({x:'T' for x in ('a','b','c','d')},tuple(h.Role(r,'T','T') for r in ('x','y','z','mid','head')),
          (h.Fact('x','C','a','x','b','s1'),h.Fact('y','C','b','y','c','s2'),h.Fact('z','C','a','z','d','s3')))
        laws=(h.Law('inner',('x','y'),'mid'),h.Law('outer',('mid',),'head'))
        if competitor:laws+=(h.Law('competitor',('z',),'head'),)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='C')
        cat=issue_law_catalog(self.binding,w,laws,pin).catalog
        return w,laws,pin,cat,Query('a','head')
    def test_exact_qualification_and_bounded_dispatch(self):
        w,laws,pin,cat,q=self.fixture()
        intent=NestedIntent(pin,cat,laws,q,True)
        x=dispatch(w,intent,budget=4096,hkb_binding=self.binding)
        self.assertEqual(x.status,'conditional_derived')
        self.assertTrue(x.result.selection_verification.ok)
        self.assertTrue(x.result.witness_verification.ok)
        self.assertTrue(x.result.replay_verified)
        self.assertEqual(tuple(v.object for v in x.result.qualified_values),('c',))
        self.assertFalse(x.execution_permitted or x.result.write_permitted)
        self.assertEqual(x.charged,x.result.work_units)
        at=dispatch(w,intent,budget=x.charged,hkb_binding=self.binding)
        self.assertEqual(at.status,'conditional_derived')
        for cap in (0,1,16,64,128,x.charged-1):
            fail=dispatch(w,intent,budget=cap,hkb_binding=self.binding)
            self.assertLessEqual(fail.charged,cap)
            self.assertNotEqual(fail.status,'conditional_derived')
            self.assertFalse(fail.result.qualified_values)
        self.assertEqual(dispatch(w,intent,budget=4096).status,'refused')
        self.assertLessEqual(dispatch(w,intent,budget=4096,hkb_binding=self.binding,
             resources=ResourceHint('owner',w.version,0,0)).charged,0)
    def test_missing_competitor_and_snapshot_fail_closed(self):
        w,laws,pin,cat,q=self.fixture()
        omitted=dispatch(w,NestedIntent(pin,cat,laws[:-1],q),budget=4096,hkb_binding=self.binding)
        self.assertEqual(omitted.status,'unqualified')
        self.assertFalse(omitted.result.qualified_values)
        self.assertFalse(omitted.result.selection_verification.ok)
        changed=w.revise(retract=('x',))
        self.assertEqual(dispatch(changed,NestedIntent(pin,cat,laws,q),budget=4096,hkb_binding=self.binding).status,'refused')
        w,laws,pin,cat,q=self.fixture(True)
        r=dispatch(w,NestedIntent(pin,cat,laws,q),budget=4096,hkb_binding=self.binding)
        self.assertEqual(r.status,'unqualified')
        self.assertEqual(r.result.read.nested.status,'refused')
        self.assertFalse(r.result.qualified_values)
    def test_interval_semantics_and_budget(self):
        h=self.h;n=12;w=h.Map({'a':'T',**{f'b{i}':'T' for i in range(n)}},
              (h.Role('r','T','T',False),),tuple(h.Fact(f'f{i:03d}','C','a','r',f'b{i}','same') for i in range(n)))
        req=GraphRequest('owner',w.version,'C',('r',),subjects=('a',),expected_scope_version=w.scope_versions['C'])
        for cap in (0,32,128,512,1024,4096,32768):
            x=dispatch(w,GraphIntent(req,'compatibility_interval','escrow_cover'),budget=cap,build_mode='view_selected')
            self.assertLessEqual(x.charged,cap)
            self.assertFalse(x.execution_permitted)
            if x.status=='compatibility_interval':
                self.assertTrue(x.result.ok)
                self.assertLessEqual(x.result.audit.lower,n)
                self.assertGreaterEqual(x.result.audit.upper,n)
                self.assertEqual(x.independently_certified,x.result.audit.lower==x.result.audit.upper)
        self.assertEqual(x.status,'compatibility_interval')
        self.assertTrue(x.independently_certified)

    def test_explicit_semantic_closure_is_not_byte_replay(self):
        w,laws,pin,cat,q=self.fixture()
        intent=NestedIntent(pin,cat,laws,q,True,'semantic_closure')
        x=dispatch(w,intent,budget=4096,hkb_binding=self.binding)
        self.assertEqual(x.status,'conditional_derived')
        self.assertTrue(x.result.semantic_verification.completeness_verified)
        self.assertFalse(x.result.replay_verified)
        self.assertFalse(x.execution_permitted or x.result.write_permitted)
        self.assertTrue(x.result.closure_work>0)
        low=dispatch(w,intent,budget=x.charged-1,hkb_binding=self.binding)
        self.assertEqual(low.status,'unqualified')
        self.assertFalse(low.result.qualified_values)

    def test_explicit_recursive_intent_no_seed_no_fact(self):
        from .benchmark_recursive_reasoning import fixture,S
        from .cognitive_menu import RecursiveIntent
        for seeded in (True,False):
            w,q,laws=fixture(self.h,3,[(0,1),(1,2),(2,0)],seed=seeded)
            pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
            out=dispatch(w,RecursiveIntent(pin,laws,q),budget=16384,hkb_binding=self.binding)
            self.assertEqual(out.status,'conditional_derived' if seeded else 'unknown')
            self.assertTrue(out.result.complete)
            self.assertFalse(out.execution_permitted or out.result.write_permitted)
            low=dispatch(w,RecursiveIntent(pin,laws,q),budget=out.charged-1,hkb_binding=self.binding)
            self.assertFalse(low.result.complete)
            self.assertIsNone(low.result.result)
            self.assertLessEqual(low.charged,low.effective_budget)

    def test_source_group_objective_is_not_fact(self):
        from .cognitive_menu import SourceDiverseIntent
        h=self.h
        w=h.Map({'a':'T','b':'T','c':'T'},(h.Role('r','T','T',False),),(
             h.Fact('id1','C','a','r','b','s1'),h.Fact('id2','C','a','r','b','s2'),
             h.Fact('id3','C','a','r','b','s1'),h.Fact('id4','C','a','r','c','s3')))
        req=GraphRequest('owner',w.version,'C',('r',),subjects=('a',),expected_scope_version=w.scope_versions['C'])
        intent=SourceDiverseIntent(req,(('s1',4),('s2',3),('s3',5)))
        out=dispatch(w,intent,budget=4096)
        self.assertEqual(out.status,'source_diverse_compatibility_witness')
        self.assertEqual(out.result.objective,7)
        self.assertTrue(out.independently_certified)
        self.assertEqual(len(out.result.witness),2)
        self.assertFalse(out.execution_permitted)
        self.assertEqual(out.charged,out.work.extraction+out.result.work)
        for cap in (0,32,128,out.charged-1):
            fail=dispatch(w,intent,budget=cap)
            self.assertLessEqual(fail.charged,cap)
            self.assertFalse(fail.execution_permitted)

    def test_explicit_observation_does_not_hide_competing_law(self):
        from .fact_dispatch import FactOnlyQuery
        from .cognitive_menu import ObservationIntent
        w,laws,pin,cat,q=self.fixture(True)
        # Actual observed z is present, and laws with head h remain declared:
        # observation-only h has no actual observation, never infer a value.
        h=FactOnlyQuery('a','head','observed_fact_only')
        for raw in (False,True):
            x=dispatch(w,ObservationIntent(pin,cat,h,raw,laws if raw else None),
                       budget=4096,hkb_binding=self.binding)
            self.assertEqual(x.status,'observed_slot_missing')
            self.assertEqual(x.result.competing_law_keys,('competitor','outer'))
            self.assertFalse(x.result.logical_conclusion_qualified or x.execution_permitted)
            low=dispatch(w,ObservationIntent(pin,cat,h,raw,laws if raw else None),
                       budget=x.charged-1,hkb_binding=self.binding)
            self.assertEqual(low.status,'unqualified')
            self.assertFalse(low.result.competing_law_keys)

    def test_nested_source_diagnostic_never_empirical_support(self):
        from .test_nested_source_independence import fixture
        from .cognitive_menu import NestedSourceIntent
        w,laws,q=fixture(self.h)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='scope')
        catalog=issue_law_catalog(self.binding,w,laws,pin).catalog
        intent=NestedSourceIntent(pin,catalog,laws,q)
        x=dispatch(w,intent,budget=100000,hkb_binding=self.binding)
        self.assertEqual(x.status,'conditional_source_diagnostic')
        self.assertTrue(x.result.verification.complete_negative_diagnostics)
        self.assertTrue(x.result.qualified_candidates)
        self.assertFalse(x.result.hkb_support_qualified or x.execution_permitted or x.result.write_permitted)
        low=dispatch(w,intent,budget=x.charged-1,hkb_binding=self.binding)
        self.assertEqual(low.status,'unqualified')
        self.assertFalse(low.result.qualified_candidates)
        w,laws,q=fixture(self.h,head_conflict=True)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='scope')
        catalog=issue_law_catalog(self.binding,w,laws,pin).catalog
        conflict=dispatch(w,NestedSourceIntent(pin,catalog,laws,q),budget=100000,hkb_binding=self.binding)
        self.assertEqual(conflict.status,'unqualified')
        self.assertFalse(conflict.result.qualified_candidates)

    def test_linear_recursive_only_predeclared_grammar(self):
        from .benchmark_recursive_reasoning import fixture,S
        from .cognitive_menu import RecursiveIntent
        w,q,laws=fixture(self.h,5,[(0,1),(1,2),(2,3),(3,4)])
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
        x=dispatch(w,RecursiveIntent(pin,laws,q,'linear_specialized'),budget=16384,hkb_binding=self.binding)
        self.assertEqual(x.status,'conditional_derived')
        self.assertTrue(x.result.complete)
        self.assertFalse(x.execution_permitted or x.result.write_permitted)
        low=dispatch(w,RecursiveIntent(pin,laws,q,'linear_specialized'),budget=x.charged-1,hkb_binding=self.binding)
        self.assertFalse(low.result.complete)
        self.assertIsNone(low.result.result)

    def test_proposition_topology_objective_not_source_support(self):
        from .cognitive_menu import PropositionDiverseIntent
        h=self.h
        entities={a:'T' for a in ('a','b','c','d')}
        facts=(h.Fact('ab','C','a','r','b','one'),
               h.Fact('bc','C','b','r','c','one'),
               h.Fact('ca','C','c','r','a','one'),
               h.Fact('ad','C','a','r','d','other'))
        w=h.Map(entities,(h.Role('r','T','T',False),),facts)
        req=GraphRequest('owner',w.version,'C',('r',),subjects=('a','b','c'),expected_scope_version=w.scope_versions['C'])
        intent=PropositionDiverseIntent(req,((('a','r','b'),3),(('b','r','c'),4),(('c','r','a'),5),(('a','r','d'),10)))
        out=dispatch(w,intent,budget=4096)
        self.assertEqual(out.status,'proposition_diverse_compatibility_witness')
        self.assertEqual(out.result.objective,12)
        self.assertTrue(out.independently_certified)
        self.assertFalse(out.execution_permitted)
        self.assertEqual(out.charged,out.work.extraction+out.result.work)
