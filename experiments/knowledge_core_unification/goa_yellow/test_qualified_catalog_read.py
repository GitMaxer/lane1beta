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

    def test_fused_source_same_call_complete_pin_and_budget(self):
        from .test_nested_source_independence import fixture
        from .cognitive_menu import NestedSourceIntent
        w,laws,q=fixture(self.h)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='scope')
        catalog=issue_law_catalog(self.binding,w,laws,pin).catalog
        old=dispatch(w,NestedSourceIntent(pin,catalog,laws,q),budget=100000,hkb_binding=self.binding)
        intent=NestedSourceIntent(pin,catalog,laws,q,operator='auto',qualification='fused_once')
        x=dispatch(w,intent,budget=100000,hkb_binding=self.binding)
        self.assertEqual(x.status,'conditional_source_diagnostic')
        self.assertTrue(x.result.verification.final_current_pin_verified)
        self.assertEqual(x.result.verification.strict_base_reads,1)
        self.assertEqual(tuple((c.object,c.head_group,c.status) for c in x.result.qualified_candidates),
                         tuple((c.object,c.head_group,c.status) for c in old.result.qualified_candidates))
        self.assertFalse(x.result.hkb_support_qualified or x.execution_permitted)
        low=dispatch(w,intent,budget=x.charged-1,hkb_binding=self.binding)
        self.assertEqual(low.status,'unqualified')
        self.assertFalse(low.result.qualified_candidates)

    def test_graph_absent_cardinality_keeps_duplicate_rows(self):
        from .cognitive_menu import CardinalityIntent
        h=self.h
        w=h.Map({'a':'T','b':'T','c':'T'},(h.Role('f','T','T',True),),(
             h.Fact('id1','C','a','f','b','s1'),h.Fact('id2','C','a','f','b','s2'),
             h.Fact('id3','C','a','f','b','s1'),h.Fact('id4','C','a','f','c','s1')))
        req=GraphRequest('owner',w.version,'C',('f',),subjects=('a',),expected_scope_version=w.scope_versions['C'])
        x=dispatch(w,CardinalityIntent(req),budget=4096)
        self.assertEqual(x.status,'compatibility_cardinality_witness')
        self.assertTrue(x.independently_certified)
        self.assertEqual(x.result.cardinality,3)
        self.assertEqual(set(x.result.witness),{'id1','id2','id3'})
        self.assertIsNone(x.pair_evidence)
        self.assertFalse(x.execution_permitted)
        self.assertEqual(x.charged,x.work.extraction+x.result.work)
        y=dispatch(w,GraphIntent(req),budget=4096)
        self.assertEqual(len(y.result.search.witness),x.result.cardinality)

    def test_partition_interval_internal_current_graph_only(self):
        h=self.h
        entities={a:'T' for a in ('a','b','c','d','e')}
        facts=tuple(h.Fact(f'f{i}','C',a,'r',b,'one') for i,(a,b) in enumerate(
            [('a','b'),('b','c'),('c','d'),('d','e'),('e','a')]))
        w=h.Map(entities,(h.Role('r','T','T',False),),facts)
        req=GraphRequest('owner',w.version,'C',('r',),subjects=tuple(entities),expected_scope_version=w.scope_versions['C'])
        intent=GraphIntent(req,'compatibility_interval','incremental_partition')
        for cap in (0,32,128,512,1024,32768):
            x=dispatch(w,intent,budget=cap,hkb_binding=self.binding,build_mode='selected')
            self.assertLessEqual(x.charged,cap)
            self.assertFalse(x.execution_permitted)
            if x.status=='compatibility_interval':
                self.assertLessEqual(x.result.lower,2)
                self.assertGreaterEqual(x.result.upper,2)
                self.assertEqual(x.independently_certified,x.result.lower==x.result.upper)
        self.assertEqual(x.status,'compatibility_interval')
        self.assertTrue(x.independently_certified)
        self.assertEqual(x.result.lower,2)
        self.assertEqual(dispatch(w,intent,budget=32768,build_mode='selected').status,'refused')
        self.assertEqual(dispatch(w,intent,budget=32768,hkb_binding=self.binding,build_mode='view_selected').status,'refused')

    def test_right_regular_is_explicit_and_certified(self):
        from .benchmark_regular_recursive import mixed,semantics
        from .benchmark_recursive_reasoning import oracle,S
        from .cognitive_menu import RecursiveIntent
        w,q,laws=mixed(self.h,34111)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
        x=dispatch(w,RecursiveIntent(pin,laws,q,'regular_right'),budget=100000,hkb_binding=self.binding)
        self.assertTrue(x.result.complete)
        self.assertEqual(semantics(x.result.result),oracle(w,q,laws))
        self.assertFalse(x.execution_permitted or x.result.write_permitted)
        low=dispatch(w,RecursiveIntent(pin,laws,q,'regular_right'),budget=x.charged-1,hkb_binding=self.binding)
        self.assertFalse(low.result.complete)
        self.assertIsNone(low.result.result)

    def test_explicit_source_batch_one_base_and_actual_final_pin(self):
        from .test_nested_source_independence import fixture
        from .nested_source_batch import SourceExclusionRequest
        from .cognitive_menu import SourceBatchIntent
        w,laws,q=fixture(self.h)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='scope')
        catalog=issue_law_catalog(self.binding,w,laws,pin).catalog
        reqs=(SourceExclusionRequest('a',()),SourceExclusionRequest('b',('head1',)))
        x=dispatch(w,SourceBatchIntent(pin,catalog,laws,q,reqs),budget=100000,hkb_binding=self.binding)
        self.assertEqual(x.status,'complete')
        self.assertTrue(x.result.final_current_pin_verified)
        self.assertEqual(x.result.strict_base_reads,1)
        self.assertEqual(x.result.complete_requests,2)
        self.assertFalse(x.execution_permitted or x.result.hkb_support_qualified)
        changed=w.revise(retract=('r2',))
        self.assertEqual(dispatch(changed,SourceBatchIntent(pin,catalog,laws,q,reqs),budget=100000,hkb_binding=self.binding).status,'refused')

    def test_left_global_menu_exact_current_closure(self):
        from .benchmark_recursive_reasoning import fixture,oracle,S
        from .benchmark_left_regular import semantics
        from .cognitive_menu import RecursiveIntent
        w,q,laws=fixture(self.h,8,[(i,i+1) for i in range(7)],direction='left')
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
        x=dispatch(w,RecursiveIntent(pin,laws,q,'regular_left_global'),budget=100000,hkb_binding=self.binding)
        self.assertTrue(x.result.complete)
        self.assertEqual(semantics(x.result.result),oracle(w,q,laws))
        self.assertFalse(x.execution_permitted)

    def test_hybrid_three_no_external_graph_and_final_full_audit(self):
        h=self.h
        entities={a:'T' for a in ('a','b','c','d','e')}
        facts=tuple(h.Fact(f'f{i}','C',a,'r',b,'one') for i,(a,b) in enumerate(
            [('a','b'),('b','c'),('c','d'),('d','e'),('e','a')]))
        w=h.Map(entities,(h.Role('r','T','T',False),),facts)
        req=GraphRequest('owner',w.version,'C',('r',),subjects=tuple(entities),expected_scope_version=w.scope_versions['C'])
        intent=GraphIntent(req,'compatibility_interval','hybrid_three')
        for cap in (0,32,128,512,1024,32768):
            x=dispatch(w,intent,budget=cap,hkb_binding=self.binding,build_mode='selected')
            self.assertLessEqual(x.charged,cap)
            self.assertFalse(x.execution_permitted)
            if x.status=='compatibility_interval':
                self.assertTrue(x.result.final.final_verified)
                self.assertLessEqual(x.result.final.lower,2)
                self.assertGreaterEqual(x.result.final.upper,2)
        self.assertEqual(x.status,'compatibility_interval')
        self.assertTrue(x.independently_certified)
        self.assertIsNone(x.pair_evidence)

    def test_static_portfolio_eligibility_not_truth(self):
        from .benchmark_recursive_reasoning import fixture,S
        from .cognitive_menu import RecursiveIntent
        w,q,laws=fixture(self.h,8,[(i,i+1) for i in range(7)],direction='right')
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
        x=dispatch(w,RecursiveIntent(pin,laws,q,'static_portfolio'),budget=100000,hkb_binding=self.binding)
        self.assertTrue(x.result.complete)
        self.assertIn(x.result.operator,x.result.admission.eligible)
        self.assertFalse(x.result.admission.semantic_result or x.execution_permitted)
        stale=w.revise(retract=('f1',))
        self.assertEqual(dispatch(stale,RecursiveIntent(pin,laws,q,'static_portfolio'),budget=100000,hkb_binding=self.binding).status,'refused')

    def test_maximal_topology_complete_and_partial_not_fact(self):
        from .cognitive_menu import MaximalTopologyIntent
        h=self.h
        entities={a:'T' for a in ('a','b','c','d','e')}
        facts=tuple(h.Fact(f'f{i}','C',a,'r',b,'one') for i,(a,b) in enumerate(
            [('a','b'),('b','c'),('c','d'),('d','e'),('e','a')]))
        w=h.Map(entities,(h.Role('r','T','T',False),),facts)
        req=GraphRequest('owner',w.version,'C',('r',),subjects=tuple(entities),expected_scope_version=w.scope_versions['C'])
        for cap in (0,32,128,512,1024,32768):
            x=dispatch(w,MaximalTopologyIntent(req,8),budget=cap)
            self.assertLessEqual(x.charged,cap)
            self.assertFalse(x.execution_permitted)
            if x.status=='bounded_maximal_witnesses':
                self.assertTrue(x.result.locally_verified)
                self.assertFalse(x.independently_certified)
        self.assertEqual(x.status,'maximal_topology_complete')
        self.assertTrue(x.independently_certified)
        self.assertEqual(len(x.result.witnesses),5)
        reference=dispatch(w,GraphIntent(req,'maximal_compatibility','pivot'),budget=32768)
        self.assertEqual(set(reference.result.witnesses),set(x.result.witnesses))

    def test_right_staged_certificate_matches_one_shot(self):
        from .benchmark_recursive_reasoning import fixture,S
        from .cognitive_menu import RecursiveIntent,RightContinuationIntent
        w,q,laws=fixture(self.h,8,[(i,i+1) for i in range(7)],direction='right')
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
        intent=RightContinuationIntent(pin,laws,q,2000,4096,(512,2048,100000))
        x=dispatch(w,intent,budget=100000,hkb_binding=self.binding)
        y=dispatch(w,RecursiveIntent(pin,laws,q,'regular_right'),budget=100000,hkb_binding=self.binding)
        self.assertTrue(x.result.complete and y.result.complete)
        self.assertEqual(x.result.result.certificate,y.result.result.certificate)
        self.assertFalse(x.execution_permitted)
        self.assertTrue(all(step.result is None for step in x.result.stages[:-1]))
        self.assertLessEqual(x.charged,x.effective_budget)
        low=dispatch(w,intent,budget=2048,hkb_binding=self.binding)
        self.assertFalse(low.result.complete)
        self.assertIsNone(low.result.result)

    def test_nested_evidence_unknown_has_only_typed_questions(self):
        from .cognitive_menu import NestedEvidenceIntent
        h=self.h
        w=h.Map({'a':'T','b':'T','c':'T'},tuple(h.Role(r,'T','T') for r in ('x','y','head')),
          (h.Fact('x','C','a','x','b','source'),))
        laws=(h.Law('inner',('x','y'),'head'),)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='C')
        catalog=issue_law_catalog(self.binding,w,laws,pin).catalog
        intent=NestedEvidenceIntent(pin,catalog,laws,Query('a','head'))
        x=dispatch(w,intent,budget=100000,hkb_binding=self.binding)
        self.assertEqual(x.status,'unknown_questions_only')
        self.assertTrue(x.result.complete_frontier)
        self.assertIn(('b','y'),{(q.subject,q.predicate) for q in x.result.questions})
        self.assertTrue(all(q.object is None for q in x.result.questions))
        self.assertFalse(x.result.routes or x.execution_permitted or x.result.write_permitted)
        low=dispatch(w,intent,budget=1,hkb_binding=self.binding)
        self.assertFalse(low.result.complete_frontier or low.result.routes or low.result.questions)

    def test_nested_evidence_frontier_independently_verified(self):
        from .test_nested_source_independence import fixture
        from .cognitive_menu import NestedEvidenceIntent
        w,laws,q=fixture(self.h,safe=False)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='scope')
        catalog=issue_law_catalog(self.binding,w,laws,pin).catalog
        x=dispatch(w,NestedEvidenceIntent(pin,catalog,laws,q),budget=200000,hkb_binding=self.binding)
        self.assertEqual(x.status,'obligation_frontier_complete')
        self.assertTrue(x.result.frontier_independently_verified)
        self.assertTrue(x.result.routes)
        self.assertFalse(x.result.hkb_support_qualified or x.execution_permitted or x.result.write_permitted)

    def test_explicit_repair_invariance_never_fact(self):
        from .benchmark_repair_reasoning import named,S
        from .cognitive_menu import LocalRepairIntent
        name,w,q,laws=next(x for x in named(self.h) if x[0]=='invariant_converging_conflict')
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
        intent=LocalRepairIntent(pin,laws,q)
        x=dispatch(w,intent,budget=100000,hkb_binding=self.binding)
        self.assertEqual(x.status,'invariant_conditional')
        self.assertTrue(x.result.complete)
        self.assertEqual(x.result.result.invariant,('d',))
        self.assertEqual(x.result.result.repair_assignments,2)
        self.assertFalse(x.result.hkb_support or x.execution_permitted or x.result.write_permitted)
        low=dispatch(w,intent,budget=x.charged-1,hkb_binding=self.binding)
        self.assertFalse(low.result.complete)
        self.assertIsNone(low.result.result)

    def test_schedule_conditional_external_union_no_execution(self):
        from .test_nested_source_independence import fixture
        from .cognitive_menu import NestedScheduleIntent
        from dataclasses import replace
        w,laws,q=fixture(self.h,safe=False)
        # Explicit test-only unpinned declarations; no auto-repin after a revision.
        laws=tuple(replace(l,fit_versions=()) for l in laws)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='scope')
        catalog=issue_law_catalog(self.binding,w,laws,pin).catalog
        x=dispatch(w,NestedScheduleIntent(pin,catalog,laws,q,observation_budget=8,method='factored_components'),
                   budget=200000,hkb_binding=self.binding)
        self.assertIn(x.status,('schedule_complete','no_actionable_plan','no_affordable_plan'))
        self.assertTrue(x.result.final_current_pin_verified)
        self.assertLessEqual(x.result.observation_count,8)
        self.assertFalse(x.result.hkb_support_qualified or x.execution_permitted or x.result.write_permitted)

    def test_perspective_invariance_conditioned_not_unrestricted(self):
        from .benchmark_repair_reasoning import named,S
        from .repair_perspective import PerspectiveHypothesis,SourceRequirement,SlotRef
        from .cognitive_menu import PerspectiveIntent
        _,w,q,laws=next(x for x in named(self.h) if x[0]=='alternatives_different_endpoints')
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
        hypothesis=PerspectiveHypothesis(pin,sources=(SourceRequirement('s1',(SlotRef('a','p'),)),))
        x=dispatch(w,PerspectiveIntent(pin,laws,q,hypothesis),budget=100000,hkb_binding=self.binding)
        self.assertTrue(x.result.complete and x.result.admissible)
        self.assertEqual(x.result.result.analysis.invariant,('d',))
        self.assertFalse(x.result.result.unconditioned_evaluated)
        self.assertFalse(x.result.source_authority or x.execution_permitted)
        low=dispatch(w,PerspectiveIntent(pin,laws,q,hypothesis),budget=x.charged-1,hkb_binding=self.binding)
        self.assertFalse(low.result.complete)
        self.assertIsNone(low.result.result)

    def test_screened_navigation_actual_candidate_replay(self):
        from .test_navigation_screen import fixture
        from .cognitive_menu import ScreenedNavigationIntent
        w,intent,nav=fixture(self.h,77441,n=16,kind='equal')
        x=dispatch(w,ScreenedNavigationIntent(intent),budget=100000,hkb_binding=self.binding,navigation=nav)
        y=dispatch(w,intent,budget=100000,navigation=nav)
        self.assertTrue(x.result.verified_candidate_set)
        self.assertEqual(x.status,y.status)
        self.assertEqual(x.result.read.alternatives,y.result.alternatives)
        self.assertFalse(x.result.read.identity_verified or x.execution_permitted)
        self.assertLessEqual(x.charged,x.effective_budget)

    def test_logical_orchestration_full_observed_and_derived_union(self):
        from .logical_orchestration import LogicalTask
        h=self.h
        w=h.Map({'a':'T','b':'T','c':'T'},tuple(h.Role(r,'T','T',False) for r in ('x','head')),
          (h.Fact('x','C','a','x','b','body'),h.Fact('o','C','a','head','c','direct')))
        laws=(h.Law('inner',('x',),'head'),)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='C')
        x=dispatch(w,LogicalTask(pin,laws,Query('a','head')),budget=100000,hkb_binding=self.binding)
        self.assertTrue(x.result.primary_qualified)
        self.assertEqual(set(v[0] for v in x.result.values),{'b','c'})
        self.assertFalse(x.execution_permitted or x.result.write_permitted)

    def test_repair_question_planner_only_conditional(self):
        from .benchmark_repair_reasoning import named,S
        from .cognitive_menu import RepairQuestionIntent
        _,w,q,laws=next(x for x in named(self.h) if x[0]=='alternatives_different_endpoints')
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context=S)
        intent=RepairQuestionIntent(pin,laws,q,max_questions=1)
        x=dispatch(w,intent,budget=100000,hkb_binding=self.binding)
        self.assertEqual(x.status,'conditional_question_plan')
        self.assertTrue(x.result.qualified_plan.plan_complete)
        self.assertEqual(x.result.qualified_plan.worst_residual,1)
        self.assertTrue(x.result.verification.optimality_checked)
        self.assertFalse(x.result.truth_probability or x.result.hkb_support or x.execution_permitted)
        low=dispatch(w,intent,budget=x.charged-1,hkb_binding=self.binding)
        self.assertIsNone(low.result.qualified_plan)
