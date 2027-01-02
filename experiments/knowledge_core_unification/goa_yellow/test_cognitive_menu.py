import os
import unittest
from itertools import combinations
from .benchmark_pipeline import load_actual
from .test_fact_compatibility import fixture
from .cognitive_menu import dispatch, GraphIntent, RelationIntent, ResourceHint
from .extraction import GraphRequest, NavigationBatch, NavigationSeed
from .proofs import Query


@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class TestCognitiveMenu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH'])
    def setUp(self):
        self.w=fixture(self.h)
        self.req=GraphRequest('owner',self.w.version,'C',('born_in','in_region','likes'),2,
                              subjects=('p',),expected_scope_version=self.w.scope_versions['C'])
    def test_operator_eligibility(self):
        for purpose,solver in (('maximum_compatibility','pruned'),('kplex_hypothesis','static_color'),('relation','pivot')):
            with self.assertRaises(ValueError):GraphIntent(self.req,purpose,solver)
        with self.assertRaises(ValueError):GraphIntent(self.req,'kplex_hypothesis','pruned',k=2)
        with self.assertRaises(ValueError):GraphIntent(self.req,'quasiclique_hypothesis','pruned',numerator=3,denominator=4)

    def test_all_graph_operators_current_fact_oracle(self):
        initial=self.w.version
        variants=[('maximum_compatibility',s) for s in ('static_color','reference_plain','reference_color','independent_certificate')]
        variants += [('maximal_compatibility',s) for s in ('pivot','degeneracy_pivot','component')]
        variants += [(k,s) for k in ('kplex_hypothesis','quasiclique_hypothesis') for s in ('reference','pruned')]
        for purpose,solver in variants:
            r=dispatch(self.w,GraphIntent(self.req,purpose,solver),budget=100000)
            self.assertLessEqual(r.charged,r.effective_budget)
            self.assertFalse(r.execution_permitted)
            self.assertTrue(r.view_verification.ok)
            self.assertEqual(self.w.version,initial)
            G=r.pair_evidence.graph
            n=G.size
            def valid(ids, kind):
                ii=[G.ids.index(x) for x in ids];mask=sum(1<<i for i in ii)
                if any(G.forbidden[i]&mask for i in ii):return False
                need=(len(ii)-1 if kind.startswith('max') else max(0,len(ii)-3) if kind.startswith('kplex') else (2*(len(ii)-1)+2)//3)
                return all((G.rows[i]&mask).bit_count()>=need for i in ii)
            fs=[p for k in range(n+1) for p in combinations(G.ids,k) if valid(p,purpose)]
            maximum=max(map(len,fs))
            if purpose=='maximal_compatibility':
                search=r.result.result if solver=='component' else r.result
                expected={p for p in fs if not any(set(p)<set(q) for q in fs)}
                self.assertEqual(set(search.witnesses),expected)
            else:
                search=r.result.search if hasattr(r.result,'search') else r.result
                self.assertTrue(valid(search.witness,purpose))
                self.assertEqual(len(search.witness),maximum)
                if 'hypothesis' in purpose:
                    self.assertEqual(r.status,'hypothesis');self.assertFalse(r.independently_certified)
                else:
                    self.assertEqual(r.status,'compatibility_witness')
            if solver=='independent_certificate':self.assertTrue(r.independently_certified)

    def test_budget_and_resource_hint(self):
        for cap in (0,1,16,64,128,256,512,1024,4096):
            r=dispatch(self.w,GraphIntent(self.req,'kplex_hypothesis','pruned'),budget=cap)
            self.assertLessEqual(r.charged,cap)
            self.assertNotIn(r.status,('fact','derived'))
        empty=dispatch(self.w,GraphIntent(self.req),budget=4096,resources=ResourceHint('owner',self.w.version,0,0))
        self.assertEqual(empty.effective_budget,0)
        self.assertEqual(empty.charged,0)
        foreign=dispatch(self.w,GraphIntent(self.req),budget=4096,resources=ResourceHint('other',self.w.version,256,0))
        self.assertEqual(foreign.status,'refused')
        changed=self.w.revise(retract=('c',))
        self.assertEqual(dispatch(changed,GraphIntent(self.req),budget=4096).reason,'stale_generation')

    def test_64d_navigation_is_not_identity_proof(self):
        cue=(1.,)+(0.,)*63
        candidates=NavigationBatch('owner',self.w.version,'C',(
            NavigationSeed('p',0,cue),NavigationSeed('x',1,cue)))
        req=GraphRequest('owner',self.w.version,'C',('born_in','likes'),1,cue=cue,active_zones=(0,),
                         expected_scope_version=self.w.scope_versions['C'])
        r=dispatch(self.w,GraphIntent(req),budget=100000,navigation=candidates)
        self.assertEqual(r.status,'compatibility_witness')
        self.assertEqual(tuple(s.subject for s in r.query_view.seeds),('p',))
        self.assertFalse(r.execution_permitted)
        stale=NavigationBatch('owner','stale','C',candidates.candidates)
        self.assertEqual(dispatch(self.w,GraphIntent(req),budget=100000,navigation=stale).status,'refused')
        direct=dispatch(self.w,RelationIntent('owner',self.w.version,'C',Query('x','in_region')),budget=512)
        self.assertEqual(direct.status,'fact');self.assertFalse(direct.execution_permitted)
        self.assertIsNone(direct.result.plan)

    def test_upstream_law_visible_budget_is_separate(self):
        from .hkb_direct import bind_hkb_read
        h=self.h
        w=h.Map({'s':'T','a':'T','b':'T'},(h.Role('x','T','T'),h.Role('y','T','T'),h.Role('head','T','T')),
                (h.Fact('x','C','s','x','a','s1'),h.Fact('y','C','a','y','b','s2'),h.Fact('h','C','s','head','b','independent')))
        law=h.Law('law',('x','y'),'head');q=Query('s','head')
        intent=RelationIntent('owner',w.version,'C',q,(law,),True,'hkb_visible')
        self.assertEqual(dispatch(w,intent,budget=128).status,'refused')
        binding=bind_hkb_read(h.read)
        result=dispatch(w,intent,budget=128,hkb_binding=binding)
        self.assertEqual(result.status,'hkb_supported')
        self.assertEqual(result.cost_scope,'visible_hkb_only')
        self.assertFalse(result.result.internal_proof_metered)
        self.assertEqual(result.result.answer,h.read(w,(law,),'C','s'))
        self.assertLessEqual(result.charged,128)
        strict=dispatch(w,RelationIntent('owner',w.version,'C',q,(law,),True),budget=1024)
        self.assertEqual(strict.status,'derived')
        self.assertEqual(strict.cost_scope,'pooled_declared')
        self.assertTrue(strict.result.independent_plan)
        self.assertFalse(strict.execution_permitted)

    def test_navigation_menu_returns_alternative_not_fact(self):
        from .navigation_read import NavigationIntent
        from .test_navigation_read import NavigationReadTests
        case=NavigationReadTests('test_equal_cue_distinct_sources_ambiguity');case.h=self.h
        w,q,nav=case.fixture()
        r=dispatch(w,NavigationIntent(q),budget=1024,navigation=nav)
        self.assertEqual(r.purpose,'navigation_alternatives')
        self.assertEqual(r.status,'ambiguous')
        self.assertFalse(r.result.identity_verified or r.execution_permitted)
        self.assertLessEqual(r.charged,r.effective_budget)

    def test_support_menu_preserves_conditional_status(self):
        from .test_support_read import SupportReadTests
        case=SupportReadTests('test_support_matches_actual_hkb_and_no_fact_promotion');case.h=self.h
        w,l,q=case.fixture('supported')
        out=dispatch(w,RelationIntent('owner',w.version,'C',q,l,True,'support_masked'),budget=4096)
        self.assertEqual(out.status,'conditional_supported')
        self.assertTrue(out.result.support.complete)
        self.assertFalse(out.execution_permitted)

    def test_exact_build_and_metered_audit_accounted_once(self):
        exact=dispatch(self.w,GraphIntent(self.req),budget=100000)
        legacy=dispatch(self.w,GraphIntent(self.req),budget=100000,build_mode='legacy_shape',audit_mode='legacy_shape')
        self.assertEqual(exact.pair_evidence.graph,legacy.pair_evidence.graph)
        self.assertEqual(exact.work.graph_build_work,exact.pair_evidence.build_receipt.work)
        self.assertEqual(exact.work.witness_audit_work,exact.audit_receipt.work)
        self.assertEqual(exact.charged,exact.work.extraction+exact.work.verification+exact.work.record_pair+exact.work.graph_build_work+exact.work.search+exact.work.witness_audit_work)
        self.assertNotEqual(exact.cost_scope,legacy.cost_scope)
        tight=dispatch(self.w,GraphIntent(self.req),budget=256)
        self.assertIsNone(tight.result)
        self.assertLessEqual(tight.charged,256)

    def test_exact_cost_selected_constructor_dense(self):
        h=self.h;entities={'p':'T',**{f'o{i}':'T' for i in range(24)}}
        w=h.Map(entities,(h.Role('rel','T','T',False),),tuple(h.Fact(f'f{i:02d}','C','p','rel',f'o{i}','coobserved') for i in range(24)))
        q=GraphRequest('owner',w.version,'C',('rel',),subjects=('p',),expected_scope_version=w.scope_versions['C'])
        intent=GraphIntent(q)
        a=dispatch(w,intent,budget=100000,build_mode='exact')
        b=dispatch(w,intent,budget=100000,build_mode='selected')
        ga,gb=a.pair_evidence.graph,b.pair_evidence.graph
        self.assertEqual((ga.ids,ga.rows,ga.forbidden),(gb.ids,gb.rows,gb.forbidden))
        self.assertEqual(b.pair_evidence.build_receipt.selected_constructor,'transpose')
        self.assertLess(b.work.graph_build_work,a.work.graph_build_work)
        self.assertEqual(len(b.result.search.witness),24)
        self.assertFalse(b.execution_permitted)

    def test_grouped_graph_compact_parity_and_pair_explanation(self):
        from .grouped_fact_masks import explain_grouped_pair
        h=self.h;entities={'p':'T',**{f'o{i}':'T' for i in range(24)}}
        w=h.Map(entities,(h.Role('rel','T','T',False),),tuple(h.Fact(f'f{i:02d}','C','p','rel',f'o{i}','coobserved') for i in range(24)))
        q=GraphRequest('owner',w.version,'C',('rel',),subjects=('p',),expected_scope_version=w.scope_versions['C'])
        i=GraphIntent(q)
        a=dispatch(w,i,budget=100000,build_mode='selected');b=dispatch(w,i,budget=100000,build_mode='grouped')
        self.assertTrue(b.view_verification.ok);self.assertTrue(b.group_audit_receipt.ok)
        self.assertFalse(b.pair_evidence.certificate.closed_view_checked)  # outer actual view verifier is authoritative
        ga,gb=a.pair_evidence.graph,b.pair_evidence.graph
        self.assertEqual((ga.ids,ga.rows,ga.forbidden),(gb.ids,gb.rows,gb.forbidden))
        self.assertEqual(len(b.result.search.witness),24)
        e=explain_grouped_pair(w,b.pair_evidence,'f00','f01',owner='owner',budget=10000)
        self.assertEqual(e.relation,'coobserved_subject')
        self.assertFalse(b.execution_permitted)

    def test_verified_view_selector_equal_graph_and_budget(self):
        h=self.h
        for n in (6,12,24,64):
            entities={'p':'T',**{f'o{i}':'T' for i in range(n)}}
            w=h.Map(entities,(h.Role('rel','T','T',False),),
                    tuple(h.Fact(f'f{i:03d}','C','p','rel',f'o{i}','coobserved') for i in range(n)))
            q=GraphRequest('owner',w.version,'C',('rel',),subjects=('p',),expected_scope_version=w.scope_versions['C'])
            intent=GraphIntent(q)
            a=dispatch(w,intent,budget=2_000_000,build_mode='exact')
            b=dispatch(w,intent,budget=2_000_000,build_mode='view_selected')
            ga,gb=a.pair_evidence.graph,b.pair_evidence.graph
            self.assertEqual((ga.ids,ga.rows,ga.forbidden),(gb.ids,gb.rows,gb.forbidden))
            self.assertEqual(a.status,b.status)
            self.assertEqual(len(a.result.search.witness),len(b.result.search.witness))
            self.assertTrue(b.view_verification.ok)
            self.assertEqual(b.work.total,b.work.extraction+b.view_verification.work_units+
                             b.pair_evidence.work+b.work.search+b.work.witness_audit_work)
            self.assertFalse(b.execution_permitted)
            if b.pair_evidence.grouped is not None:
                self.assertTrue(b.group_audit_receipt.ok)
            for cap in (0,32,128,512,1024,32768):
                limited=dispatch(w,intent,budget=cap,build_mode='view_selected')
                self.assertLessEqual(limited.charged,cap)
                self.assertFalse(limited.execution_permitted)
