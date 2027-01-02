import unittest
from dataclasses import replace
from unittest.mock import patch
from . import large_cardinality_admission as A
from . import fact_compatibility,operators
from .cognitive_menu import dispatch,LargeCardinalityIntent,CardinalityIntent,GraphIntent,ResourceHint
from .hkb_direct import bind_hkb_read
from .test_grouped_fact_masks import load_actual
from .benchmark_large_cardinality_admission import fixture,oracle,validate
from .fast_menu import dispatch as dispatch_fast

class TestLargeCardinalityAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v);cls.binding=bind_hkb_read(h.read)
    def fixture(self,n=1024,f='functional_pair'):return fixture(self.h,self.Request,n,f,551171)
    def call(self,w,q,rows=4096,cap=10**8,**opts):return dispatch(w,LargeCardinalityIntent(q,rows),budget=cap,**({'hkb_binding':self.binding}|opts))
    def test_public_large_no_graph_and_cap_boundary(self):
        for n in (1024,4096):
            w,q,spec=self.fixture(n);truth=oracle(w,spec,'functional_pair',self.oracle)
            with patch.object(fact_compatibility,'classify_fact_pairs',side_effect=AssertionError('pair classification')),patch.object(operators.CompatibilityGraph,'__post_init__',side_effect=AssertionError('pair graph')):
                r=self.call(w,q,n);validate(r,w,q,n,truth,'large');self.assertTrue(r.independently_certified)
                for cap in (0,32,r.charged-1,r.charged):
                    got=self.call(w,q,n,cap);self.assertLessEqual(got.charged,cap);self.assertEqual(got.independently_certified,cap==r.charged)
                    if not got.independently_certified:self.assertIsNone(got.result);self.assertIsNone(got.query_view)
            under=self.call(w,q,n-1);self.assertFalse(under.independently_certified);self.assertIsNone(under.result)
            for i,b in ((CardinalityIntent(q),'exact'),(GraphIntent(q,solver='independent_certificate'),'view_selected')):
                old=dispatch(w,i,budget=10**8,hkb_binding=self.binding,build_mode=b);self.assertFalse(old.independently_certified)
    def test_explicit_binding_scope_and_policy_refusal(self):
        w,q,spec=self.fixture();bad=replace(self.binding);self.assertIsNot(bad,self.binding)
        for opts in ({'hkb_binding':None},{'hkb_binding':bad},{'audit_mode':'legacy_shape'},{'build_mode':'grouped'},{'navigation':object()}):
            with patch.object(A,'extract_view',side_effect=AssertionError('invalid admission extracted')):
                r=self.call(w,q,**opts);self.assertFalse(r.independently_certified);self.assertIsNone(r.result)
        with patch.object(A,'extract_view',side_effect=AssertionError('stale scope extracted')):
            r=self.call(w,replace(q,expected_scope_version='other'));self.assertEqual(r.reason,'stale_requested_scope')
        for rows in (0,True,4097,1.0):
            with self.assertRaises(ValueError):LargeCardinalityIntent(q,rows)
        for badq in (replace(q,expected_scope_version=None),replace(q,subjects=(),cue=tuple([1.]*64)),replace(q,subjects=tuple(f's{i}' for i in range(9))),replace(q,roles=tuple(f'r{i}' for i in range(17)))):
            with self.assertRaises(ValueError):LargeCardinalityIntent(badq,4096)
        class Other:
            version=w.version
        r=self.call(Other(),q);self.assertFalse(r.independently_certified)
        # Unknown typed role may fail after setup work; conservative grant.
        unknown=self.call(w,replace(q,roles=q.roles+('zz_unknown',)),cap=3000);self.assertEqual(unknown.reason,'invalid_extraction');self.assertEqual(unknown.charged,1000);self.assertIsNone(unknown.query_view)
        # Resource cap from existing resource hint, not physical authorization.
        r=self.call(w,q,cap=1000000,resources=ResourceHint(q.owner,q.generation,0,0));self.assertEqual(r.effective_budget,0);self.assertEqual(r.charged,0)
    def test_valid_foreign_views_including_zero(self):
        w,q,spec=self.fixture();eb=A._shape(10**8,4096)
        foreign_requests=(replace(q,subjects=('empty',)),replace(q,roles=q.roles[:-1]),replace(q,depth=2),replace(q,domain_dispatch=not q.domain_dispatch),replace(q,subjects=tuple(reversed(q.subjects))))
        for fq in foreign_requests:
            foreign=self.extract(w,fq,eb,owner=q.owner);self.assertTrue(foreign.complete);self.assertTrue(self.verify(w,foreign,eb,owner=q.owner).ok)
            with patch.object(A,'extract_view',return_value=foreign),patch.object(A,'large_cardinality_witness',side_effect=AssertionError('foreign view reached solver')):
                r=self.call(w,q);self.assertFalse(r.independently_certified);self.assertEqual(r.reason,'foreign_requested_view');self.assertIsNone(r.result);self.assertIsNone(r.query_view);self.assertIsNone(r.view_digest)
        # Request itself has a complete current zero-row result, but a
        # different complete empty seed is still a foreign requested view.
        zero=replace(q,subjects=('empty',));r=self.call(w,zero);self.assertTrue(r.independently_certified);self.assertEqual(r.result.cardinality,0);self.assertEqual(tuple(x.subject for x in r.query_view.seeds),('empty',))
        zero_other=replace(zero,subjects=('z',));foreign=self.extract(w,zero_other,eb,owner=q.owner);self.assertTrue(foreign.complete);self.assertFalse(foreign.edges)
        with patch.object(A,'extract_view',return_value=foreign):
            rr=self.call(w,zero);self.assertEqual(rr.reason,'foreign_requested_view');self.assertIsNone(rr.query_view);self.assertFalse(rr.independently_certified)
        real=self.extract(w,q,eb,owner=q.owner)
        # Same request metadata, incomplete slot/row evidence: independent
        # verifier, not just request matching, must reject.
        tamper=replace(real,edges=real.edges[:-1]);self.assertTrue(A.matches_direct_view_request(tamper,q,q.expected_scope_version))
        with patch.object(A,'extract_view',return_value=tamper):
            rr=self.call(w,q);self.assertFalse(rr.independently_certified);self.assertIsNone(rr.result);self.assertIsNone(rr.query_view)
    def test_result_pins_and_unadmitted_native(self):
        w,q,spec=self.fixture();r=self.call(w,q);self.assertTrue(r.independently_certified)
        for forged in (replace(r.result,scope_version='foreign'),replace(r.result,mode='foreign'),replace(r.result,budget=r.result.budget+1),replace(r.result,epistemic_kind='fact')):
            with patch.object(A,'large_cardinality_witness',return_value=forged):
                rr=self.call(w,q);self.assertEqual(rr.reason,'foreign_cardinality_result');self.assertFalse(rr.independently_certified);self.assertIsNone(rr.result);self.assertIsNone(rr.audit_receipt)
        from .stock_resource import intent_fingerprint
        with self.assertRaises(ValueError):intent_fingerprint(LargeCardinalityIntent(q,4096))
        fast=dispatch_fast(w,LargeCardinalityIntent(q,4096),budget=10**8,hkb_binding=self.binding)
        self.assertEqual(fast,r)

if __name__=='__main__':unittest.main()
