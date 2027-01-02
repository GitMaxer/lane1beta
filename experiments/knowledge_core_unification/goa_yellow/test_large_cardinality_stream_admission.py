"""Exact optional digest-mode admission; no shared property/default changes."""
import unittest
from dataclasses import replace
from unittest.mock import patch
from . import large_cardinality_admission as A,view_digest_stream as S
from .extraction import GraphView
from .cognitive_menu import dispatch,LargeCardinalityIntent,ResourceHint
from .hkb_direct import bind_hkb_read
from .test_grouped_fact_masks import load_actual
from .benchmark_large_cardinality_admission import fixture
from .test_view_digest_stream import rename_fixture
from .fast_menu import dispatch as fast_dispatch

class TestLargeCardinalityStreamAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.Request=r;cls.extract=staticmethod(e);cls.verify=staticmethod(v);cls.binding=bind_hkb_read(h.read)
    def fixture(self,n=1024,prefix=1,family='functional_pair'):
        w,q,spec=fixture(self.h,self.Request,n,family,581137);return rename_fixture(self.h,w,q,prefix)
    def call(self,w,q,rows,mode,cap=10**8,**opts):return dispatch(w,LargeCardinalityIntent(q,rows,digest_mode=mode),budget=cap,**({'hkb_binding':self.binding}|opts))
    def test_exact_public_modes_and_default(self):
        for n,prefix,f in ((8,65536,'source_rich'),(128,8192,'source_rich'),(4096,1,'functional_pair'),(4096,1,'source_rich')):
            w,q=self.fixture(n,prefix,f);legacy=self.call(w,q,n,'legacy');self.assertTrue(legacy.independently_certified)
            with patch.object(S,'stream_view_digest',side_effect=AssertionError('legacy default used streaming')):
                default=dispatch(w,LargeCardinalityIntent(q,n),budget=10**8,hkb_binding=self.binding)
            self.assertEqual(default,legacy)
            # Streaming path cannot silently rerun aggregate property.
            with patch.object(GraphView,'view_digest',property(lambda _:(_ for _ in ()).throw(AssertionError('legacy digest used in streaming')))):
                streaming=self.call(w,q,n,'streaming')
            self.assertEqual(streaming,legacy);self.assertEqual(streaming.view_digest,legacy.query_view.view_digest)
            # Existing legacy query view property remains unchanged.
            self.assertEqual(fast_dispatch(w,LargeCardinalityIntent(q,n,digest_mode='streaming'),budget=10**8,hkb_binding=self.binding),legacy)
    def test_cap_partial_zero_and_current_binding(self):
        w,q=self.fixture(1024,1);reference=self.call(w,q,1024,'legacy');self.assertTrue(reference.independently_certified)
        for rows,cap in ((1024,0),(1024,32),(1024,reference.charged-1),(1024,reference.charged),(1023,10**8)):
            legacy=self.call(w,q,rows,'legacy',cap);stream=self.call(w,q,rows,'streaming',cap);self.assertEqual(stream,legacy);self.assertLessEqual(stream.charged,cap)
        for opts in ({'hkb_binding':None},{'hkb_binding':replace(self.binding)},{'audit_mode':'legacy_shape'},{'build_mode':'grouped'},{'navigation':object()},{'resources':ResourceHint(q.owner,q.generation,0,0)}):
            with patch.object(S,'stream_view_digest',side_effect=AssertionError('refusal computed digest')):
                a=self.call(w,q,1024,'legacy',**opts);b=self.call(w,q,1024,'streaming',**opts)
            self.assertEqual(a,b);self.assertFalse(b.independently_certified);self.assertIsNone(b.view_digest)
        zero=replace(q,subjects=(next(x for x in w.entities if x.endswith('empty')),));a=self.call(w,zero,1024,'legacy');b=self.call(w,zero,1024,'streaming');self.assertEqual(a,b);self.assertTrue(b.independently_certified);self.assertEqual(b.result.cardinality,0)
        stale=replace(q,expected_scope_version='other');self.assertEqual(self.call(w,stale,1024,'legacy'),self.call(w,stale,1024,'streaming'))
    def test_foreign_and_incomplete_never_digest(self):
        w,q=self.fixture(1024,1);eb=A._shape(10**8,1024);foreign=self.extract(w,replace(q,subjects=(next(x for x in w.entities if x.endswith('empty')),)),eb,owner=q.owner)
        self.assertTrue(foreign.complete);self.assertTrue(self.verify(w,foreign,eb,owner=q.owner).ok)
        actual=self.extract(w,q,eb,owner=q.owner);self.assertTrue(actual.complete)
        for view in (foreign,replace(actual,edges=actual.edges[:-1]),replace(actual,complete=False)):
            with patch.object(A,'extract_view',return_value=view),patch.object(S,'stream_view_digest',side_effect=AssertionError('unverified streaming')),patch.object(GraphView,'view_digest',property(lambda _:(_ for _ in ()).throw(AssertionError('unverified legacy')))):
                a=self.call(w,q,1024,'legacy');b=self.call(w,q,1024,'streaming')
            self.assertEqual(a,b);self.assertFalse(b.independently_certified);self.assertIsNone(b.query_view);self.assertIsNone(b.view_digest)
    def test_mode_enum_native_unadmitted_and_fault(self):
        w,q=self.fixture(16,1)
        class OtherString(str):pass
        for m in (None,False,0,'auto','record_chunks','lazy_fields',OtherString('streaming')):
            with self.assertRaises(ValueError):LargeCardinalityIntent(q,16,digest_mode=m)
        from .stock_resource import intent_fingerprint
        for mode in A.DIGEST_MODES:
            with self.assertRaises(ValueError):intent_fingerprint(LargeCardinalityIntent(q,16,digest_mode=mode))
        good=self.call(w,q,16,'legacy');self.assertTrue(good.independently_certified)
        with patch.object(S,'stream_view_digest',side_effect=ValueError('bad serializer')),patch.object(GraphView,'view_digest',property(lambda _:(_ for _ in ()).throw(AssertionError('fallback')))):
            refused=self.call(w,q,16,'streaming')
        self.assertEqual(refused.reason,'streaming_digest_unavailable');self.assertFalse(refused.independently_certified);self.assertEqual(refused.work,good.work)
        self.assertIsNone(refused.result);self.assertIsNone(refused.query_view);self.assertIsNone(refused.view_digest);self.assertIsNone(refused.audit_receipt);self.assertIsNone(refused.view_verification)
        for malformed in (None, '', 'F'*64, 'z'*64, '0'*63):
            with patch.object(S,'stream_view_digest',return_value=malformed),patch.object(GraphView,'view_digest',property(lambda _:(_ for _ in ()).throw(AssertionError('fallback')))):
                denied=self.call(w,q,16,'streaming')
            self.assertEqual(denied,refused)

if __name__=='__main__':unittest.main()
