import unittest
from dataclasses import replace
import numpy as np
from ziwago.core import harmonic_microzones as h
from .harmonic_sparse_postings import HarmonicSparsePostings
class TestSparsePostings(unittest.TestCase):
    def test_exact_ties_alias_and_source(self):
        rng=np.random.default_rng(407);B=np.argsort(rng.random((64,8,256)),axis=-1)[...,:5].astype(np.uint8);B[1]=B[0];ids=tuple(map(int,rng.permutation(np.arange(64)+17)));t=h.NativeMicrozoneTable(ids,B,h.encode(B));o=HarmonicSparsePostings(t,source_generation='a'*64);p=o.pin();sort=np.argsort(ids)
        for q in B[:10]:
            s=o.scores(q,expected_index=p,expected_source='a'*64);truth=h.sparse_overlap(q,B[sort]).sum(-1);np.testing.assert_array_equal(s,truth)
            r=o.topk(q,5,expected_index=p,expected_source='a'*64);ix=np.lexsort((np.asarray(ids)[sort],-truth))[:5];self.assertEqual(r.token_ids,tuple(np.asarray(ids)[sort][ix]));self.assertTrue(o.verify(r,q,expected_index=p,expected_source='a'*64));self.assertFalse(o.verify(replace(r,execution_permitted=0),q,expected_index=p,expected_source='a'*64))
        q=B[0].copy();B[:]=0 # prepared source independent
        self.assertEqual(o.topk(q,2,expected_index=p,expected_source='a'*64).scores,(40,40))
        with self.assertRaises(ValueError):o.scores(q,expected_index=p,expected_source='b'*64)
    def test_duplicate_token_refused(self):
        B=np.tile(np.arange(5,dtype=np.uint8),(2,8,1));t=h.NativeMicrozoneTable((1,1),B,h.encode(B))
        with self.assertRaises(ValueError):HarmonicSparsePostings(t,source_generation='a'*64)
