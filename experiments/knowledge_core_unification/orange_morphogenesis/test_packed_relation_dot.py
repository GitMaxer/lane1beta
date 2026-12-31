import unittest
from unittest.mock import patch
import numpy as np
from .packed_relation_dot import packed_integer_dot
from .typed_semantic_microzone import RelationAtlas
class TestPackedDot(unittest.TestCase):
    def test_exact_signed_and_partial_bits(self):
        a=RelationAtlas(tuple(map(str,range(8195))),('r',),341,1027,packed=True);g=np.random.default_rng(42)
        for start,stop in ((0,1),(3,17),(5,64),(70,512),(512,1027),(0,1024)):
            for q in (g.integers(-63,64,stop-start,dtype=np.int32), np.full(stop-start,-5,np.int32),np.zeros(stop-start,np.int32)):
                ref=a.key_rows(slice(None),start,stop).astype(np.float32)@q.astype(np.float32);got=packed_integer_dot(a,q,start,stop)
                self.assertTrue(np.array_equal(ref,got))
                if stop-start<100:
                    with patch.object(np,'bitwise_count',None,create=True):self.assertTrue(np.array_equal(ref,packed_integer_dot(a,q,start,stop)))
        with self.assertRaises(ValueError):packed_integer_dot(a,np.full(1027,2**20,np.int32))
        with self.assertRaises(ValueError):packed_integer_dot(a,np.full(1027,np.iinfo(np.int64).min,np.int64))
