import unittest
import numpy as np
from .binding import learn,transposition,encode_pair,swap,Parse

class BindingTests(unittest.TestCase):
    def test_learned_order_and_unequal_span(self):
        x=(11,1,2,70,80,3,99,51);y=(11,3,70,80,1,2,99,51)
        self.assertEqual(transposition(x,y),(1,3,5,6))
        s=learn([(x,y),(y,x)])
        p=s.parse(x)
        self.assertEqual(p.swap(),y)
        for d in (64,256,512):
            v=encode_pair(p,d,11)
            np.testing.assert_array_equal(swap(swap(v,d,11),d,11),v)
            np.testing.assert_array_equal(swap(v,d,11),encode_pair(s.parse(y),d,11))
    def test_ambiguity_and_novel_template(self):
        x=(11,1,70,80,3,99,51);y=(11,3,70,80,1,99,51)
        s=learn([(x,y)])
        self.assertIsNone(s.parse(x+x,strict=False))
        z=x[:-1]+(61,)
        self.assertIsNone(s.parse(z))
        self.assertIsNone(s.parse(z,strict=False))
        self.assertIsNotNone(s.parse(z,strict=False,hardened=False))
    def test_shuffled_nontransposition_rejected(self):
        self.assertIsNone(learn([((1,2,3,4),(1,3,2,9))]))

class MemoryTests(unittest.TestCase):
    def test_candidate_memory_evidence_and_no_rewrite(self):
        from .binding import SpanMemory
        x=(11,1,70,80,3,99,51);y=(11,3,70,80,1,99,51)
        s=learn([(x,y)])
        old=SpanMemory()
        m=old.acquire(s,[(x,y)],"source-a")
        self.assertNotEqual(old.digest,m.digest)
        self.assertFalse(old.known((1,)))
        self.assertTrue(m.known((1,)))
        with self.assertRaises(ValueError): m.acquire(s,[(x,y)],"source-a")
        with self.assertRaises(ValueError): m.acquire(s,[(y,x)],"renamed-source")
        with self.assertRaises(ValueError): m.acquire(s,[(x,(1,2,3))],"source-b")
