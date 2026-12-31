import unittest
import numpy as np
from .wave18_hard_class_control import paired_directions,audit,SOURCE

class HardClass(unittest.TestCase):
    def test_pinned_source(self):
        r=audit(SOURCE.read_bytes())
        self.assertEqual(len(r['panels']),2)
        for p in r['panels']:
            self.assertEqual((p['visible_tuples'],p['held_tuples'],p['distinct_soft_directions_at_1e_10']),(27,9,3))
            self.assertEqual(p['source_class_counts'],[9,9,9])
            self.assertLess(p['max_soft_hard_l2'],1e-12)
            self.assertLess(p['max_held_l2'],1e-12)
            self.assertLess(p['max_gram_difference'],1e-12)
            self.assertEqual(p['native_ticks'],0)
        with self.assertRaises(ValueError):audit(SOURCE.read_bytes()+b' ')
    def test_refusal_and_distinct_soft(self):
        basis=np.eye(64)[:3]
        for p in ([1/3]*3,[.5,.5,0]):self.assertIsNone(paired_directions(p,basis))
        for p in ([.4,.4,.4],[float('nan'),1,0],[-.1,.7,.4]):
            with self.assertRaises(ValueError):paired_directions(p,basis)
        with self.assertRaises(ValueError):paired_directions([1,0,0],2*basis)
        a,h,k=paired_directions([.8,.15,.05],basis)
        self.assertEqual(k,0);self.assertGreater(np.linalg.norm(a-h),1e-3)
        self.assertAlmostEqual(np.linalg.norm(a),1);self.assertAlmostEqual(np.linalg.norm(h),1)
