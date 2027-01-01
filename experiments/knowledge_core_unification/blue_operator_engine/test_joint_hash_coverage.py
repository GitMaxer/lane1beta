import unittest
import numpy as np
from .joint_hash_coverage import *
from .tensor_sketch import TensorSketch
class JointCoverageTests(unittest.TestCase):
    def test_exact_independent_uniform_ceiling(self):
        z=uniform_independent(1);m=structural(z);self.assertTrue(z.injective);self.assertEqual(m['min_coverage'],64);self.assertEqual(m['sum_cv2'],0.)
        self.assertEqual([x['histogram'][0]for x in m['edges'].values()],[9,6,6,16]);self.assertEqual(m['total_colliding_pairs'],64*(36+15+15+120))
    def test_shared_layout_exact_constraints_and_determinism(self):
        a,p=constrained_shared(183,steps=128,structured_start=True);b,q=constrained_shared(183,steps=128,structured_start=True);self.assertEqual(a.pin,b.pin);self.assertEqual(p,q);self.assertTrue(a.shared and a.injective);self.assertEqual(structural(a)['min_coverage'],64);self.assertLessEqual(tuple(p['final']),tuple(p['initial']))
        self.assertFalse(a.maps[0][0].flags.writeable)
    def test_same_fixed_signs_storage_and_outer(self):
        old={n:TensorSketch.create(a,b,64,j+50)for j,(n,(a,b))in enumerate(SPEC.items())};z=uniform_independent(1);new=z.apply_stock_signs(old)
        self.assertEqual(sum(v.nbytes for v in new.values()),1872);self.assertEqual(sum(v.nbytes for v in old.values()),1872)
        r=np.random.default_rng(77)
        for n,t in new.items():
            np.testing.assert_array_equal(t.left_sign,old[n].left_sign);np.testing.assert_array_equal(t.right_sign,old[n].right_sign);a,b=r.normal(size=len(t.left_hash)),r.normal(size=len(t.right_hash));np.testing.assert_allclose(t.bind(a,b,'dense'),t.bind(a,b,'outer'),rtol=0,atol=1e-12)
    def test_random_sets_abc_always_uniform(self):
        for shared in (False,True):
            z=random_layout(4,shared);self.assertTrue(z.injective);self.assertEqual(structural(z)['edges']['abc']['histogram'],[16]*64)
if __name__=='__main__':unittest.main()
