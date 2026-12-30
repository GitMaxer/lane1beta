import unittest
import numpy as np
from compact_skew_operator_v34 import *
from skew_role_operator_v33 import polar_skew
from local_identity_geometry_v29 import unit,project
class Test(unittest.TestCase):
 def test_pair_exact(self):
  x=np.random.default_rng(42).normal(size=(8,64));p=PairOperator();self.assertTrue(np.array_equal(p.apply(x),x@base_operator().T))
 def test_actual_rank_bound_and_parity(self):
  rng=np.random.default_rng(133);a=np.stack([unit(x)for x in rng.normal(size=(4,64))]);d=np.stack([project(x,y)for x,y in zip(rng.normal(size=(4,64)),a)]);j,_=polar_skew(base_operator(),a,d);c=Compact(j,16);s=SkewCompact(j,16);x=rng.normal(size=(16,64));self.assertLess(np.max(np.abs(c.apply(x)-x@j.T)),1e-11);self.assertLess(np.max(np.abs(s.apply(x)-x@j.T)),1e-11);self.assertEqual(c.receipt['compact_reserved_coefficients'],2048);self.assertEqual(s.receipt['compact_reserved_coefficients'],1144);self.assertLessEqual(s.rank,16)
 def test_fixed_zero_rank(self):
  s=SkewCompact(base_operator(),16);self.assertEqual(s.rank,0);x=np.random.default_rng(42).normal(size=(8,64));self.assertTrue(np.array_equal(s.apply(x),x@base_operator().T))
 def test_refuse_nonorthogonal_or_rank_cap(self):
  with self.assertRaises((ValueError,RuntimeError)):SkewCompact(base_operator()+np.eye(64),16)
  j=base_operator();other=-j
  with self.assertRaises((ValueError,RuntimeError)):SkewCompact(other,16)
if __name__=='__main__':unittest.main()
