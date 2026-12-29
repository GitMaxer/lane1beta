import unittest,numpy as np
from experiment_a28 import geometry,rff,D
class Test(unittest.TestCase):
 def test_exact_identity_geometry(self):
  r=np.random.default_rng(1);x=r.normal(size=(8,15,D));y=r.integers(2,size=(8,3));a=geometry(x,x,y);self.assertAlmostEqual(a['same_source_cos_mae'],0);self.assertEqual(a['raw_top5_overlap'],1)
 def test_rff_identity(self):
  r=np.random.default_rng(1);x=r.normal(size=(3,15,D));w=r.normal(size=(D,16));z=rff(x,w,12);self.assertTrue(np.allclose(np.sum(z*z,axis=-1),1))
if __name__=='__main__':unittest.main()
