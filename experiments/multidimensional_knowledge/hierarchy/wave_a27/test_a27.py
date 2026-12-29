import unittest,numpy as np
from experiment_a27 import rff,geometry,world,D
class Test(unittest.TestCase):
 def test_rff_identity(self):
  r=np.random.default_rng(1);x=r.normal(size=(8,D));w=r.normal(size=(D,24));z=rff(x,w,12);self.assertTrue(np.allclose(np.sum(z*z,axis=1),1));self.assertTrue(np.array_equal(z,rff(x,w,12)))
 def test_role_swap_and_geometry_identity(self):
  _,pair=world(1,False);x,z,a=pair(16,'role_swap',raw=True);g,_=geometry(lambda x:x,{'role':(x,z)});self.assertAlmostEqual(g['role']['cosine_mae'],0);self.assertEqual(g['role']['raw_top5_overlap'],1)
if __name__=='__main__':unittest.main()
