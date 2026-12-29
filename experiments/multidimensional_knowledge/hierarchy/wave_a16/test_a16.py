import unittest,numpy as np
from experiment_a16 import ridge_fit,ridge_update,ridge_replay,composition,cut
class Test(unittest.TestCase):
 def test_partial_exact(self):
  r=np.random.default_rng(1);x=r.normal(size=(12,7));y=r.integers(0,2,size=(12,3));b=r.normal(size=(2,7));v=r.integers(0,2,size=(2,3));G,z,W=ridge_fit(x,y);ng,nb,nw=ridge_update(G,z,W,b,v,[0,2]);self.assertTrue(np.array_equal(nw[1],W[1]));self.assertTrue(np.allclose(nw,ridge_replay(x,y,b,v,[0,2]),atol=1e-12));self.assertTrue(np.array_equal(ng[1],G[1]));self.assertTrue(np.array_equal(nb[1],z[1]))
 def test_composition_no_oracle(self):
  m=np.array([[a,b,c]for a in (0,1)for b in (0,1)for c in (0,1)]);bits,c,p=composition(np.array([[.8,.2,.9]]),m);self.assertEqual(c[0],5);self.assertTrue(np.array_equal(bits,[[1,0,1]]));self.assertAlmostEqual(p[0],.576)
 def test_unknown_not_accepted(self):
  scores=(np.zeros((2,3)),np.array([0,2]),np.array([0,2]),np.array([.8,.99]));t,fa=cut(scores,np.array([0,2]),np.array([0,1]));self.assertEqual(fa,0);self.assertLessEqual(t,.8)
if __name__=='__main__':unittest.main()
