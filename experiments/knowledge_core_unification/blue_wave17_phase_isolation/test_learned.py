import unittest
import numpy as np
from .learned import learn,apply,metrics,BLOCKS,random_projectors

class LearnedTests(unittest.TestCase):
 def test_exact_complement_rank_and_fit_energy(self):
  rng=np.random.default_rng(11971);x=rng.normal(size=(8,516));y=rng.normal(size=(8,516));ps=learn(x,y);a=apply(x,ps,True);b=apply(x,ps,False);np.testing.assert_allclose(a+b,x,atol=1e-12);np.testing.assert_allclose(a@b.T,0,atol=1e-10)
  self.assertGreaterEqual(metrics(x,y,ps)['joint_energy']+1e-10,metrics(x,y,random_projectors(11981))['joint_energy'])
  self.assertEqual(sum(round(np.trace(p))for p in ps),258)
 def test_zero_and_bad_shape(self):
  with self.assertRaises(ValueError):learn(np.ones((4,515)),np.ones((4,515)))
  ps=learn(np.ones((2,516)),np.ones((2,516)));np.testing.assert_array_equal(apply(np.zeros(516),ps,True),np.zeros(516))

if __name__=='__main__':unittest.main()
