import unittest
import numpy as np
import experiment_a30 as m
class Tests(unittest.TestCase):
 def test_partial(self):
  r=np.random.default_rng(42);x=r.normal(size=(80,12));y=np.arange(80)%4;b=r.normal(size=(12,12));z=np.arange(12)%4;G,g=m.stats(x,y,4);B,h=m.stats(b,z,4);a=m.fitld(G+B,g+h);C,c=m.stats(np.r_[x,b],np.r_[y,z],4);np.testing.assert_allclose(a,m.fitld(C,c),atol=1e-12);self.assertEqual(m.features(np.zeros((2,3072),np.uint8)).shape,(2,248))
 def test_gate(self):
  p=np.array([[.9,.1],[.9,.1],[.9,.1]]);f=np.array([[.9,.1],[.9,.1],[.9,.1]]);a,_,_=m.measure(p,f,np.array([0,0,2]),np.array([0,2,4]),np.array([0,1]),np.array([0,1]),np.array([0,1,0,1,2]),(.5,.95));self.assertEqual(a['partial_correct'],1);self.assertEqual(a['unknown_parent_false_accept'],1);self.assertEqual(a['unknown_leaf_false_accept'],0)
if __name__=='__main__':unittest.main()
