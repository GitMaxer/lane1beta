import unittest,numpy as np
from distribution_credit import probability,overlap_score,gradient_probability,acquire_distribution
from test_pair_local import rec
from consolidation import Memory
class Dist(unittest.TestCase):
 def test_interval_overlap(self):
  p=np.array([[.8,.2,.9],[.3,.7,.8],[.6,.6,.1],[.1,.2,0.]])
  np.testing.assert_allclose(overlap_score(p),[.3,-.4,0.])
 def test_gaussian_and_gate(self):
  p,d=probability(np.array([0.,0.,1.]),np.array([1.,1.,0.]),np.array([1,0,1]));np.testing.assert_allclose(p,[.5,0,1]);np.testing.assert_allclose(d,[1/np.sqrt(2*np.pi),0,0])
 def test_no_unwitnessed_gradient(self):
  p=np.array([[.8,.3],[.3,.2],[.6,.7],[.1,.1]]);g=gradient_probability(p,np.array([1,0]));self.assertTrue(np.all(g[:,1]==0));self.assertGreater(np.linalg.norm(g[:,0]),0)
 def test_no_fake_events(self):
  a=rec([-.01,-.02],[0,0]);b=rec([-.02,-.01],[0,0]);a['expected_margin']=a['margin'];a['expected_sd']=a['sd'];b['expected_margin']=b['margin'];b['expected_sd']=b['sd'];p=[dict(phase=1,zones={0:(a,b)})]*2;d,r=acquire_distribution(p,[Memory.empty(2)]);self.assertEqual(d[0].norm,0.)
if __name__=='__main__':unittest.main()
