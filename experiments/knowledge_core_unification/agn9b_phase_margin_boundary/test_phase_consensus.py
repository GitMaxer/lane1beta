import unittest,numpy as np
from phase_consensus import consensus,simplex_minimum
from receptor import DIM
from consolidation import matrix
class TestConsensus(unittest.TestCase):
 def test_opposition(self):
  r=np.zeros((4,DIM));r[0,0]=1
  d,s=consensus([r,-r],np.empty((DIM,0)),.8)
  self.assertEqual(d.norm,0);self.assertTrue(s['abstained'])
 def test_orthogonal(self):
  r=np.zeros((4,DIM));r[0,0]=1;b=np.zeros_like(r);b[1,1]=1
  d,s=consensus([r,b],np.empty((DIM,0)),.8)
  self.assertGreater(s['minimum_alignment'],0);self.assertGreater(d.norm,0)
 def test_protect(self):
  r=np.zeros((4,DIM));r[0,0]=1;r[1,1]=.5;b=r.copy()
  p=np.eye(DIM)[:,:1];d,s=consensus([r,b],p,.8)
  self.assertLess(np.linalg.norm(matrix(d)@p),1e-10)
 def test_simplex(self):
  w=simplex_minimum(np.eye(4));np.testing.assert_allclose(w,np.full(4,.25))
if __name__=='__main__':unittest.main()
