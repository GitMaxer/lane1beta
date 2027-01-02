import unittest,numpy as np
from context_guard import orthonormal_union
from contrast_credit import conditioned_map
from receptor import DIM
class Guard(unittest.TestCase):
 def test_no_context_change_in_correction(self):
  x=np.eye(DIM);p,k=orthonormal_union(x[:1].T,[x[0]+x[2],x[2]]);self.assertEqual(k,1);np.testing.assert_allclose(p.T@p,np.eye(2),atol=1e-12)
  g,_=conditioned_map([(x[0]+x[1]+x[2],np.array([.5,-.5]))],p,2);np.testing.assert_allclose(g@(x[0]+x[2]),0,atol=1e-12);self.assertGreater(np.linalg.norm(g@x[1]),0)
if __name__=='__main__':unittest.main()
