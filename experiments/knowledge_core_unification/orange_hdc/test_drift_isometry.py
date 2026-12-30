import unittest
import numpy as np
from drift_isometry import fit,norm,mean_rotation
class Test(unittest.TestCase):
 def test_exact_plane_and_complement(self):
  a=np.eye(8)[:3];b=a.copy();b[0]=[0,1,0,0,0,0,0,0];b[1]=[-1,0,0,0,0,0,0,0];m=fit(a,b);np.testing.assert_allclose(m(a),b,atol=1e-12);np.testing.assert_array_equal(m(np.eye(8)[7]),np.eye(8)[7]);q=mean_rotation(a,b);np.testing.assert_allclose(q(norm(a.mean(0))),norm(b.mean(0)),atol=1e-12)
 def test_gram_mismatch_cannot_be_exact(self):
  a=np.eye(8)[:3];b=a.copy();b[0]=norm(b[0]+b[1]);m=fit(a,b);y=m(a);np.testing.assert_allclose(y@y.T,a@a.T,atol=1e-12);self.assertGreater(np.max(abs(y-b)),.1)
