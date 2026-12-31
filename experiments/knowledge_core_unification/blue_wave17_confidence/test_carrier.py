import unittest
import numpy as np
from .carrier import basis,tangent,transmit,recover
from ..blue_distributed_tangent.gram_sham import compile_sham,interact,unit

class CarrierTests(unittest.TestCase):
 def test_radial_identifiability_and_exact_zero(self):
  x=np.random.default_rng(11611).normal(size=64);b=basis(11617);p=np.array([.8,.1,.1]);q=np.array([.6,.2,.2]);a=transmit(x,b,p)[1];c=transmit(x,b,q)[1]
  self.assertGreater(np.linalg.norm(a-c),.01);np.testing.assert_allclose(recover(x,b,a),p,atol=1e-12);np.testing.assert_allclose(recover(x,b,c),q,atol=1e-12)
  self.assertTrue(np.array_equal(transmit(x,b,np.ones(3)/3)[1],x))
 def test_full_gram_preserved_variable_doses(self):
  rng=np.random.default_rng(11621);x=rng.normal(size=(20,64));b=basis(11633);rot,_,_=compile_sham(x,11657);p=rng.dirichlet(np.ones(3),len(x));a=np.stack([transmit(q,b,r)[1]for q,r in zip(x,p)]);c=np.stack([transmit(q,rot@b,r)[1]for q,r in zip(x,p)]);np.testing.assert_allclose(a@a.T,c@c.T,rtol=0,atol=1e-10)
  self.assertGreater(np.max(abs(a-c)),.01)
 def test_degenerate_basis_and_wrong_delivered_refuse(self):
  b=basis(11677);p=(.8,.1,.1);self.assertEqual(transmit(b[:,0],b,p)[0],'degenerate_cue_tangent')
  x=np.random.default_rng(11681).normal(size=64);a=transmit(x,b,p)[1];self.assertIsNone(recover(x,b,a*1.1));self.assertIsNone(recover(x,b,np.roll(a,1)))

if __name__=='__main__':unittest.main()
