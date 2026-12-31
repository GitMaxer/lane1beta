import unittest
import numpy as np
from .wave22_discriminative_credit import transform
from .wave22_resonator import codes,generate,solve
from .wave22_resonator_hybrid import hybrid
from .wave22_bridge import learn_operator

class Credit(unittest.TestCase):
    def test_exact_norm_own_alignment_and_angle(self):
        v=np.array([.7,.6,.2,.1,.3]);own=np.array([1.,0,0,0,0]);foreign=np.array([.5,1.,0,0,0])
        x,ang,status=transform(v,own,foreign);y,bang,bst=transform(v,own,foreign,rng=np.random.default_rng(42))
        self.assertEqual(status,'discriminative');self.assertEqual(bst,'discriminative')
        self.assertAlmostEqual(np.linalg.norm(x),np.linalg.norm(v),places=12)
        self.assertAlmostEqual(np.linalg.norm(y),np.linalg.norm(v),places=12)
        self.assertGreaterEqual(x@own,v@own);self.assertAlmostEqual(x@own,y@own,places=12)
        self.assertAlmostEqual(ang,bang,places=12);self.assertAlmostEqual(x@v,y@v,places=12)
    def test_foreign_alignment_absent(self):
        v=np.array([1.,0,0,0]);a=np.eye(4)[0];b=np.eye(4)[1]
        z,ang,status=transform(v,a,b);np.testing.assert_array_equal(z,v);self.assertEqual(ang,0.)
    def test_collinear_refusal(self):
        v=np.array([1.,1,0,0]);a=np.eye(4)[0];z,ang,status=transform(v,a,a);np.testing.assert_array_equal(z,v)
        self.assertEqual(status,'no_foreign_residual')

class Bridge(unittest.TestCase):
    def test_identified_permutation_and_stochastic(self):
        A=np.eye(3);B=np.array([[.7,.3,0],[0,.8,.2],[.4,0,.6]])
        P=learn_operator(A,B,np.ones(3));np.testing.assert_allclose(P,B,atol=1e-10)
    def test_unidentified_row_stays_prior(self):
        A=np.eye(3)[[0,1]];B=np.eye(3)[[1,2]];P=learn_operator(A,B,np.ones(2))
        np.testing.assert_allclose(P[2],np.ones(3)/3,atol=1e-10)

class Factorization(unittest.TestCase):
    def test_matched_dot_budget(self):
        rng=np.random.default_rng(42);B=codes(rng,3,8,128);ids,z,c=generate(rng,B,12,.1,.2)
        a=solve(B,z,c,.2,'resonator',42);b=solve(B,z,c,.2,'coordinate',42);self.assertEqual(a[2],b[2])
        h=hybrid(B,z,c,.2,42);self.assertLessEqual(h[2],a[2]);self.assertEqual(h[0].shape,ids.shape)
if __name__=='__main__':unittest.main()
