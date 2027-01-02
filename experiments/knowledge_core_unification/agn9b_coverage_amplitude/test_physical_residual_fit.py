import unittest,numpy as np
from physical_residual_fit import fit,loss_gradient
from receptor import DIM
from consolidation import matrix
class TestFit(unittest.TestCase):
 def setUp(self):
  self.f=np.eye(DIM)[0];self.Q=np.empty((4,0));self.s=np.ones(4);self.w=np.ones(4);self.t=np.array([.1,-.1,0.,0.]);self.rows=[(self.f,self.Q,self.s,self.w,self.t)]
 def test_loss(self):
  d,r=fit(self.rows,np.empty((DIM,0)),4,.8)
  self.assertLess(r['rank_loss'],r['initial_loss']);self.assertLessEqual(d.norm,.4+1e-10)
 def test_protect(self):
  d,r=fit(self.rows,self.f[:,None],4,.8);self.assertLess(np.linalg.norm(matrix(d)@self.f),1e-10)
 def test_finite_gradient(self):
  rng=np.random.default_rng(1);m=rng.normal(size=(4,DIM))*.01;d=rng.normal(size=m.shape);l,g=loss_gradient(m,self.rows);lp,_=loss_gradient(m+1e-6*d,self.rows);lm,_=loss_gradient(m-1e-6*d,self.rows)
  self.assertAlmostEqual((lp-lm)/2e-6,np.sum(g*d),places=7)
 def test_no_data(self):
  d,r=fit([],np.empty((DIM,0)),4,.9);self.assertEqual(d.norm,0)
if __name__=='__main__':unittest.main()
