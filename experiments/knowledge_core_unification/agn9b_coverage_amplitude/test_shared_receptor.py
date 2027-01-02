import unittest,numpy as np
from receptor import DIM,Receiver
from shared_receptor import carrier,fit_shared,transport,match_global,loss_grad
from consolidation import matrix
class TestShared(unittest.TestCase):
 def setUp(self):
  self.B=carrier(np.eye(4,64));f=np.eye(DIM)[0];self.rows=[(self.B,f,np.empty((4,0)),np.ones(4),np.ones(4),np.array([.1,-.1,0.,0.]))]
 def test_fit(self):
  d,r=fit_shared(self.rows,.8);self.assertLess(r['rank_loss'],r['initial_loss']);self.assertLessEqual(d.norm,.4+1e-10)
 def test_transport(self):
  d,_=fit_shared(self.rows,.8);f=np.eye(DIM)[0];np.testing.assert_allclose(transport(d,self.B).respond(f),self.B@d.respond(f))
 def test_norm(self):
  d,_=fit_shared(self.rows,.8);a=transport(d,self.B);ms,n,c=match_global([a],[a.scaled(.5)]);self.assertAlmostEqual(ms[0][0].norm,ms[1][0].norm)
 def test_gradient(self):
  rng=np.random.default_rng(7);m=rng.normal(size=(64,DIM))*.001;v=rng.normal(size=m.shape);l,g=loss_grad(m,self.rows);lp,_=loss_grad(m+1e-6*v,self.rows);lm,_=loss_grad(m-1e-6*v,self.rows);self.assertAlmostEqual((lp-lm)/2e-6,np.sum(g*v),places=7)
if __name__=='__main__':unittest.main()
