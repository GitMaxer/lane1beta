import unittest,torch
from w_credit import proposals
class GuardTest(unittest.TestCase):
 def setUp(self):
  self.x=torch.tensor([1.,2.,3.,4.]);self.d=torch.tensor([1.,-1.,0.,0.]);self.r=torch.tensor([.1,2.,3.,4.]);self.rand=torch.tensor([.2,.3,-.4,.8],dtype=torch.float64)
 def test_orthogonality_norm(self):
  g,s,m=proposals(self.x,self.r,self.d,self.rand);self.assertTrue(m['accepted']);self.assertAlmostEqual(float(g@self.d),0.,places=6);self.assertAlmostEqual(float(g.norm()),float(self.x.norm()),places=5);self.assertAlmostEqual(float(s.norm()),float(self.x.norm()),places=5);self.assertAlmostEqual(float(g@self.x),float(s@self.x),places=5);self.assertGreater(float(g@self.r),.5*float(self.x@self.r))
 def test_declines_parallel(self):
  g,s,m=proposals(self.x,self.r,self.x,self.rand);self.assertFalse(m['accepted']);self.assertTrue(torch.equal(g,self.x))
 def test_declines_zero(self):
  g,s,m=proposals(self.x,self.r,torch.zeros_like(self.x),self.rand);self.assertFalse(m['accepted'])
 def test_current_credit_fail(self):
  g,s,m=proposals(self.x,-self.x,self.d,self.rand);self.assertFalse(m['accepted'])
 def test_rank_one_formula(self):
  torch.manual_seed(7);w=torch.randn(4,3,dtype=torch.float64);x=self.x.double();d=self.d.double();e=torch.tensor([.3,-.4,.6],dtype=torch.float64);gain=.17
  before=d@(w[:,0]-w[:,1]);actual=d@((w+gain*torch.outer(x,e))[:,0]-(w+gain*torch.outer(x,e))[:,1])-before
  self.assertAlmostEqual(float(actual),gain*float(d@x)*float(e[0]-e[1]),places=12)
if __name__=='__main__':unittest.main()
