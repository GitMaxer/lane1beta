import unittest,numpy as np
from open_tangent import supported_residual,open_pack
from receptor import Receiver,receiver_pack,normal_residual
from state_conditioned_receptor import PolicyMap
class TestOpen(unittest.TestCase):
 def setUp(self):
  rg=np.random.default_rng(42);n=64;A=rg.normal(size=(n,3));A-=A.mean(0);self.Q=np.linalg.qr(A)[0];self.r=rg.normal(size=n);self.w=rg.uniform(.1,1,n);self.o=np.arange(n)%2==0
 def test_intersection(self):
  y,ok=supported_residual(self.r,self.Q,self.w,self.o);self.assertTrue(ok);self.assertTrue(np.all(y[~self.o]==0));self.assertLess(abs(y.sum()),1e-9);self.assertLess(np.linalg.norm(self.Q.T@y),1e-9);self.assertAlmostEqual(np.linalg.norm(y),.55)
 def test_too_few(self):
  o=np.zeros_like(self.o);o[0]=1;y,ok=supported_residual(self.r,self.Q,self.w,o);self.assertFalse(ok);self.assertAlmostEqual(np.linalg.norm(y),.55)
 def test_sham(self):
  y,ok=supported_residual(self.r,self.Q,self.w,self.o,'shuffled_open',10);self.assertTrue(ok);self.assertGreater(np.linalg.norm(y[~self.o]),0)
 def test_stock(self):
  r=np.random.default_rng(9);n=64;g=r.uniform(.5,2,n);a=r.normal(size=(n,7));b=r.normal(size=7);ff=r.normal(size=(n,64));c=r.normal(size=(7,64));m={'a':Receiver.zero(n),'b':Receiver(r.normal(size=(n,1))*.01,r.normal(size=(67,1))*.01)}
  x,p,_,_=receiver_pack(g,a,b,ff,c,self.w,m);y,q,_,_=open_pack(g,a,b,ff,c,self.w,m,self.o);self.assertEqual(p,q)
  for k in x:np.testing.assert_array_equal(x[k],y[k])
if __name__=='__main__':unittest.main()
