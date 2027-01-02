import unittest,numpy as np
from inverse_credit import inverse_threshold,fit
class InverseTest(unittest.TestCase):
 def test_bisection(self):
  p=lambda a:a*a-4.
  y,v=inverse_threshold(p,np.zeros(3),np.ones(3)*4,np.array([0.,-3.,30.]),np.array([1.,-1.,1.]),np.ones(3,bool))
  self.assertTrue(np.all(v==[True,True,False]));self.assertAlmostEqual(y[0],2.,places=5);self.assertAlmostEqual(y[1],1.,places=5)
 def test_fit(self):
  n=8;u=np.arange(n,dtype=float);u-=u.mean();u/=np.linalg.norm(u);d=np.roll(u,2);d-=d.mean();d-=u*(d@u);d/=np.linalg.norm(d)
  f=np.zeros(67);f[0]=1
  r=dict(basis=np.stack((u,d),1),feature=f,direction=d,base=np.ones(n)*2.,coef=1.,target=2.+d+.1,sign=np.array([1,0,0,0,0,0,0,0]),weight=np.ones(n))
  m,x=fit([r],np.empty((67,0)),n,.4,steps=30);self.assertLess(x['rank'],x['before']);self.assertLessEqual(m.norm,.4+1e-9);self.assertLessEqual(m.rank,2)
 def test_protect(self):
  n=8;f=np.zeros(67);f[0]=1;d=np.zeros(n);d[0]=1;d[1]=-1;d/=np.linalg.norm(d)
  r=dict(basis=d[:,None],feature=f,direction=d,base=np.ones(n)*2.,coef=1.,target=2.+d+.1,sign=np.ones(n),weight=np.ones(n));m,x=fit([r],f[:,None],n,.4,steps=5);self.assertEqual(m.norm,0)
