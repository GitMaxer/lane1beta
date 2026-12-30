import unittest,numpy as np
from quaternion_leaf import event_action,verify
class Test(unittest.TestCase):
 def test_four_axis(self):
  for seed in range(50):
   x=np.random.default_rng(seed).standard_normal(64).astype(np.float32);x/=np.linalg.norm(x);g=verify(x)
   self.assertLess(float(np.max(np.abs(g-np.eye(4)*g[0,0]))),2e-15)
 def test_exact_y21_and_role_support(self):
  for block in (0,24):
   x=np.zeros(64,np.float32);x[block:block+24]=np.arange(1,25,dtype=np.float32);x/=np.linalg.norm(x)
   j=np.stack((-x[1::2],x[::2]),axis=1).reshape(64)
   self.assertTrue(np.array_equal(event_action(x,1),j));g=verify(x)
   for i in range(4):self.assertTrue(np.all(event_action(x,i)[np.r_[0:block,block+24:64]]==0))
 def test_refusal(self):
  for a in (-1,4,0.,True,None):
   with self.assertRaises(ValueError):event_action(np.ones(64,np.float32)/8,a)
  for a in (np.ones(64,np.float32),np.zeros(64,np.float32),np.ones(63,np.float32),np.ones(64,np.float64)/8):
   with self.assertRaises(ValueError):event_action(a,0)
 def test_operator_identity(self):
  basis=np.eye(64,dtype=np.float32)
  R=[np.stack([event_action(x,i)for x in basis],axis=1)for i in range(4)]
  for i in range(4):
   self.assertTrue(np.array_equal(R[i].T@R[i],np.eye(64)))
   for j in range(i):
    Q=R[i].T@R[j];self.assertTrue(np.array_equal(Q,-Q.T))
if __name__=='__main__':unittest.main()
