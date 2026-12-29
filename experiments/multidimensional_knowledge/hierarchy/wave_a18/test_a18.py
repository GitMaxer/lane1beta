import unittest,numpy as np
from experiment_a18 import stats,solve,Ledger,D,AX
class Test(unittest.TestCase):
 def test_exact_correction_retraction(self):
  r=np.random.default_rng(1);a=r.normal(size=(20,D));b=r.normal(size=(4,D));y=r.integers(0,8,size=(20,AX));z=r.integers(0,9,size=(4,AX));G,q=stats(a,y,8);L=Ledger(b,20,z,G,q);L.append_batch(L.uid);v=int(z[0,0]);old=L.G[0].copy();other=L.b[1].copy();n=(v+1)%9;L.change(20,0,v,b[0],n);self.assertTrue(np.array_equal(old,L.G[0]));self.assertTrue(np.array_equal(other,L.b[1]));L.change(21,0,int(z[1,0]),b[1],-1);z[0,0]=n;z[1,0]=-1;rg,rb=stats(np.r_[a,b],np.r_[y,z],9);self.assertTrue(all(np.allclose(x,y,atol=1e-10)for x,y in zip(solve(rg,rb),solve(L.G,L.b))))
 def test_reject_stale_duplicate_changed(self):
  a=np.ones((4,D));y=np.zeros((4,AX),int);G,q=stats(a,y,8);L=Ledger(a,4,y,G,q);L.append_batch(L.uid)
  with self.assertRaises(ValueError):L.append_batch(L.uid)
  with self.assertRaises(ValueError):L.change(4,0,1,a[0],2)
  with self.assertRaises(ValueError):L.change(4,0,0,a[0]+1,2)
  with self.assertRaises(ValueError):L.change(3,0,0,a[0],2)
if __name__=='__main__':unittest.main()
