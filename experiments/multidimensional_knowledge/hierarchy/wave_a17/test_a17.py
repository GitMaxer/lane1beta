import unittest,numpy as np
from experiment_a17 import ridge_fit,ridge_add,ridge_replay,revise
class Test(unittest.TestCase):
 def test_partial_and_late_correction(self):
  rng=np.random.default_rng(1);x=rng.normal(size=(30,7));y=np.column_stack((rng.integers(0,6,30),rng.integers(0,3,30)));B=rng.normal(size=(2,7));V=np.array([[1,np.nan],[2,np.nan]]);G,b,W=ridge_fit(x,y);ng,nb,nw=ridge_add(G,b,W,B,V,0);wrong=V.copy();wrong[0,0]=2;wg,wb,ww=ridge_add(G,b,W,B,wrong,0);cg,cb,cw=revise(wg,wb,ww,B[0],0,2,1);rw=ridge_replay(x,y,B,V,0);self.assertTrue(np.array_equal(nw[1],W[1]));self.assertTrue(np.array_equal(cg[0],wg[0]));self.assertTrue(np.allclose(cw[0],rw[0],atol=1e-12));self.assertTrue(np.allclose(cb[0],nb[0],atol=1e-12))
 def test_missing_rejects_hidden(self):
  x=np.ones((4,2));y=np.zeros((4,2),int);G,b,W=ridge_fit(x,y)
  with self.assertRaises(ValueError):ridge_add(G,b,W,x[:2],y[:2],0)
if __name__=='__main__':unittest.main()
