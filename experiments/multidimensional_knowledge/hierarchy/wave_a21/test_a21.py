import unittest,numpy as np
from experiment_a21 import stats,lda,lda_add
class Test(unittest.TestCase):
 def test_partial(self):
  r=np.random.default_rng(1);x=r.normal(size=(24,8));y=np.column_stack((np.tile([0,1],12),np.tile([0,1,2],8)));z=r.normal(size=(2,8));p=np.array([[1,np.nan],[0,np.nan]]);G,b=stats(x,y,[2,3]);ng,nb=lda_add(G,b,z,p,[2,3]);g,q=stats(np.r_[x,z],np.r_[y,p],[2,3]);self.assertTrue(np.array_equal(G[1],ng[1]));self.assertTrue(all(np.allclose(a,b,atol=1e-10)for a,b in zip(lda(ng,nb),lda(g,q))))
if __name__=='__main__':unittest.main()
