import unittest,numpy as np
from experiment_a25 import align,pair_score,stats,lda,AX,D,R
class Test(unittest.TestCase):
 def test_no_axis_input_pair_score(self):
  q=np.eye(D);U=[q[:,j*R:(j+1)*R]for j in range(AX)];d=np.eye(D)[:24];p,m=pair_score(U,d);self.assertTrue(np.array_equal(p,np.repeat(np.arange(AX),R)));self.assertTrue(np.allclose(m,1))
 def test_append_equal_replay(self):
  r=np.random.default_rng(1);x=r.normal(size=(60,4));y=np.tile(np.arange(6),10);z=r.normal(size=(16,4));g,b=stats(x,y,6);a=np.column_stack((z,np.ones(len(z))));g+=a.T@a;b=np.pad(b,((0,0),(0,1)));b[:,6]+=a.sum(0);rg,rb=stats(np.r_[x,z],np.r_[y,np.full(16,6)],7);self.assertTrue(np.allclose(lda(g,b),lda(rg,rb),atol=1e-10))
if __name__=='__main__':unittest.main()
