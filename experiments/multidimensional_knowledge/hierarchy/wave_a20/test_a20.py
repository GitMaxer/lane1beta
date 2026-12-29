import unittest,numpy as np
from experiment_a20 import lda_shrink,qda,qprob,squares,modes,mode_anchors,stats,AX,D
class Test(unittest.TestCase):
 def test_shrink_qda(self):
  r=np.random.default_rng(1);x=r.normal(size=(72,D));o=np.tile(np.repeat(np.arange(9),8)[:,None],(1,AX));G,b=stats(x,o,9);S=squares(x,o,9);w=lda_shrink(G,b,.5);self.assertEqual(w[0].shape,(D+1,9));p=qprob(qda(G,b,S),x);self.assertTrue(all(np.allclose(z.sum(1),1) for z in p))
 def test_anchor(self):
  r=np.random.default_rng(1);x=r.normal(size=(64,D));o=np.tile(np.repeat(np.arange(8),8)[:,None],(1,AX));a=mode_anchors(x,o,1);self.assertTrue(all(np.array_equal(z,x[i]) and len(np.unique(i))==len(i)for z,y,i in a))
if __name__=='__main__':unittest.main()
