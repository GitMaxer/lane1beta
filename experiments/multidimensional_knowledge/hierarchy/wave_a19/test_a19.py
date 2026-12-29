import unittest,numpy as np
from experiment_a19 import lda_weights,calibrate_new,apply_new,anchor_store,AX,OLD,NEW,D
from experiment_a18 import stats
class Test(unittest.TestCase):
 def test_balanced_prior(self):
  r=np.random.default_rng(1);x=r.normal(size=(90,5));y=np.tile(np.repeat(np.arange(9),10)[:,None],(1,AX));G,b=stats(x,y,9);a=lda_weights(G,b);z=lda_weights(G,b,empirical=True);self.assertTrue(all(np.allclose(p[:-1],q[:-1])for p,q in zip(a,z)));self.assertTrue(np.allclose(a[0][-1]-z[0][-1],np.log(9)))
 def test_new_calibration_missing(self):
  p=np.zeros((4,9));p[:,8]=.8;p[:,0]=.2;P=[p.copy()for _ in range(AX)];t,m=calibrate_new(P,np.zeros((4,AX),int));q=apply_new(P,t);self.assertTrue(all(not v['assessed']for v in m));self.assertTrue(all(np.allclose(a[:,8],0)for a in q))
 def test_anchor_authentic(self):
  r=np.random.default_rng(1);x=r.normal(size=(32,D));y=np.tile(np.repeat(np.arange(8),4)[:,None],(1,AX));a=anchor_store(x,y,1);self.assertTrue(all(np.array_equal(z,x[i])and np.array_equal(v,y[i,j])and not z.flags.writeable for j,(z,v,i)in enumerate(a)))
if __name__=='__main__':unittest.main()
