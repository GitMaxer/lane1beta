import unittest,numpy as np
from experiment_a11 import split,group_prior,DOSES
class Test(unittest.TestCase):
 def test_nested(self):
  y=np.repeat(np.arange(20),500);s=np.tile(np.r_[np.repeat('train',400),np.repeat('test',100)],20);tr,rt,va,te,old,rare,known,uv,ut=split(y,s,373)
  self.assertEqual(rt.shape,(3,64));self.assertEqual(len(tr),3600);self.assertEqual(len(set(np.r_[tr,rt.ravel(),va,te])),len(tr)+rt.size+len(va)+len(te));self.assertTrue(all(set(rt[:,:i].ravel())<=set(rt[:,:j].ravel()) for i,j in zip(DOSES,DOSES[1:])))
 def test_group_prior(self):
  p=np.eye(3);z,n=group_prior(p,[0,1,2],[0],[1,2],['a.old','a.new','b.new'],4);self.assertEqual(n,1);self.assertTrue(np.allclose(z[1],[2**-.5,2**-.5,0]));self.assertTrue(np.array_equal(z[2],p[2]));self.assertTrue(np.array_equal(z[0],p[0]))
if __name__=='__main__':unittest.main()
