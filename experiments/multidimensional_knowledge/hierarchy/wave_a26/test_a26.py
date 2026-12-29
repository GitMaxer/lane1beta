import unittest,numpy as np
from experiment_a26 import world,multigate,AX,D,R
class Test(unittest.TestCase):
 def test_linked_source(self):
  _,pair=world(1,False);x,a=pair(30,'single');z,b=pair(30,'single',a);self.assertTrue(np.array_equal(a,b));self.assertEqual(x.shape,z.shape)
 def test_conflict_refusal(self):
  U=[np.eye(D)[:,j*R:(j+1)*R]for j in range(AX)];x=np.eye(D)[:24];z=np.roll(x,R,axis=1);r=multigate(U,x,x,x,z,{'conflict':(x,z,np.repeat(np.arange(AX),R))});self.assertEqual(r['conflict']['accept'],0)
if __name__=='__main__':unittest.main()
