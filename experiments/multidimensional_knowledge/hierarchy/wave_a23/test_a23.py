import unittest,numpy as np
from experiment_a23 import counts,relation,active_select,Endpoint
class Test(unittest.TestCase):
 def test_counts_only_joint_observation(self):
  o=np.array([[0,1,-1,2,0,1],[0,-1,1,2,0,-1]]);c=counts(o);self.assertEqual(c[0].sum(),1);self.assertEqual(c[1].sum(),1);self.assertTrue(np.allclose(relation(c[0]),1))
 def test_dependency_requires_actual_context(self):
  x=np.zeros((4,72));o=np.full((4,6),-1);o[2:,1]=1;w=[np.zeros((73,k))for k in (5,7,5,7,5,7)];q=active_select('dependency',x,o,np.arange(4),0,w,counts(o),np.random.default_rng(1),4);self.assertEqual(set(q),{2,3})
if __name__=='__main__':unittest.main()
