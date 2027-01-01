import unittest,numpy as np
from align_dual import choose
class T(unittest.TestCase):
 def test_align(self):
  x=np.array([1.,0.]);q=np.array([.5,.8660254]);z,b,r=choose(x,q,np.empty((0,2)),np.array([]),np.array([]))
  self.assertGreater(r["chosen_read_dot"],r["base_read_dot"]);self.assertGreaterEqual(r["chosen_teacher_dot"],.9*r["base_teacher_dot"]-1e-10)
 def test_old_slab(self):
  x=np.array([1.,1.]);q=np.array([.2,1.]);X=np.array([[0,1.]]);lo=[-.5];hi=[.4];z,b,r=choose(x,q,X,np.array(lo),np.array(hi));self.assertLessEqual(z[1],.40000001);self.assertLessEqual(np.linalg.norm(z),np.linalg.norm(x)+1e-8)
 def test_opposite(self):
  x=np.array([1.,0.]);q=-x;z,b,r=choose(x,q,np.empty((0,2)),np.array([]),np.array([]));self.assertGreaterEqual(r["chosen_teacher_dot"],.9*r["base_teacher_dot"]-1e-10)
 def test_invalid(self):
  with self.assertRaises(ValueError):choose([1],[0],np.empty((0,1)),np.array([]),np.array([]))
if __name__=="__main__":unittest.main()
