import unittest,numpy as np
from margin_guard import max_safe_scale,project_guard,changes
from receptor import DIM
class TestGuard(unittest.TestCase):
 def setUp(self):
  self.M=np.zeros((4,DIM));self.M[0,0]=-1;self.M[1,0]=1;self.f=np.eye(DIM)[0]
  self.c=(np.array([0]),np.array([1.]),np.array([.2]),np.empty((4,0)),self.f)
 def test_scale(self):
  s,b=max_safe_scale(self.M,[self.c]);self.assertEqual(b,1);self.assertAlmostEqual(s,.2)
  self.assertEqual(max_safe_scale(self.M*s,[self.c])[1],0)
 def test_projection(self):
  V=project_guard(self.M,[self.c],np.empty((DIM,0)))
  self.assertLessEqual(abs(changes(V,self.c)[0]),.2000000001)
 def test_protected(self):
  V=project_guard(self.M,[self.c],self.f[:,None]);self.assertLess(np.linalg.norm(V@self.f),1e-12)
 def test_empty(self):
  self.assertEqual(max_safe_scale(self.M,[]),(1.,0))
if __name__=='__main__':unittest.main()
