import unittest,numpy as np
from drift import pred
class T(unittest.TestCase):
 def test_identity(self):self.assertTrue(np.array_equal(pred(np.eye(3),np.eye(3)*2,np.ones((1,3)),"identity"),np.ones((1,3))))
 def test_translation(self):
  r=np.random.default_rng(42);X=r.normal(size=(8,5));delta=np.arange(5)*.1;T=r.normal(size=(3,5))
  for mode in ("mean","ridge01","ridge1"):self.assertTrue(np.allclose(pred(X,X+delta,T,mode),T+delta))
 def test_nonfinite(self):
  with self.assertRaises(ValueError):pred([[np.nan]],[[0]],[[1]],"mean")
if __name__=="__main__":unittest.main()
