import unittest,numpy as np
from .profile import conservative
class Test(unittest.TestCase):
 def test_fit(self):
  r=np.random.default_rng(42)
  for _ in range(32):
   a=r.integers(0,20,(3,8,2));p=conservative(a);self.assertEqual(int(p.sum()),int(a.sum(axis=(1,2)).min()));self.assertTrue(np.all(p>=a.min(0)));self.assertTrue(np.all(p<=a.max(0)))
if __name__=='__main__':unittest.main()
