import unittest,numpy as np
from diagnostic import interval
class T(unittest.TestCase):
 def test_upper(self):
  self.assertEqual(interval(np.array([2.,1.,0.]),np.array([0.,1.,2.]),0),(0.,.5))
 def test_lower(self):
  self.assertEqual(interval(np.array([0.,1.]),np.array([2.,1.]),0),(.5,1.))
 def test_impossible(self):
  self.assertIsNone(interval(np.array([0.,1.]),np.array([1.,2.]),0))
if __name__=="__main__":unittest.main()
