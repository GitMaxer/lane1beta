import unittest,math
import numpy as np
from conformal_hdc import quantile,PrototypeConformal
class Conformal(unittest.TestCase):
 def test_small_sample(self):
  self.assertTrue(math.isinf(quantile([.1,.2],.1)));self.assertEqual(quantile([.1,.2],.34),.2)
 def test_source_disjoint_and_stale(self):
  x=np.eye(2);m=PrototypeConformal(x,[1,2],['a','b'],x,[1,2],['c','d'],'epoch','discount',.34);self.assertEqual(m.predict(x[0],'epoch',True).candidates,(1,));self.assertEqual(m.predict(x[0],'new',True).status,'stale_model');self.assertEqual(m.predict(x[0],'epoch',False).status,'unqualified_source');self.assertFalse(m.predict(x[0],'epoch',True).execution_permitted)
  with self.assertRaises(ValueError):PrototypeConformal(x,[1,2],['a','b'],x,[1,2],['a','d'],'epoch','discount',.34)
