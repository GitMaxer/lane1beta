import unittest
from receipt_serialization import equal
class Exact(unittest.TestCase):
 def test_tuple_list_and_no_numeric_relaxation(self):
  self.assertTrue(equal({'x':(1,2.0)},{'x':[1,2.0]}));self.assertFalse(equal({'x':(1,2.0)},{'x':[1,2.00000000001]}));self.assertFalse(equal({'x':-0.0},{'x':0.0}));self.assertFalse(equal({'x':[1,2]},{'x':[2,1]}));self.assertFalse(equal({'x':1},{'x':1,'y':None}))
