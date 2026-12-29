import unittest,math
from adaptive_credit_fast import propose
class IntegralTests(unittest.TestCase):
 def test_adequate_holds(self):self.assertEqual(propose(.75,.2,.3)[0],.75)
 def test_eventless_holds(self):self.assertEqual(propose(.65,None,.1)[0],.65)
 def test_deficit_integral(self):
  self.assertGreater(propose(.5,-.4,.2)[0],.5);self.assertLess(propose(.75,.2,-.4)[0],.75)
 def test_clip(self):
  self.assertEqual(propose(.75,-.4,.2)[0],.75);self.assertEqual(propose(.25,.2,-.4)[0],.25)
 def test_bad_input(self):
  with self.assertRaises(AssertionError):propose(.5,float('nan'),0.)
if __name__=='__main__':unittest.main()
