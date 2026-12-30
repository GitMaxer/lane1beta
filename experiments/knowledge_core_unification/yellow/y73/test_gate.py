import unittest
from window_audit import gate,tv,aggregate
class Tests(unittest.TestCase):
 def test_nonpositive(self):self.assertEqual(gate([-2.,0.],[True,True])["status"],"ABSTAIN_FORECAST_NONPOSITIVE")
 def test_unqualified(self):self.assertEqual(gate([2.,-1.],[False,True])["eligible"],[])
 def test_positive(self):self.assertEqual(gate([2.,1.,-1.],[True,True,True],1.)["eligible"],[0])
 def test_alias_window(self):self.assertAlmostEqual(tv(aggregate([.1,.2,.7],[[0],[0],[1]]),aggregate([.2,.1,.7],[[0],[0],[1]])),0.)
if __name__=="__main__":unittest.main()
