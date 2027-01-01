import unittest
import numpy as np
from .calibration import allocate_anchor,AnchorPlan,CAP_TARGET

class Test(unittest.TestCase):
 def test_reachable(self):
  gap=np.full(128,-.5);slope=np.ones(128);eligible=np.ones(128,bool);spike=np.zeros(128,bool)
  r=allocate_anchor(gap,slope,eligible,spike)
  self.assertEqual(r['target'],CAP_TARGET);self.assertEqual(r['can_on'],128);self.assertLessEqual(r['anchor_tonic_l1'],64)
 def test_unreachable(self):
  r=allocate_anchor(np.full(128,-100.),np.ones(128),np.ones(128,bool),np.zeros(128,bool))
  self.assertIsNone(r['target']);self.assertEqual(r['can_on'],0);self.assertEqual(r['trials'],[])
 def test_no_eligible(self):
  r=allocate_anchor(np.full(128,-.1),np.ones(128),np.zeros(128,bool),np.zeros(128,bool));self.assertIsNone(r['target'])
 def test_invalid(self):
  with self.assertRaises(ValueError):allocate_anchor(np.zeros(128),np.zeros(128),np.ones(128,bool),np.zeros(128,bool))
 def test_schedule(self):
  p=AnchorPlan('a','b',(0,0),((4,5),(None,2)),'c','d');self.assertEqual(p.target(0,1),5);self.assertIsNone(p.target(1,0));self.assertIsNone(p.target(2,0));self.assertIsNone(p.target(0,2))
if __name__=='__main__':unittest.main()
