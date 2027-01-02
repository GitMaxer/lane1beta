import unittest
from active_practice import choose,phase_evidence
class PracticeTest(unittest.TestCase):
 def test_budget(self):
  ev={1:{(0,1,1):10},2:{(1,1,1):1},7:{(0,1,1):1},22:{(2,1,-1):2},89:{(0,1,1):1}}
  r=choose(ev,3,200)
  self.assertEqual(r['active'],(2,22,89))
  for p in r.values():self.assertEqual(len(set(p)),3);self.assertEqual(p[-1],89)
 def test_empty(self):
  r=choose(dict.fromkeys([1,2,7],{}),2,3);self.assertEqual(r['active'],(1,7))
 def test_scope(self):
  with self.assertRaises(ValueError):phase_evidence([dict(phase=3,zones={})],(1,2,7))
