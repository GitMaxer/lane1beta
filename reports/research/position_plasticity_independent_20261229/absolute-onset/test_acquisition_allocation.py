import unittest
from acquisition_allocation import phase_factor
class AllocationTests(unittest.TestCase):
 def setUp(self):self.c=[{'alternative':[11376,3108]},{'alternative':[5897,11376,3108]}]
 def test_mixed(self):
  self.assertEqual(phase_factor(self.c,11376,0,'onset'),.75)
  self.assertEqual(phase_factor(self.c,11376,1,'onset'),.25)
  self.assertEqual(phase_factor(self.c,11376,0,'reverse'),.25)
  self.assertEqual(phase_factor(self.c,11376,1,'reverse'),.75)
 def test_unchanged(self):
  for mode in ('onset','reverse'):
   self.assertEqual(phase_factor(self.c,5897,0,mode),1.)
   self.assertEqual(phase_factor(self.c,3108,1,mode),.5)
   self.assertEqual(phase_factor(self.c,50256,3,mode),1.)
 def test_total_budget(self):
  for mode in ('onset','reverse'):
   for token in (11376,5897,3108):
    self.assertAlmostEqual(sum(phase_factor(self.c,t,j,mode) for q in self.c for j,t in enumerate(q['alternative']) if t==token),1.)
 def test_multiple_continuations(self):
  c=[{'alternative':[5,5,5]},{'alternative':[7,5]}]
  self.assertAlmostEqual(phase_factor(c,5,0,'onset')+3*phase_factor(c,5,1,'onset'),1.)
if __name__=='__main__':unittest.main()
