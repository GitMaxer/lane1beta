import unittest,numpy as np
from cell_reach_join import join_group,ARMS
class Join(unittest.TestCase):
 def test_correct_direction_and_conflict(self):
  def r(sp,margin):
   return dict(spikes=np.array([sp]),margin=np.array([margin],float),open=np.array([True]),slope=np.array([1.]),conductance=np.array([2.+margin]),reach_valid=np.array([True]),reach_possible=np.array([True]))
  # sibling contrast + / -, first context missing both
  base=[r(0,-.2),r(1,.2),r(1,.3),r(0,-.3)]
  group=[{'base':{0:b},**{a:{0:b} for a in ARMS}} for b in base]
  group[0]['shared_open']={0:r(1,.1)}
  stats={};join_group(group,stats)
  self.assertEqual(stats['sister']['possible'],4)
  self.assertEqual(stats['shared_open']['corrected'],1)
  self.assertEqual(stats['shared_open_vs_shared']['margin_toward'],1)
  self.assertEqual(stats['shared_open_vs_shared']['corrected_context_conflict'],1)
 def test_incomplete(self):
  with self.assertRaises(ValueError):join_group([], {})
if __name__=='__main__':unittest.main()
