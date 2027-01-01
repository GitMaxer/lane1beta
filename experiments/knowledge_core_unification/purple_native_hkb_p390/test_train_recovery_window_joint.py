"""Structural fixture: joint recovery at native teacher positions0/1 only."""
import unittest,torch
from .test_train_recovery_window import FixtureCore,FixtureLife
from .train_recovery_window_joint import observe_training_recovery
class JointTests(unittest.TestCase):
 def test_both_phase_extra_one_each_and_no_later(self):
  q=torch.arange(64,dtype=torch.float32);c=FixtureCore();orig=FixtureCore._language_token_components;p=FixtureLife.present
  with observe_training_recovery(c,'sham')as rec:
   for pos in (0,1,2):c._language_token_components(q,[1]*pos,pos,cortical_learning=True,mesh_recovery_extra_windows=1)
  self.assertIs(FixtureCore._language_token_components,orig);self.assertIs(FixtureLife.present,p)
  self.assertEqual([x['actual_extra_windows']for x in rec],[1,1,0]);self.assertEqual([x['phase']for x in rec],['onset','continuation_eos','other'])
  for row in rec[:2]:
   a,b=row['windows'];self.assertEqual(a['base_input_sha'],b['base_input_sha']);self.assertNotEqual(b['base_input_sha'],b['presented_input_sha']);self.assertAlmostEqual(b['input_norm'],b['presented_norm'],places=4)
 def test_full_stock_never_extra_even_eos(self):
  c=FixtureCore()
  with observe_training_recovery(c,'full-stock')as r:c._language_token_components(torch.ones(64),[1],1,cortical_learning=True,mesh_recovery_extra_windows=1)
  self.assertEqual(r[0]['actual_extra_windows'],0)
if __name__=='__main__':unittest.main()
