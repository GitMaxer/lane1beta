import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.x=json.loads((ROOT/'metrics.json').read_text());cls.g=json.loads((ROOT/'geometry.json').read_text())
 def test_exact_reciprocal(self):
  x=self.x;self.assertEqual(x['status'],'complete')
  self.assertTrue(all(x[k] for k in ('A_repair_prior_exact','exact_checkpoint_hashes','B_stock_parity','B_prior_parity','B_restored_exact','reciprocal_A_checkpoint_exact','reciprocal_A_baseline_parity')))
  for k in ('A_swaps','B_swaps'):
   self.assertEqual([r['group'] for r in x[k]],['mesh_only','acute_only','joint'])
   self.assertEqual([r['selected_count'] for r in x[k]],[1,37,38])
   self.assertTrue(all(r['status']=='complete' and r['nonselected_complement_exact'] and r['restored_exact'] for r in x[k]))
 def test_negative_restoration_and_reciprocal_effect(self):
  x=self.x;self.assertEqual(x['B_Astar']['A']['complete'],0);self.assertEqual(x['A_requalified_baseline']['A']['complete'],2)
  self.assertTrue(all(r['native'][z]['complete']==r['native'][z]['first_shared']==r['native'][z]['correct_intended_prefix2']==0 for r in x['B_swaps'] for z in ('A','B')))
  self.assertEqual([r['native']['A']['complete'] for r in x['A_swaps']],[2,1,0])
  self.assertEqual([r['native']['A']['first_shared'] for r in x['A_swaps']],[2,2,0])
  self.assertEqual([r['native']['A']['correct_intended_prefix2'] for r in x['A_swaps']],[2,1,0])
 def test_physical_feature_attribution(self):
  b=[r['geometry']['old'] for r in self.g['B_swaps']];a=[r['geometry']['old'] for r in self.g['A_swaps']]
  self.assertEqual([r['mesh_arm']['mean'] for r in b],[123,96,95]);self.assertEqual([r['mesh_arm']['mean'] for r in a],[99,60,62])
  self.assertTrue(all(r['mixed_exact']==2 and r['event_exact']==2 and r['rate_delta']['min']>0 for r in a+b))
  self.assertGreater(b[1]['feature_delta']['mean'],.8);self.assertGreater(a[2]['feature_delta']['mean'],.83)
  self.assertLess(b[2]['arm_distance_to_original_A']['mean'],.75);self.assertGreater(b[2]['arm_distance_to_original_A']['mean'],.74)
 def test_actual_counts(self):
  for k,n in [('native_committed_ticks',528),('speculative_ticks',0),('speech_attempts',34),('full_vocab_score_rows',101),('held_attempts',0)]:self.assertEqual(self.x[k],n)
 def test_compact(self):
  self.assertFalse(any(ROOT.glob('*local.pt')) or any(ROOT.glob('actual_*.json')));s=json.dumps(self.x);self.assertNotIn('"decision_ids"',s);self.assertNotIn('"output"',s);self.assertNotIn('"scores"',s)
