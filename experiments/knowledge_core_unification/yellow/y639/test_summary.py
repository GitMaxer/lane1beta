import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.x=json.loads((ROOT/'metrics.json').read_text());cls.g=json.loads((ROOT/'geometry.json').read_text());cls.d=json.loads((ROOT/'state_delta.json').read_text())
 def test_exact_reciprocal(self):
  x=self.x;self.assertEqual(x['status'],'complete');self.assertTrue(all(x[k] for k in ('A_repair_prior_exact','exact_checkpoint_hashes','B_stock_parity','B_prior_parity','B_restored_exact','reciprocal_A_checkpoint_exact','reciprocal_A_baseline_parity')));self.assertFalse(x['decoder_axis']['A_present'] or x['decoder_axis']['B_present']);self.assertEqual(len(x['A_swaps']),3);self.assertEqual(len(x['B_swaps']),3);self.assertTrue(all(r['nonselected_complement_exact'] and r['restored_exact'] for r in x['A_swaps']+x['B_swaps']))
 def test_negative_encoder_only(self):
  x=self.x;self.assertEqual(x['B_Astar']['A']['complete'],0);self.assertEqual(x['A_requalified_baseline']['A']['complete'],2);self.assertTrue(all(r['native']['A']['complete']==0 and r['native']['B']['complete']==0 for r in x['B_swaps']));self.assertTrue(all(r['native']['A']['complete']==2 for r in x['A_swaps']));self.assertTrue(all(v['changed'] for v in x['encoder_comparison'].values()))
 def test_small_nonzero_feature_effect(self):
  for group in ('B_swaps','A_swaps'):
   for r in self.g[group]:
    g=r['geometry']['old'];self.assertGreater(g['feature_delta']['min'],0);self.assertLess(g['feature_delta']['max'],.007);self.assertEqual(g['mixed_exact'],2);self.assertEqual(g['mesh_count_exact'],2);self.assertEqual(g['event_exact'],2);self.assertEqual(g['rate_delta']['max'],0)
  self.assertGreater(self.g['B_swaps'][2]['geometry']['old']['arm_distance_to_original_A']['mean'],1.0);self.assertGreater(self.d['mesh']['population_state']['delta'],2.5);self.assertLess(self.d['mesh']['zone_connection_weights']['delta'],.001);self.assertTrue(self.d['mesh']['zone_targets']['exact'])
 def test_actual_counts(self):
  for k,n in [('native_committed_ticks',528),('speculative_ticks',0),('speech_attempts',34),('full_vocab_score_rows',101),('held_attempts',0)]:self.assertEqual(self.x[k],n)
 def test_compact(self):
  self.assertFalse(any(ROOT.glob('*local.pt')) or any(ROOT.glob('actual_*.json')));s=json.dumps(self.x);self.assertNotIn('"decision_ids"',s);self.assertNotIn('"output"',s);self.assertNotIn('"scores"',s)
