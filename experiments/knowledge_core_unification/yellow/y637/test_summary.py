import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.x=json.loads((ROOT/'metrics.json').read_text());cls.r=cls.x['owners'][0];cls.a=cls.x['aggregate']
 def test_repaired_A(self):
  r=self.r;self.assertEqual(r['seed'],28487);self.assertEqual((r['initial_unrepaired_A_complete'],r['initial_A_complete']),(1,2));self.assertTrue(r['repaired_A']['prior_C_exact']);self.assertLess(r['repaired_A']['norm'],r['repaired_A']['stock_cap']);self.assertGreaterEqual(r['repaired_A']['min_margin'],.02);self.assertEqual(r['repaired_A']['rounds'],2)
 def test_genuine_B_refusal(self):
  r=self.r;self.assertEqual(r['status'],'lexical_base_refused');self.assertEqual(r['base_refused'],'actual_old_full_prefix_or_new_first_refusal');self.assertTrue(r['old_chart_exact'] and r['protected_history_admitted'] and r['stale_historical_read_refused'] and r['B_restored_exact']);self.assertLess(r['historical_numeric_drift'],1e-8);self.assertNotEqual(r['new_corrected_A_to_B_stock_cap'],r['repaired_A']['stock_cap']);self.assertFalse(r['fit_gate'] or r['held'] or r['sources'])
  b=r['B_source_counts'];self.assertEqual((b['B_stock']['A']['complete'],b['B_stock']['B']['complete']),(0,2));self.assertEqual((b['B_prior']['A']['complete'],b['B_prior']['B']['complete']),(0,0));self.assertEqual(b['B_prior']['A']['shared_first']+b['B_prior']['B']['shared_first'],0)
 def test_counts(self):
  for k,n in [('native_committed_ticks',264),('carrier_committed_ticks',0),('speculative_ticks',0),('speech_attempts',14),('full_vocab_score_rows',41),('actual_held',0),('unverified_score_rows',0)]:self.assertEqual(self.a[k],n)
 def test_compact(self):
  self.assertFalse(any(ROOT.glob('actual*.json')));s=json.dumps(self.x);self.assertNotIn('"decision_ids"',s);self.assertNotIn('"output"',s);self.assertNotIn('"scores"',s);self.assertNotIn('candidate_columns_bytes',s)
