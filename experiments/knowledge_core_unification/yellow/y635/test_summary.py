import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.x=json.loads((ROOT/'metrics.json').read_text());cls.a=cls.x['aggregate']
 def test_preregistered_noop(self):
  self.assertEqual([r['seed'] for r in self.x['owners']],[28731,28733,28737]);self.assertEqual(self.a['baseline_noop'],3);self.assertEqual(self.a['strict_incremental_owners'],0);self.assertFalse(self.a['strict_cohort_success']);self.assertEqual(self.a['admission_refused'],0)
  for r in self.x['owners']:
   self.assertEqual(r['status'],'baseline_noop');self.assertEqual(r['A_original_fit']['complete'],2);self.assertEqual(r['held']['A']['complete'],2);self.assertEqual(set(r['held']),{'A'});self.assertFalse(r['rounds'] or r['B_observed'] or r['physical_carrier']);self.assertTrue(r['A_restored_exact'] and not r['incremental_success'])
 def test_counts(self):
  for k,n in [('native_committed_ticks',252),('speech_attempts',12),('full_vocab_score_rows',36),('actual_held',6),('gate_planned_held',6),('held_refused',0)]:self.assertEqual(self.a[k],n)
 def test_detached_positive_separate(self):
  r=json.loads((ROOT/'detached_receipt.json').read_text());self.assertEqual(r['prior_seed'],28487);self.assertEqual(r['actual_rows'],5);self.assertEqual(r['protected_complete_count'],1);self.assertLess(r['represented_norm'],r['stock_cap']);self.assertGreaterEqual(r['independent_min_margin'],.02)
 def test_compact(self):
  self.assertFalse(any(ROOT.glob('actual_*.json')));s=json.dumps(self.x);self.assertNotIn('"output"',s);self.assertNotIn('"scores"',s);self.assertNotIn('candidate_columns_bytes',s)
