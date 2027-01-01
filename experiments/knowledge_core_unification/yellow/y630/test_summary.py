import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.x=json.loads((ROOT/'metrics.json').read_text())
 def test_preregistered_repeat(self):
  x=self.x;self.assertEqual(x['seed'],28487);self.assertEqual(x['status'],'complete');self.assertTrue(x['A_original_score_parity'] and x['A_restored_exact']);self.assertFalse(x['B_observed'] or x['physical_carrier']);self.assertEqual(x['A_original_fit']['complete'],1)
 def test_real_prefix_and_budget(self):
  x=self.x;s=x['seal'];self.assertEqual(x['actual_evidence_count'],6);self.assertEqual(x['corrective_suffix_count'],1);self.assertEqual(x['corrective_eos_count'],1);self.assertTrue(all(r['old_full_preserved'] for r in x['rounds']));self.assertFalse(x['rounds'][0]['all_complete']);self.assertTrue(x['rounds'][1]['all_complete']);self.assertGreaterEqual(s['independent_per_row_min_margin'],.02);self.assertLess(s['norm_from_W0'],s['stock_cap']);self.assertLess(abs(s['norm_from_W0']-s['sham_norm_from_W0']),1e-6)
 def test_held(self):
  x=self.x;self.assertEqual([x['held'][k]['complete'] for k in ('A','C','S')],[0,2,0]);self.assertEqual(x['held']['C']['intended_suffix'],2);self.assertEqual(x['held']['C']['natural_eos'],2);self.assertTrue(x['seal']['held_candidates_not_tuned'])
 def test_exact_counts(self):
  x=self.x;self.assertEqual((x['native_committed_ticks'],x['speculative_ticks'],x['speech_attempts'],x['full_vocab_score_rows']),(212,0,14,39));self.assertEqual(len(x['score_receipts_sha']),64)
 def test_compact(self):
  self.assertFalse((ROOT/'actual_28487.json').exists());s=json.dumps(self.x);self.assertNotIn('"output"',s);self.assertNotIn('"columns"',s);self.assertNotIn('candidate_columns_bytes',s)
