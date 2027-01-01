import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.m=json.loads((ROOT/'metrics.json').read_text());cls.x=cls.m['owners'];cls.a=cls.m['aggregate']
 def test_preregistered_gate(self):
  self.assertEqual([r['seed'] for r in self.x],[28481,28483,28487]);self.assertEqual(self.a['admitted'],2);self.assertTrue(all(r['shared_first'] and r['target_length']==2 for r in self.x));self.assertTrue(all(r['status']=='complete' and r['old_chart_exact'] and r['fit_gate'] and r['B_restored_exact'] and r['protected_history_admitted'] for r in self.x[:2]));r=self.x[2];self.assertEqual(r['status'],'initial_A_two_token_fit_refusal');self.assertEqual((r['initial_A_complete'],r['initial_A_attempts'],r['native_committed_ticks'],r['speech_attempts'],r['actual_held']), (1,2,52,2,0));self.assertFalse(r['sources'] or r['held'])
 def test_actual_prefix(self):
  self.assertEqual([r['lexical_base']['rounds'] for r in self.x[:2]],[1,3]);self.assertEqual([r['robust']['rounds'] for r in self.x[:2]],[1,2]);self.assertEqual([r['robust']['corrective_suffix_count'] for r in self.x[:2]],[2,2]);self.assertEqual([r['robust']['corrective_eos_count'] for r in self.x[:2]],[0,1]);self.assertTrue(all(r['robust']['min_margin']>=.02 and r['robust']['total_from_A']<=r['robust']['stock_cap'] and abs(r['robust']['increment']-r['robust']['sham_increment'])<=1e-6 for r in self.x[:2]))
 def test_physical(self):
  c,s=self.a['correct_physical'],self.a['reverse_physical'];self.assertEqual((c['attempts'],c['qualified'],s['attempts'],s['qualified']),(26,26,12,0));self.assertEqual((c['complete_support'],s['complete_support']),(26,12));self.assertLess(c['max_field_error'],1e-4);self.assertEqual((c['exact_match'],s['exact_match']),(26,12));self.assertEqual(c['selected_parity']+s['selected_parity'],121);self.assertEqual(self.a['strict_reverse'],0)
 def test_two_token_full_held(self):
  for k,n,b in [('D',4,4),('C',8,8),('S',4,6)]:
   x=self.a['held'][k];self.assertEqual(x['measured']['attempts'],8);self.assertEqual(x['measured']['shared_first_correct'],8);self.assertEqual(x['measured']['intended_suffix_correct'],n);self.assertEqual(x['measured']['intended_complete'],n);self.assertEqual(x['carrier_lexical']['intended_complete'],n);self.assertEqual(x['amplitude_swap']['opposite_complete'],b)
 def test_ticks(self):
  for k,n in [('native_committed_ticks',4323),('carrier_committed_ticks',287),('speculative_ticks',619),('speech_attempts',282),('full_vocab_score_rows',825),('actual_held',168),('unverified_score_rows',0)]:self.assertEqual(self.a[k],n)
 def test_no_per_row_publication(self):
  self.assertFalse((ROOT/'actual.json').exists());s=json.dumps(self.m);self.assertNotIn('"decision_ids"',s);self.assertNotIn('"output"',s);self.assertNotIn('"scores"',s);self.assertNotIn('candidate_columns_bytes',s)
