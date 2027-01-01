import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((ROOT/'actual.json').read_text());cls.success=[r for r in cls.rows if r['status']=='complete'];cls.r=cls.success[0]
 def test_all_attempt_denominator(self):
  self.assertEqual([r['seed'] for r in self.rows],[28231,28233,28237]);self.assertEqual(len(self.success),1);self.assertEqual(sum(r['planned_held'] for r in self.rows),192);self.assertEqual(sum(r['actual_held'] for r in self.rows),64);self.assertEqual(sum(r['physical_ticks'] for r in self.rows),1996);self.assertEqual(sum(r['native_attempts'] for r in self.rows),130)
 def test_refusals(self):
  self.assertIn('no positive native afferent',self.rows[1]['robust_refused']);self.assertIn('insufficient physical opportunities',self.rows[2]['robust_refused']);self.assertTrue(all(not r['held'] for r in self.rows[1:]));self.assertEqual(sum(r['protected_history_admitted'] for r in self.rows),2)
 def test_same_support(self):
  self.assertTrue(all(r['same_support']['positive']==16 and r['same_support']['field_l2']>.7 for r in self.rows));self.assertEqual(len({r['same_support']['mask_sha'] for r in self.rows}),1)
 def test_fit_budget(self):
  s=self.r['robust_seal'];self.assertTrue(s['fit_only'] and s['held_candidates_not_tuned']);self.assertEqual(s['round'],0);self.assertEqual(len(s['columns']),3);self.assertLess(s['total_A_norm'],.90575553);self.assertLess(s['increment'],.4433788);self.assertEqual(self.r['evidence'],20);r=self.r['rounds'][0];self.assertTrue(r['all_complete']);self.assertGreaterEqual(min(r['post_margins']),.02)
 def test_field_and_controls(self):
  self.assertEqual(set(self.r['held']),{'baseline_D','robust'})
  for cs in self.r['held'].values():
   self.assertEqual(len(cs),4);self.assertTrue(all(c['strict_current'] and c['original_correct'] for c in cs))
   for m,n in [('extra_lexical',4),('carrier_lexical',4),('measured',4),('mask_only',2),('neutral',2),('sham',2),('amplitude_swap',0)]:self.assertEqual(sum(c['arms'][m]['correct'] for c in cs),n)
   self.assertTrue(all(c['arms']['amplitude_swap']['opposite_complete'] and c['arms']['amplitude_swap']['counterfactual'] and not c['arms']['amplitude_swap']['field_transport'] and c['arms']['measured']['field_transport'] and c['arms']['sham']['receipt_status']=='refused' for c in cs))
 def test_scores(self):
  r=json.loads((ROOT/'score_actual.json').read_text());self.assertEqual([x['score_rows'] for x in r],[200,24,24]);self.assertEqual(sum(x['score_rows'] for x in r),248)
