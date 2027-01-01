import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((ROOT/'actual.json').read_text());cls.success=[r for r in cls.rows if r['status']=='complete'];cls.cases=[p for r in cls.success for p in r['arms']]
 def test_physical(self):
  self.assertEqual(len(self.success),3);self.assertEqual(sum(r['physical_ticks'] for r in self.success),2336);self.assertEqual(sum(r['native_attempts'] for r in self.success),142);self.assertEqual(len(self.cases),12);self.assertTrue(all(p['strict_physical'] for p in self.cases))
 def test_history(self):
  self.assertTrue(all(r['protected_history_admitted'] for r in self.success));self.assertLess(max(r['historical_numeric_drift'] for r in self.success),1e-12)
 def test_same_support_schedule(self):
  self.assertTrue(all(r['same_support']['positive']==16 and r['same_schedule'] for r in self.success));self.assertEqual(len({r['same_support']['mask_sha'] for r in self.success}),1)
  g=[p for r in self.success for p in r['cross_source_latents']];self.assertEqual(len(g),6);self.assertTrue(all(p['mask_source_l2']==0 and abs(p['measured_source_l2']-1)<1e-4 and max(p['swap_A_to_B_l2'],p['swap_B_to_A_l2'])<1e-4 for p in g))
 def test_actual_prefix_and_completion(self):
  for m,t,c,o,oc in [('measured',9,5,1,1),('mask_only',6,4,6,4),('amplitude_swap',1,1,9,5),('carrier_lexical',9,5,1,1)]:
   arms=[p['arms'][m] for p in self.cases];self.assertEqual((sum(a['first_target'] for a in arms),sum(a['correct'] for a in arms),sum(a['first_opposite'] for a in arms),sum(a['opposite_answer'] for a in arms)),(t,c,o,oc))
 def test_counterfactual_not_factual(self):
  self.assertTrue(all(p['arms']['amplitude_swap']['counterfactual'] and not p['arms']['amplitude_swap']['field_transport'] and p['arms']['measured']['field_transport'] and p['arms']['sham']['receipt_status']=='refused' for p in self.cases))
 def test_initial_refusal(self):
  r=next(r for r in self.rows if r['status']!='complete');self.assertEqual(r['physical_ticks'],196);self.assertEqual(r['actual_held_attempts'],0)
 def test_score_audit(self):
  r=json.loads((ROOT/'score_actual.json').read_text());self.assertEqual(sum(x['score_rows'] for x in r),297);self.assertEqual(len(r),3)
