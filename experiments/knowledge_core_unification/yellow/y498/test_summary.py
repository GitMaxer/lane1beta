import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((ROOT/'actual.json').read_text());cls.cases=[p for r in cls.rows for p in r['arms']]
 def test_physical(self):
  self.assertEqual(len(self.rows),5);self.assertEqual(sum(r['physical_ticks'] for r in self.rows),3360);self.assertEqual(sum(r['native_attempts'] for r in self.rows),190);self.assertEqual(sum(p['strict_physical'] for p in self.cases),16)
 def test_history(self):
  h=[r for r in self.rows if r['protected_history_admitted']];self.assertEqual(len(h),4);self.assertLess(max(r['historical_numeric_drift'] for r in h),1e-12);self.assertTrue(all(r['history']['carrier']['field_error']<=1e-4 for r in h))
 def test_readout_controls(self):
  self.assertTrue(all(p['baseline_correct'] for p in self.cases))
  for mode,n in [('extra_lexical',14),('carrier_lexical',12),('measured',12),('mask_only',12),('neutral',8),('sham',7)]:
   self.assertEqual(sum(p['arms'].get(mode,{}).get('correct',False) for p in self.cases),n)
 def test_native_field_receipts(self):
  ps=[p for p in self.cases if p['strict_physical']];self.assertTrue(all(p['arms']['measured']['field_transport'] and p['arms']['measured']['field_error']<=1e-4 and not p['arms']['sham']['field_transport'] for p in ps))
 def test_fresh_no_claim_new_speech(self):
  r=next(r for r in self.rows if r['seed']==28051);self.assertTrue(r['protected_history_admitted'] and not r['exact_original_scores']);self.assertEqual(sum(p['arms']['measured']['correct'] for p in r['arms']),2)
 def test_full_vocab(self):
  a=json.loads((ROOT/'score_actual.json').read_text());self.assertEqual(sum(r['score_rows'] for r in a),359);self.assertEqual(sum(r['score_rows'] for r in self.rows),359);m={r['sha256'] for r in json.loads((ROOT/'raw_manifest.json').read_text())};self.assertEqual(m,{r['raw_sha'] for r in a})
