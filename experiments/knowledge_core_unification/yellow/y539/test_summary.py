import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.x=json.loads((ROOT/'actual.json').read_text());cls.a=[a for r in cls.x for a in r['attempts']]
 def test_repeated_owners(self):
  self.assertEqual([r['seed'] for r in self.x],[28233,28237,28231]);self.assertTrue(all(r['replayed_same_D'] and r['replayed_same_source'] and r['B_restored_exact'] and not r['fit_gate'] for r in self.x));self.assertEqual([r['positive_capacity'] for r in self.x],[[6,7],[7,7],[7,7]])
 def test_all_physical_attempts(self):
  self.assertEqual(len(self.a),6);self.assertEqual([sum(a['arms'][m]['field'] for a in self.a) for m in ('always_stock','preview_stock','preview_active','preview_reverse')],[0,6,6,0]);self.assertTrue(all(a['support_per_zone']==[8,8] and a['nominal_batches']==[2,2] and all(a['arms'][m]['observed']==16 for m in ('preview_stock','preview_active','preview_reverse')) for a in self.a))
  self.assertLess(max(a['arms'][m]['field_error'] for a in self.a for m in ('preview_stock','preview_active')),1e-4)
 def test_exact_costs(self):
  for m,t,p,u in [('always_stock',384,0,0),('preview_stock',47,123,0),('preview_active',37,73,9151),('preview_reverse',36,84,8902)]:
   v=[a['arms'][m] for a in self.a];self.assertEqual((sum(z['committed'] for z in v),sum(z['preview'] for z in v),sum(z['tonic_units'] for z in v)),(t,p,u))
  self.assertTrue(all(a['arms']['preview_stock']['branch_mass']==a['arms']['preview_active']['branch_mass']==a['arms']['preview_reverse']['branch_mass'] and not a['strict_reverse']['strict'] for a in self.a))
 def test_speech_fit_gate(self):
  for m,n in [('carrier_lexical',7),('measured',7),('mask_only',6),('amplitude_swap',2),('neutral',6)]:
   v=[z['modes'][m] for a in self.a for z in a['fit']['rows']];self.assertEqual(len(v),12);self.assertEqual(sum(r['complete'] for r in v),n)
  self.assertTrue(all('held' not in a for a in self.a));empty=[z['modes']['measured'] for a in self.a for z in a['fit']['rows'] if z['modes']['measured']['output']==''];self.assertEqual(len(empty),3);self.assertTrue(all(z['first']==50256 and z['eos'] and z['first_eventful'] for z in empty))
 def test_real_ticks_and_scores(self):
  for k,n in [('native_committed_ticks',1820),('carrier_committed_ticks',504),('speculative_ticks',280),('speech_attempts',126),('full_vocab_score_rows',228)]:self.assertEqual(sum(r[k] for r in self.x),n)
  self.assertEqual([r['full_vocab_score_rows'] for r in self.x],[80,75,73]);self.assertTrue(all(r['score_receipt_count']==r['full_vocab_score_rows'] for r in self.x))
