import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.x=json.loads((ROOT/'actual.json').read_text());cls.correct=[];cls.reverse=[]
  for r in cls.x:
   for s in r['source_fit']:cls.correct.append(s['attempts'][s['selected']])
   for rr in r['rounds']:cls.correct.extend(rr['replays'].values())
   cls.correct.extend(r['sham_fit']['replays'].values())
   for a in r['held']:cls.correct.extend(a['replays'].values());cls.reverse.extend(a['reverse'].values())
 def test_fresh_and_history(self):
  self.assertEqual([r['seed'] for r in self.x],[28391,28393,28397]);self.assertTrue(all(r['status']=='complete' and r['old_chart_exact'] and r['fit_gate'] and r['B_restored_exact'] for r in self.x));self.assertEqual(sum(r['protected_history_admitted'] for r in self.x),2);self.assertEqual(self.x[0]['history'],'actual_dose_refused');self.assertTrue(all(r['historical_numeric_drift']<=1e-8 and r['stale_historical_read_refused'] for r in self.x[1:]))
 def test_physical(self):
  self.assertEqual((len(self.correct),len(self.reverse)),(36,18));self.assertTrue(all(a['physical']['field'] and a['physical']['observed']==16 for a in self.correct));self.assertTrue(all(not a['physical']['field'] for a in self.reverse));self.assertLess(max(a['physical']['field_error'] for a in self.correct),1e-4);self.assertTrue(all(a['physical_replay_exact'] and a['complement_exact'] for a in self.correct+self.reverse));self.assertEqual(sum(a['physical']['selected_parity'] for a in self.correct+self.reverse),168)
 def test_bound_and_sham(self):
  self.assertEqual([r['candidate_FIT_seal']['baseline_complete'] for r in self.x],[False,True,False]);self.assertTrue(all(r['candidate_FIT_seal']['old_and_current_min_margin']>=.02 and r['sealed_projectors']['C_total']<=r['protocol']['stock_cap'] and abs(r['sealed_projectors']['delta']-r['sealed_projectors']['sham_delta'])<=1e-6 and r['evidence_count']==20 for r in self.x))
 def test_held(self):
  for k,n,b in [('D',8,8),('C',12,12),('S',8,8)]:
   rows=[z for r in self.x for a in r['held'] for z in a['replays'][k]['panel']];self.assertEqual(len(rows),12)
   self.assertEqual(sum(z['modes']['measured']['complete'] for z in rows),n);self.assertEqual(sum(z['modes']['carrier_lexical']['complete'] for z in rows),n);self.assertEqual(sum(z['modes']['mask_only']['complete'] for z in rows),6);self.assertEqual(sum(z['modes']['neutral']['complete'] for z in rows),6)
   self.assertEqual(sum(bool(z['modes']['amplitude_swap']['output']) and z['modes']['amplitude_swap']['eos'] and not z['modes']['amplitude_swap']['complete'] for z in rows),b)
  self.assertTrue(all(not v['strict'] for r in self.x for a in r['held'] for v in a['strict_reverse'].values()))
 def test_ticks(self):
  for k,n in [('native_committed_ticks',4238),('carrier_committed_ticks',396),('speculative_ticks',852),('speech_attempts',390),('full_vocab_score_rows',724),('actual_held',252),('unverified_score_rows',0)]:self.assertEqual(sum(r[k] for r in self.x),n)
