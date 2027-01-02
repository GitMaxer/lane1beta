import gzip,json,unittest
from pathlib import Path
try:
    from .benchmark_u16_one_step_voi import scores,metric,diff,fit_table,GRANT
except ImportError:
    from benchmark_u16_one_step_voi import scores,metric,diff,fit_table,GRANT
HERE=Path(__file__).parent
class OneStep(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'U16_ONE_STEP_VOI_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
 def test_actual_outcome_bounds_and_group_separation(self):
  seeds=set();n=0;g=0
  for rs in self.d['parts'].values():
   self.assertEqual(len(rs),32)
   for r in rs:
    self.assertTrue(r['eligible']);self.assertNotIn(r['seed'],seeds);seeds.add(r['seed'])
    for a in r['actions']:
     f=a['features'];n+=1;g+=f['guaranteed']
     self.assertLessEqual(f['guaranteed'],a['gain']);self.assertLessEqual(a['gain'],f['reach'])
     self.assertEqual(a['external'],17);self.assertLessEqual(a['external']+a['post_work']+r['cheap_fee']+r['rich_fee']+r['model_fee'],GRANT)
  self.assertEqual((len(seeds),n,g),(128,383,80))
 def test_actual_fitted_bucket_and_strict_veto(self):
  self.assertTrue(self.d['headroom_gate']);self.assertFalse(self.d['gate_pass']);self.assertIsNone(self.d['cal_threshold'])
  t=fit_table(self.d['parts']['fit']);self.assertEqual(t,{tuple(k):v for k,v in self.d['learned_table']})
  self.assertEqual(len(t),5);self.assertTrue(all(x['n']>=6 and x['lower']==0 for x in t.values()))
  for thr in (0,.1,.25):
   z=scores(self.d['parts']['cal'],'learn',self.d['champion'],t,thr)
   self.assertEqual(metric(z)['switches'],0);self.assertEqual(metric(z)['quality'],23)
 def test_preregistered_opportunity(self):
  for part,gain in [('fit',6),('cal',5),('gate',5),('held',6)]:
   self.assertEqual(self.d['summary'][part]['delta_champ']['oracle_free']['gain'],gain)
   self.assertEqual(self.d['summary'][part]['delta_champ']['oracle_paid']['gain'],gain)
if __name__=='__main__':unittest.main()
