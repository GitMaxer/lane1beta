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
 def test_portable_fit_reduction_and_frozen_source(self):
  # Verify archived source identity rather than pretending the live source
  # generated the historical panel. The historical raw bytes remain unchanged.
  from hashlib import sha256
  with gzip.open(HERE/'frozen_benchmark_u16_one_step_voi.py.gz','rb') as f:
   self.assertEqual(sha256(f.read()).hexdigest(),self.d['source_sha256'])
  expected={tuple(k):v for k,v in self.d['learned_table']}
  rows=self.d['parts']['fit'];key=(0,1,0,0,0,0,1,1.0)
  self.assertEqual(expected[key]['mean'].hex(),'0x1.1555555555556p-1')
  self.assertEqual(fit_table(rows),expected)
  self.assertEqual(fit_table(list(reversed(rows))),expected)
  # A noncompensated left fold is the pre-3.12 failure mechanism.
  from collections import defaultdict
  owners=defaultdict(list)
  for r in rows:
   for a in r['actions']:
    f=a['features'];k=(f['guard'],f['reach'],f['guaranteed'],f['terminal'],f['guard_paths'],f['guard_total'],f['pair'],round(f['completion'],3))
    if k==key:owners[r['seed']].append(a['gain'])
  means=[sum(v)/len(v) for v in owners.values()];self.assertEqual(len(means),20)
  total=0.0
  for v in means:total+=v
  self.assertEqual((total/len(means)).hex(),'0x1.1555555555555p-1')
 def test_preregistered_opportunity(self):
  for part,gain in [('fit',6),('cal',5),('gate',5),('held',6)]:
   self.assertEqual(self.d['summary'][part]['delta_champ']['oracle_free']['gain'],gain)
   self.assertEqual(self.d['summary'][part]['delta_champ']['oracle_paid']['gain'],gain)
if __name__=='__main__':unittest.main()
