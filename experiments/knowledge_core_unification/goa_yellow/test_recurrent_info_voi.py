import gzip,json,unittest
from pathlib import Path
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from benchmark_recurrent_info_voi import play,fit_table,gate,STATE_CAP
finally:
    _sys.path.pop(0)
HERE=Path(__file__).parent
class Info(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'RECURRENT_INFO_VOI_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
 def test_all_actual_current_features_and_bounds(self):
  n=rev=attempt=complete=0
  def scan(s):
   nonlocal n,rev,attempt,complete
   n+=1;self.assertTrue(all(x['complete'] for x in s['modes'].values()))
   if s['info']['reason']!='leaf_or_current_unqualified':
    attempt+=1;complete+=int(s['info']['complete'])
   for a in s['actions']:
    if 'child' not in a:continue
    rev+=1
    if s['info']['complete']:
     f=a['features'];d=a['child']['quality']-s['quality']
     self.assertLessEqual(f['single_min'],d);self.assertLessEqual(d,f['single_max'])
    else:self.assertNotIn('single_min',a['features'])
    self.assertNotIn('conditional_bound_error',a);scan(a['child'])
  for rs in self.d['parts'].values():
   for r in rs:scan(r['tree'])
  self.assertEqual((n,rev,attempt,complete),(3446,3190,1159,1020))
 def test_actual_paid_oracle_and_caps(self):
  for rs in self.d['parts'].values():
   for r in rs:
    for k in (1,2):
     x=play(r['tree'],'oracle_free',k,r['seed']);y=play(r['tree'],'oracle_paid',k,r['seed'])
     self.assertEqual(x['quality'],y['quality'])
     self.assertLessEqual(y['work'],(k+1)*STATE_CAP+k*17)
 def test_model_gate_and_shift_cost(self):
  d=self.d;self.assertTrue(d['opportunity_gate']);self.assertFalse(d['cal_pass'] or d['gate_pass'])
  tab,num=fit_table(d['parts']['fit'],d['champion']['2'],2);self.assertEqual(num,d['cp_tests'])
  self.assertEqual(tab,{tuple(k):v for k,v in d['table']})
  ok,z=gate(d['parts']['cal'],d['champion']['2'],2,tab);self.assertFalse(ok);self.assertEqual(z,d['cal_diagnostic']);self.assertEqual(z['switches'],0)
  h=d['summary']['held']['2']['metrics'];self.assertEqual((h['info_pair']['quality'],h['cheap_unlock']['quality']),(121,108));self.assertGreater(h['info_pair']['work'],16*h['cheap_unlock']['work'])
if __name__=='__main__':unittest.main()
