import json,unittest,os
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
from .audit import audit
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path(os.environ.get('Y459_RAW_DIRECTORY',str(Path(__file__).parent)));pins=json.loads(Path(__file__).with_name('raw_manifest.json').read_text());cls.docs={}
  for n,pin in pins.items():
   f=p/n
   if not f.is_file():raise unittest.SkipTest('Y459 exact actual raw archive external; set Y459_RAW_DIRECTORY')
   raw=f.read_bytes();assert sha256(raw).hexdigest()==pin;cls.docs[n]=json.loads(raw)
  cls.chart=(cls.docs['capture_27561_chart.json'],cls.docs['eval_27561_chart.json']);cls.consistent=(cls.docs['capture_27561_consistent.json'],cls.docs['eval_27561_consistent.json'])
 def test_actual_pair(self):
  a=audit(*self.chart);b=audit(*self.consistent);self.assertEqual(a['held_counts']['direct_margin'],{'old':2,'new':2});self.assertEqual(a['held_counts']['direct_sham'],{'old':2,'new':0});self.assertEqual(a['B_held_geometry']['ratio'],0);self.assertGreater(b['B_held_geometry']['ratio'],1);self.assertEqual(b['solves'][0]['status'],'global_budget_infeasible')
 def test_all_pairs(self):
  rows=[audit(self.docs[f'capture_{s}_{a}.json'],self.docs[f'eval_{s}_{a}.json']) for s in (27561,27563,27567) for a in ('chart','consistent')]
  self.assertEqual(sum(r['train_ticks']+r['inference_ticks'] for r in rows),1940)
  charts=[r for r in rows if r['arm']=='source_chart'];controls=[r for r in rows if r['arm']=='consistent'];self.assertTrue(all(r['held_counts']['direct_margin']=={'old':2,'new':2} and r['held_counts']['direct_sham']=={'old':2,'new':0} and r['B_held_geometry']['ratio']<1e-6 for r in charts));self.assertTrue(all(r['B_held_geometry']['ratio']>1 and 'direct_margin' not in r['held_counts'] for r in controls))
 def test_source_pin_refusal(self):
  c,e=deepcopy(self.chart);e['transport'][0]['source_pin']='0'*64
  with self.assertRaises(AssertionError):audit(c,e)
 def test_seal_refusal(self):
  c,e=deepcopy(self.chart);e['seal']['direct_sha']='0'*64
  with self.assertRaises(AssertionError):audit(c,e)
 def test_cap_refusal(self):
  c,e=deepcopy(self.chart);e['solves'][0]['actual_norm']=100
  with self.assertRaises(AssertionError):audit(c,e)
if __name__=='__main__':unittest.main()
