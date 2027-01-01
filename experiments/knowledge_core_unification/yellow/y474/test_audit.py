"""Archived actual Y474 panels, no native retraining, no held tuning."""
import copy,json,unittest,os,hashlib
from pathlib import Path
from .audit import audit

class Archive(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=os.getenv('Y474_RAW_DIRECTORY')
  if not raw:raise unittest.SkipTest('complete native raws retained in workspace; manifest committed')
  base=Path(raw);manifest=json.loads(Path(__file__).with_name('raw_manifest.json').read_text());assert all(hashlib.sha256((base/f).read_bytes()).hexdigest()==v for f,v in manifest.items());cls.rows=[json.loads((base/f).read_text()) for f in sorted(manifest)]
  cls.rows=[r for r in cls.rows if r['status']!='running']
  if not cls.rows:raise unittest.SkipTest('actual archive pending')
 def test_actual_complete_or_explicit_refusal(self):
  for r in self.rows:
   with self.subTest(seed=r['seed']):
    q=audit(r);self.assertEqual(q['seed'],r['seed']);self.assertGreater(q['attempts'],0)
 def test_tampered_generation(self):
  r=copy.deepcopy(self.rows[0]);r['extension'][0]['after_generation']='0'*64
  with self.assertRaises(AssertionError):audit(r)
 def test_tampered_prior_code_contract(self):
  r=copy.deepcopy(self.rows[0]);r['extension'][0]['old'][0]['exact']=False
  with self.assertRaises(AssertionError):audit(r)
 def test_tampered_refusal(self):
  r=copy.deepcopy(self.rows[0]);r['extension'][0]['refusals'][0]['zero_physical_ticks']=False
  with self.assertRaises(AssertionError):audit(r)
 def test_tampered_route_source(self):
  r=copy.deepcopy(self.rows[0]);r['transport'][0]['source_pin']='0'*64
  with self.assertRaises(AssertionError):audit(r)
 def test_missing_held_seal_rejected(self):
  r=next((x for x in self.rows if x['status']=='complete'),None)
  if r is None:self.skipTest('no successful actual seal')
  r=copy.deepcopy(r);r['seal']['held_candidates_not_tuned']=False
  with self.assertRaises(AssertionError):audit(r)
if __name__=='__main__':unittest.main()

def test_frozen_verified_archive():
 p=Path(__file__).parent;a=json.loads((p/'audit_all.json').read_text());assert len(a)==3 and sum(r['ticks'] for r in a)==1496 and sum(r['routes'] for r in a)==162 and sum(r['refusals'] for r in a)==36
 for name,n in [('prior_B',6),('stock_C',0),('margin_repair',18),('matched_sham',8)]:assert sum(r['arms'][name]['correct'] for r in a)==n
 assert all(r['extensions']==2 and r['solves'][-1]['actual_norm']<r['cap'] for r in a)
