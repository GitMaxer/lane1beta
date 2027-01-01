"""Portable actual archive checks: no new physics or held tuning."""
import copy,json,unittest,os,hashlib
from pathlib import Path
from .receipt_audit import check

class ReceiptTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=os.getenv('Y479_RAW_DIRECTORY')
  if not raw:raise unittest.SkipTest('complete native raws retained in workspace; manifest committed')
  d=Path(raw);manifest=json.loads(Path(__file__).with_name('raw_manifest.json').read_text());assert all(hashlib.sha256((d/q['file']).read_bytes()).hexdigest()==q['sha256'] for q in manifest);cls.rows=[json.loads((d/q['file']).read_text()) for q in manifest]
  cls.rows=[r for r in cls.rows if r['status']=='complete']
  if not cls.rows:raise unittest.SkipTest('actual native archive pending')
 def test_actual(self):
  for r in self.rows:self.assertEqual(len(check(r)),4)
 def test_false_structural_zeros(self):
  r=copy.deepcopy(self.rows[0]);p=next(x for x in r['cases'] if 'support_plan' in x);p['support_plan']['declared_structural_zeros']-=1
  with self.assertRaises(AssertionError):check(r)
 def test_no_invented_edges(self):
  r=copy.deepcopy(self.rows[0]);p=next(x for x in r['cases'] if 'support_plan' in x);p['support_plan']['edges']=[[0,1]]
  with self.assertRaises(AssertionError):check(r)
 def test_wrong_source(self):
  r=copy.deepcopy(self.rows[0]);r['cases'][0]['source_pin']='0'*64
  with self.assertRaises(AssertionError):check(r)
 def test_false_current_event_count(self):
  r=copy.deepcopy(self.rows[0]);a=next(a for p in r['cases'] for a in p['arms'] if a['carrier'][0].get('receipt') and a['carrier'][0]['receipt']['status']=='qualified_support_assisted');a['carrier'][0]['receipt']['observed']+=1
  with self.assertRaises(AssertionError):check(r)
 def test_wrong_native_clock(self):
  r=copy.deepcopy(self.rows[0]);a=next(a for p in r['cases'] for a in p['arms'] if a['status']=='complete');a['carrier'][0]['physical_ticks']=7
  with self.assertRaises(AssertionError):check(r)
if __name__=='__main__':unittest.main()
