import gzip,json,tempfile,unittest
from pathlib import Path
from audit import audit
HERE=Path(__file__).resolve().parent
class TestCueOnly(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.raw=gzip.decompress((HERE/'evidence/seed2959.jsonl.gz').read_bytes())
 def check(self,raw):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'e.jsonl';p.write_bytes(raw);return audit(p)
 def alter(self,fn):
  r=[json.loads(l)for l in self.raw.splitlines()];fn(r);return ('\n'.join(json.dumps(x,sort_keys=True,separators=(',',':'))for x in r)+'\n').encode()
 def test_exact(self):self.assertEqual(self.check(self.raw),json.loads((HERE/'evidence/seed2959.audit.json').read_text()))
 def test_answer_leak(self):
  def f(r):x=next(x for x in r[0]['cases']if x['response']);x['prompt_ids'].append(x['response_ids'][0])
  with self.assertRaisesRegex(RuntimeError,'withheld answer'):self.check(self.alter(f))
 def test_fact_trace_injection(self):
  def f(r):next(e for x in r if x['stage']=='panel'for e in x['scoped']if e['stage']=='relation_apical')['trace_status']='unique'
  with self.assertRaisesRegex(RuntimeError,'fact trace withheld'):self.check(self.alter(f))
 def test_false_cold_authority(self):
  def f(r):next(e for x in r if x['stage']=='panel'and x['tag']=='cold'for e in x['scoped']if e['stage']=='relation_selected')['authority']=True
  with self.assertRaisesRegex(RuntimeError,'cold candidate'):self.check(self.alter(f))
if __name__=='__main__':unittest.main()
