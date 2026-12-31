"""Adversarial Y04 verifier checks on retained native runs."""
import base64,gzip,json,tempfile,unittest
from pathlib import Path
from audit import audit

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE/'evidence'/'seed2971-factorized.jsonl.gz'

class TestAcquisitionAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(EVIDENCE,'rb')as f:cls.raw=f.read(180*1024**2+1)
        if len(cls.raw)>180*1024**2:raise RuntimeError('evidence cap')
    def run_raw(self,raw):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/'evidence.jsonl';p.write_bytes(raw);return audit(p)
    def modify(self,f):
        rows=[json.loads(line)for line in self.raw.splitlines()];f(rows);return ('\n'.join(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)for x in rows)+'\n').encode()
    def test_exact_native_receipt(self):self.assertEqual(self.run_raw(self.raw),json.loads((HERE/'evidence'/'seed2971-factorized.audit.json').read_text()))
    def test_wrong_score_bytes(self):
        def f(rows):
            v=next(r for r in rows if r['stage']=='panel')['ranks'][0];b=bytearray(base64.b64decode(v['score_f32_b64']));b[0]^=1;v['score_f32_b64']=base64.b64encode(b).decode()
        with self.assertRaisesRegex(RuntimeError,'full native vocabulary score/winner'):self.run_raw(self.modify(f))
    def test_fake_learned_pair(self):
        def f(rows):next(r for r in rows if r['stage']=='A_result')['paired_acquired']=[['A-0-0-heldout','A-0-1-heldout']]
        with self.assertRaisesRegex(RuntimeError,'independent acquired pair gate'):self.run_raw(self.modify(f))
    def test_wrong_source_answer(self):
        def f(rows):next(r for r in rows[0]['cases']if r['key']=='A-0-0-heldout')['response']='Liam'
        with self.assertRaisesRegex(RuntimeError,'independent declared anchor versus target'):self.run_raw(self.modify(f))
    def test_duplicate_panel(self):
        def f(rows):rows.insert(-1,dict(next(r for r in rows if r['stage']=='panel')))
        with self.assertRaisesRegex(RuntimeError,'fixed paired panel'):self.run_raw(self.modify(f))

if __name__=='__main__':unittest.main()
