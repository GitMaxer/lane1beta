"""Adversarial Y06 context-pair writer audit on retained actual receipt."""
import base64,gzip,hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from audit import audit
HERE=Path(__file__).resolve().parent
EVIDENCE=HERE/'evidence'/'seed2971-pair_guard.jsonl.gz'
class TestContextPairAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(EVIDENCE,'rb')as f:cls.raw=f.read(180*1024**2+1)
        if len(cls.raw)>180*1024**2:raise RuntimeError('evidence cap')
    def run_raw(self,raw):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/'evidence.jsonl';p.write_bytes(raw);return audit(p)
    def mutate(self,fn):
        rows=[json.loads(line)for line in self.raw.splitlines()];fn(rows);return ('\n'.join(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)for x in rows)+'\n').encode()
    def test_exact_native_receipt(self):self.assertEqual(self.run_raw(self.raw),json.loads((HERE/'evidence'/'seed2971-pair_guard.audit.json').read_text()))
    def test_wrong_anchor_group(self):
        def f(rows):next(r for r in rows if r['stage']=='pair_guard')['anchor_group']='invented'
        with self.assertRaisesRegex(RuntimeError,'actual source context grouping'):self.run_raw(self.mutate(f))
    def test_forged_prior_other_context(self):
        def f(rows):next(r for r in rows if r['stage']=='pair_guard'and r['role']=='ONSET'and r['protected'])['protected'][0]['source']='A-3-7-train'
        with self.assertRaisesRegex(RuntimeError,'exact prior observed context feature inventory'):self.run_raw(self.mutate(f))
    def test_bad_projection_even_rehashed(self):
        def f(rows):
            v=next(r for r in rows if r['stage']=='pair_guard'and r['role']=='ONSET'and r['math']['rank']>0)['projected'];a=np.frombuffer(base64.b64decode(v['b64']),dtype=np.float32).copy();a[0]+=1.;b=a.tobytes();v['b64']=base64.b64encode(b).decode();v['sha256']=hashlib.sha256(b).hexdigest()
        with self.assertRaisesRegex(RuntimeError,'independent represented projection'):self.run_raw(self.mutate(f))
    def test_wrong_rival(self):
        def f(rows):next(r for r in rows if r['stage']=='pair_guard'and r['role']=='ONSET')['rival_token']=50256
        with self.assertRaisesRegex(RuntimeError,'actual context rival and arm'):self.run_raw(self.mutate(f))
if __name__=='__main__':unittest.main()
