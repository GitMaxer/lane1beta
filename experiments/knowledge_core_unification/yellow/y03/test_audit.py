"""Adversarial Y03 raw verification tests on saved native evidence."""
import base64,gzip,json,tempfile,unittest
from pathlib import Path
from audit import audit

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE/'evidence'/'seed2963.jsonl.gz'

class TestCrossedAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(EVIDENCE,'rb')as f:cls.raw=f.read(150*1024**2+1)
        if len(cls.raw)>150*1024**2:raise RuntimeError('evidence cap')
    def run_raw(self,raw):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/'evidence.jsonl';p.write_bytes(raw);return audit(p)
    def mutate(self,fn):
        rows=[json.loads(line)for line in self.raw.splitlines()];fn(rows)
        return ('\n'.join(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)for x in rows)+'\n').encode()
    def test_exact_archive(self):self.assertEqual(self.run_raw(self.raw),json.loads((HERE/'evidence'/'seed2963.audit.json').read_text()))
    def test_corrupted_full_score(self):
        def change(rows):
            v=next(r for r in rows if r['stage']=='panel')['ranks'][0];b=bytearray(base64.b64decode(v['score_f32_b64']));b[0]^=1;v['score_f32_b64']=base64.b64encode(b).decode()
        with self.assertRaisesRegex(RuntimeError,'native full score digest/winner'):self.run_raw(self.mutate(change))
    def test_forged_partner_authority(self):
        def change(rows):
            q=next(r for r in rows if r['stage']=='panel'and r['tag']=='known'and r['mode']=='factorized');next(e for e in q['scoped']if e['stage']=='factorization')['partner']='invented'
        with self.assertRaisesRegex(RuntimeError,'factor source witness and role'):self.run_raw(self.mutate(change))
    def test_incorrect_projection_even_rehashed(self):
        import hashlib, numpy as np
        def change(rows):
            q=next(r for r in rows if r['stage']=='panel'and r['tag']=='known'and r['mode']=='factorized');f=next(e for e in q['scoped']if e['stage']=='factorization')['factor'];v=np.frombuffer(base64.b64decode(f['b64']),dtype=np.float32).copy();v=np.roll(v,1);b=v.tobytes();f['b64']=base64.b64encode(b).decode();f['sha256']=hashlib.sha256(b).hexdigest()
        with self.assertRaisesRegex(RuntimeError,'independent partner-only projection'):self.run_raw(self.mutate(change))
    def test_duplicate_panel(self):
        def change(rows):rows.insert(-1,dict(next(r for r in rows if r['stage']=='panel')))
        with self.assertRaisesRegex(RuntimeError,'fixed paired panel'):self.run_raw(self.mutate(change))
    def test_transport_in_revoked_partner(self):
        def change(rows):
            q=next(r for r in rows if r['stage']=='panel'and r['tag']=='partner_revoked'and r['mode']=='factorized');next(e for e in q['scoped']if e['stage']=='context_transport')['applied']=True
        with self.assertRaisesRegex(RuntimeError,'actual mix invocation inventory|unsupported/revoked partner'):self.run_raw(self.mutate(change))

if __name__=='__main__':unittest.main()
