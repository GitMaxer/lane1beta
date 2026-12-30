"""Adversarial tests for the independent Y02 verifier on saved native evidence."""
import base64
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from y02_audit import audit

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE/'y02_evidence'/'seed2947.jsonl.gz'

class TestActualAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(EVIDENCE,'rb')as f:
            cls.raw=f.read(150*1024**2+1)
        if len(cls.raw)>150*1024**2:raise RuntimeError('evidence cap')
    def run_raw(self,raw):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/'evidence.jsonl';p.write_bytes(raw);return audit(p)
    def mutate(self,fn):
        rows=[json.loads(line)for line in self.raw.splitlines()]
        fn(rows)
        return ('\n'.join(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)for x in rows)+'\n').encode()
    def test_exact_native_receipt(self):
        self.assertEqual(self.run_raw(self.raw),json.loads((HERE/'y02_evidence'/'seed2947.audit.json').read_text()))
    def test_corrupted_full_score(self):
        def change(rows):
            r=next(r for r in rows if r['stage']=='panel');v=r['ranks'][0];b=bytearray(base64.b64decode(v['score_f32_b64']));b[0]^=1;v['score_f32_b64']=base64.b64encode(b).decode()
        with self.assertRaisesRegex(RuntimeError,'native full score digest/winner'):self.run_raw(self.mutate(change))
    def test_false_transport_authority(self):
        def change(rows):
            r=next(r for r in rows if r['stage']=='panel' and r['tag']=='unsupported' and r['mode']=='context');next(e for e in r['scoped']if e['stage']=='context_transport')['authority_created']=True
        with self.assertRaisesRegex(RuntimeError,'transport authority'):self.run_raw(self.mutate(change))
    def test_forged_row_selection(self):
        def change(rows):
            r=next(r for r in rows if r['stage']=='panel' and r['tag']=='known' and r['mode']=='context');e=next(e for e in r['scoped']if e['stage']=='scoped_selected_row');e['row']=(e['row']+1)%4
        with self.assertRaisesRegex(RuntimeError,'actual|real known scoped row'):self.run_raw(self.mutate(change))
    def test_duplicate_panel_not_silently_overwritten(self):
        def change(rows):
            r=next(r for r in rows if r['stage']=='panel');rows.insert(-1,dict(r))
        with self.assertRaisesRegex(RuntimeError,'fixed paired panel'):self.run_raw(self.mutate(change))

if __name__=='__main__':unittest.main()
