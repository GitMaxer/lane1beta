import tempfile,unittest
from pathlib import Path
from split_raw import split,reassemble,encode
class SplitTests(unittest.TestCase):
 def test_roundtrip(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'data.json';q=Path(d)/'split';original=encode(dict(seed=302,policies=['native','hard0'],trials=[dict(policy=m,i=i) for m in ['native','hard0'] for i in range(12)],last='x'));p.write_bytes(original);split(p,q);self.assertEqual(reassemble(q),original)
 def test_tamper(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'data.json';q=Path(d)/'split';p.write_bytes(encode(dict(policies=['native'],trials=[dict(policy='native',i=i) for i in range(12)])));split(p,q);(q/'native.json').write_text('[]');self.assertRaises(AssertionError,reassemble,q)
if __name__=='__main__':unittest.main()
