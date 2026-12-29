import tempfile,unittest
from pathlib import Path
from verify import effect,interactions
from split_raw import split,reassemble,encode
class ScalarTests(unittest.TestCase):
 def test_additive_factorial(self):
  x={m:2+3*bool(m&1)-bool(m&2)+.5*bool(m&4) for m in range(8)};self.assertEqual(effect(x),{'episodic':3.,'tdr':-1.,'ca3':.5});self.assertTrue(all(v==0 for v in interactions(x).values()))
 def test_interaction(self):
  x={m:2*bool(m&1)*bool(m&2) for m in range(8)};self.assertEqual(interactions(x)['episodic×tdr'],2.)
 def test_raw_roundtrip(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'data.json';q=Path(d)/'split';original=encode(dict(seed=302,trials=[dict(mask=m,i=i) for m in range(8) for i in range(12)],last='x'));p.write_bytes(original);split(p,q);self.assertEqual(reassemble(q),original)
if __name__=='__main__':unittest.main()
