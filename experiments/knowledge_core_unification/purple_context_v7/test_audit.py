import copy,json,os,unittest
from pathlib import Path
import audit
class TestP07(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4091_center.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.vocab);self.assertEqual(z['panels']['A4']['exact'],4);self.assertEqual(z['panels']['A_after_B']['exact'],4);self.assertEqual(z['panels']['B2']['exact'],2)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_fraudulent_gate(self):self.reject(lambda d:d.update(gate=False))
 def test_missing_b(self):self.reject(lambda d:d['B_lessons'].pop())
 def test_wrong_credit(self):self.reject(lambda d:d.update(mode='stock'))
 def test_wrong_window(self):self.reject(lambda d:d.update(window='adaptive'))
 def test_fraudulent_b(self):self.reject(lambda d:d['panels']['B2']['rows'][0].update(exact=False))
