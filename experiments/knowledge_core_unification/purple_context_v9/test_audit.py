import copy,json,os,unittest
from pathlib import Path
import audit
class TestThreeContext(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4113_center.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.vocab);self.assertEqual(z['panels']['A4']['exact'],0);self.assertEqual(z['panels']['A4']['first'],4);self.assertEqual(z['panels']['A4']['eos'],0)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_missing_lesson(self):self.reject(lambda d:d['lessons'].pop())
 def test_unearned_exact(self):self.reject(lambda d:d['panels']['A4']['rows'][0].update(exact=True))
 def test_changed_source_row(self):self.reject(lambda d:d['lessons'][0]['prep'].update(row=99))
 def test_changed_angle(self):self.reject(lambda d:d['geometry']['after_cosines'].__setitem__(0,2.))
 def test_credit_tamper(self):self.reject(lambda d:d['credit'][0].update(actual_norm_ratio=2.))
 def test_missing_held_panel(self):self.reject(lambda d:d['panels']['A4']['rows'].pop())
