import copy,json,os,unittest
from pathlib import Path
import audit
class TestP08(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text())
  cls.h=json.loads((raw/'4103_hard.json').read_text());cls.d=json.loads((raw/'4103_dose.json').read_text());cls.f=json.loads((raw/'4101_hard.json').read_text())
 def test_reference(self):
  audit.pair(self.h,self.d);z=audit.verify(self.h,self.vocab);self.assertEqual(z['panels']['A_after_B8']['exact'],4);self.assertEqual(z['panels']['B8']['exact'],2)
 def test_failed_gate(self):
  z=audit.verify(self.f,self.vocab);self.assertFalse(z['gate']);self.assertEqual(z['B_updates'],0)
 def test_transient_loss(self):
  z=audit.verify(self.h,self.vocab);self.assertEqual(z['panels']['A_after_B2']['exact'],0);self.assertEqual(z['panels']['A_after_B2']['eventful'],2)
 def test_mismatch(self):
  d=copy.deepcopy(self.d);d['lessons'][1]['ticks']+=1
  with self.assertRaises(AssertionError):audit.pair(self.h,d)
 def reject(self,fn,raw=None):
  d=copy.deepcopy(raw if raw is not None else self.h);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_false_exact(self):self.reject(lambda d:d['panels']['A_after_B8']['rows'][0].update(exact=False))
 def test_false_gate(self):self.reject(lambda d:d.update(gate=True),self.f)
 def test_unearned_b(self):self.reject(lambda d:d['B_lessons'].append(d['lessons'][0]),self.f)
 def test_missing_b(self):self.reject(lambda d:d['B_lessons'].pop())
 def test_norm_tamper(self):self.reject(lambda d:d['B_lessons'][-1]['credit'][0].update(actual_norm_ratio=2.))
