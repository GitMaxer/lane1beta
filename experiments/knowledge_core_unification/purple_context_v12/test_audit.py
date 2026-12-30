import copy,json,os,unittest
from pathlib import Path
import audit
class TestSpectralAudit(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4133_ridge.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.vocab);self.assertEqual(z['panels']['A4']['exact'],4);self.assertEqual(z['panels']['A4']['eos'],6)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_invalid_spectrum(self):self.reject(lambda d:d['geometry'].update(operator_min=0.1))
 def test_unearned_exact(self):self.reject(lambda d:d['panels']['A4']['rows'][0].update(exact=not d['panels']['A4']['rows'][0]['exact']))
 def test_missing_lesson(self):self.reject(lambda d:d['lessons'].pop())
 def test_wrong_credit(self):self.reject(lambda d:d['credit'][0].update(actual_norm_ratio=2.))
 def test_wrong_mode(self):self.reject(lambda d:d.update(mode='sham'))
