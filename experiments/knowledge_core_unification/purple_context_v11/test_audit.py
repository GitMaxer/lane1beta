import copy,json,os,unittest
from pathlib import Path
import audit
class TestReciprocal(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4121_paired.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.vocab);self.assertEqual(z['panels']['R6']['reverse_trained_context']['exact'],2);self.assertEqual(z['panels']['R6']['reverse_untrained_combo']['exact'],0)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_leaked_reverse_lesson(self):self.reject(lambda d:d['lessons'][0].update(key='train-1-1-receiver-0'))
 def test_wrong_role_row(self):self.reject(lambda d:d['lessons'][0]['prep'].update(row=99))
 def test_forged_exact(self):self.reject(lambda d:d['panels']['R6']['rows'][-1].update(exact=True))
 def test_wrong_mode(self):self.reject(lambda d:d.update(mode='forward'))
 def test_missing_lesson(self):self.reject(lambda d:d['lessons'].pop())
 def test_credit_tamper(self):self.reject(lambda d:d['credit'][0].update(self_leverage=9))
