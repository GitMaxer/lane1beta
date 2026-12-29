import copy,json,os,unittest
from pathlib import Path
import audit
class TestPhase(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.prior=json.loads((Path(os.environ['PURPLE_PRIOR'])/'4113_center.json').read_text());cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4113_onset.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.prior,self.vocab);self.assertEqual(z['initial_onsets_equal'],6);self.assertEqual(z['panels']['A4']['first'],4);self.assertEqual(z['panels']['A4']['exact'],0)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.prior,self.vocab)
 def test_mismatch_initial(self):self.reject(lambda d:d['panels']['initial']['rows'][0]['reads'][0].update(winner=999))
 def test_wrong_mode(self):self.reject(lambda d:d.update(mode='center'))
 def test_fraudulent_answer(self):self.reject(lambda d:d['panels']['A4']['rows'][0].update(exact=True))
 def test_missing_lesson(self):self.reject(lambda d:d['lessons'].pop())
 def test_credit_tamper(self):self.reject(lambda d:d['credit'][0].update(self_leverage=9))
