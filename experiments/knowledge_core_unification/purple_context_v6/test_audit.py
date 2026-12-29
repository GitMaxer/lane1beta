import copy,json,os,unittest
from pathlib import Path
import audit
class TestP06(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.prior=json.loads(Path(os.environ['PURPLE_PRIOR']).read_text());cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text())
  cls.d=json.loads((raw/'hard.json').read_text())
  cls.m=json.loads((raw/'margin.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.prior,self.vocab);self.assertEqual(z['panels']['A_after_B8']['exact'],4);self.assertEqual(z['panels']['B8']['exact'],2)
 def test_margin(self):
  z=audit.verify(self.m,self.prior,self.vocab);self.assertEqual(z['credit']['floor_violations'],0);self.assertEqual(z['panels']['A_after_B8']['exact'],3)
 def reject(self,fn,mode=None):
  d=copy.deepcopy(self.m if mode=='margin' else self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.prior,self.vocab)
 def test_prior_receipt(self):self.reject(lambda d:d['lessons'][0].update(ticks=99))
 def test_missing_b(self):self.reject(lambda d:d['B_lessons'].pop())
 def test_non_event_exact(self):self.reject(lambda d:d['panels']['B8']['rows'][0].update(eventful=False))
 def test_hard_b_replay(self):self.reject(lambda d:d['B_lessons'][0].update(ticks=99))
 def test_release_outside(self):self.reject(lambda d:d['B_lessons'][0]['credit'][0].update(parallel_release=2.),'margin')
 def test_norm_outside(self):self.reject(lambda d:d['B_lessons'][-1]['credit'][0].update(actual_norm_ratio=1.6))
 def test_leverage(self):self.reject(lambda d:d['B_lessons'][-1]['credit'][0].update(self_leverage=9))
