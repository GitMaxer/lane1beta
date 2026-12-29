import copy,json,os,unittest
from pathlib import Path
import audit
class TestEnrollment(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.prior=json.loads((Path(os.environ['PURPLE_PRIOR'])/'4093_center.json').read_text());cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text())
  cls.d=json.loads((raw/'4093_recenter.json').read_text());cls.f=json.loads((raw/'4093_fixed.json').read_text())
 def test_recenter_immediate(self):
  z=audit.verify(self.d,self.prior,self.vocab);self.assertEqual(z['policy_equality']['read'],0);self.assertEqual(z['panels']['A_geometry']['exact'],3)
 def test_frozen_frame(self):
  z=audit.verify(self.f,self.prior,self.vocab);self.assertEqual(z['policy_equality']['scores'],4);self.assertEqual(z['panels']['A_geometry']['exact'],4)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.prior,self.vocab)
 def test_prior_receipt(self):self.reject(lambda d:d['lessons'][0].update(ticks=99))
 def test_false_policy_owner(self):self.reject(lambda d:d.update(policy_no_owner_write=False))
 def test_missing_b(self):self.reject(lambda d:d['B_lessons'].pop())
 def test_forged_exact(self):self.reject(lambda d:d['panels']['A_geometry']['rows'][0].update(exact=not d['panels']['A_geometry']['rows'][0]['exact']))
 def test_credit_tamper(self):self.reject(lambda d:d['B_lessons'][0]['credit'][0].update(actual_norm_ratio=2.))
