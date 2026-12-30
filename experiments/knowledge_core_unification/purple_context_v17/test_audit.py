import copy,json,os,unittest
from pathlib import Path
import audit
class TestRecovery(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.prior_dir=Path(os.environ['PURPLE_PRIOR']);cls.prior=json.loads((cls.prior_dir/'4113_center.json').read_text());cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4113_center.json').read_text());cls.r=json.loads((raw/'4113_raw.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.prior,self.vocab);self.assertEqual(z['panels']['A4']['exact'],0);self.assertEqual(z['panels']['A4_recover']['exact'],1);self.assertEqual(z['recovery']['ticks'],24)
 def test_raw_control(self):
  z=audit.verify(self.r,json.loads((self.prior_dir/'4113_raw.json').read_text()),self.vocab);self.assertEqual(z['recovery']['ticks'],0);self.assertEqual(z['panels']['A4_recover']['exact'],4)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.prior,self.vocab)
 def test_false_prior(self):self.reject(lambda d:d['lessons'][0].update(ticks=99))
 def test_false_recovery(self):self.reject(lambda d:d['recovery'][0].update(ticks=99))
 def test_fraudulent_answer(self):self.reject(lambda d:d['panels']['A4_recover']['rows'][0].update(exact=not d['panels']['A4_recover']['rows'][0]['exact']))
 def test_missing_panel(self):self.reject(lambda d:d['panels'].pop('A4_recover'))
