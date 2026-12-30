import copy,json,os,unittest
from pathlib import Path
import audit
class TestTransient(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.prior=json.loads(Path(os.environ['PURPLE_PRIOR']).read_text());cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4103_cross.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.prior,self.vocab);self.assertEqual(z['panels']['Abody_BW_A']['exact'],4);self.assertEqual(z['panels']['Bbody_AW_A']['exact'],0)
 def test_recovery(self):
  z=audit.verify(self.d,self.prior,self.vocab);self.assertEqual(z['panels']['Bbody_recover_A']['exact'],4);self.assertEqual(z['recovery']['ticks'],24)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.prior,self.vocab)
 def test_failed_restore(self):self.reject(lambda d:d['restored_B'].update(Abody_BW=False))
 def test_prior_receipt(self):self.reject(lambda d:d['lessons'][0].update(ticks=99))
 def test_unearned_exact(self):self.reject(lambda d:d['panels']['Bbody_AW_A']['rows'][0].update(exact=True))
 def test_recovery_tamper(self):self.reject(lambda d:d['recovery'][0].update(ticks=99))
 def test_missing_panel(self):self.reject(lambda d:d['panels'].pop('Abody_AW_B'))
