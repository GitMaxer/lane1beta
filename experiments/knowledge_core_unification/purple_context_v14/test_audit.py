import copy,json,os,unittest
from pathlib import Path
import audit
class TestProfile(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.prior=json.loads(Path(os.environ['PURPLE_PRIOR']).read_text());cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4091_profile.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.prior,self.vocab);self.assertEqual(z['changes']['encode']['changed_branches'],['bpe_cache']);self.assertEqual(z['changes']['sensory']['cache_added'],1);self.assertEqual(z['old_equality']['proposal']['scores'],4)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.prior,self.vocab)
 def test_physical_training(self):self.reject(lambda d:d['changes']['proposal'].update(sll_updates=1))
 def test_changed_clock(self):self.reject(lambda d:d['changes']['encode'].update(chemistry_ticks=1))
 def test_fraudulent_prior(self):self.reject(lambda d:d['lessons'][0].update(ticks=99))
 def test_missing_stage(self):self.reject(lambda d:d['panels'].pop('A_encode'))
 def test_fraudulent_answer(self):self.reject(lambda d:d['panels']['A_encode']['rows'][0].update(exact=False))
