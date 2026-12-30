import copy,json,os,unittest
from pathlib import Path
import audit
class TestLeafState(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);cls.prior=json.loads(Path(os.environ['PURPLE_PRIOR']).read_text());cls.vocab=json.loads((Path(os.environ['PURPLE_ASSETS'])/'data/gpt2/vocab.json').read_text());cls.d=json.loads((raw/'4103_local.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.prior,self.vocab);self.assertEqual(z['panels']['membrane_A']['first'],4);self.assertEqual(z['panels']['membrane_A']['exact'],2);self.assertEqual(z['panels']['metabolic_A']['exact'],2)
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.prior,self.vocab)
 def test_failed_restore(self):self.reject(lambda d:d['restored_B'].update(membrane=False))
 def test_prior_receipt(self):self.reject(lambda d:d['lessons'][0].update(ticks=99))
 def test_count_outside(self):self.reject(lambda d:d['changed_counts'].update(mesh=2))
 def test_fraudulent_answer(self):self.reject(lambda d:d['panels']['all_A']['rows'][0].update(exact=not d['panels']['all_A']['rows'][0]['exact']))
 def test_missing_group(self):self.reject(lambda d:d['panels'].pop('membrane_B'))
