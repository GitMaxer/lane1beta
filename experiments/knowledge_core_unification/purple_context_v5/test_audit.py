import copy,json,os,unittest
from pathlib import Path
import audit
class TestSharedNativeAudit(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ['PURPLE_RAW_DIR']);assets=Path(os.environ['PURPLE_ASSETS'])
  cls.vocab=json.loads((assets/'data/gpt2/vocab.json').read_text())
  cls.d=json.loads((raw/'4073_compensated.json').read_text())
 def test_reference(self):
  z=audit.verify(self.d,self.vocab);self.assertEqual(z['panels']['A4']['exact'],3);self.assertFalse(z['gate'])
 def reject(self,fn):
  d=copy.deepcopy(self.d);fn(d)
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_wrong_gate(self):self.reject(lambda d:d.update(gate=True))
 def test_unearned_exact(self):self.reject(lambda d:d['panels']['A4']['rows'][0].update(exact=not d['panels']['A4']['rows'][0]['exact']))
 def test_wrong_row(self):self.reject(lambda d:d['lessons'][0]['prep'].update(row=99))
 def test_missing_lesson(self):self.reject(lambda d:d['lessons'].pop())
 def test_wrong_credit_count(self):self.reject(lambda d:d['lessons'][0].update(updates=d['lessons'][0]['updates']+1))
 def test_false_fact_authority(self):self.reject(lambda d:d['negative'].append('candidate_only_not_fact'))
 def test_leverage_tamper(self):self.reject(lambda d:d['credit'][0].update(self_leverage=9))
 def test_false_bank(self):self.reject(lambda d:d['lessons'][0]['credit'][0].update(bank_size=9))
 def test_unearned_b(self):self.reject(lambda d:d['B_lessons'].append(d['lessons'][0]))
if __name__=='__main__':unittest.main()
