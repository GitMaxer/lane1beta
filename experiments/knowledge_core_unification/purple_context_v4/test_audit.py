import copy,json,os,unittest
from pathlib import Path
import audit
class TestActualCredit(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ.get('PURPLE_RAW_DIR',Path(__file__).parent/'raw'))
  assets=Path(os.environ.get('PURPLE_ASSETS',Path(__file__).resolve().parents[2]/'independent-position/assets'))
  cls.vocab=json.loads((assets/'data/gpt2/vocab.json').read_text())
  cls.d=json.loads((raw/'4051_compensated.json').read_text())
 def test_audit(self):
  z=audit.verify(self.d,self.vocab);self.assertEqual(z['A']['lessons'],16);self.assertEqual(z['stable_rows'],2);self.assertEqual(z['negatives_passed'],2)
 def test_misreported_acquisition(self):
  d=copy.deepcopy(self.d);x=d['panels']['A4']['rows'][0];x['exact']=not x['exact']
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_changed_row(self):
  d=copy.deepcopy(self.d);d['lessons'][0]['prep']['row']=99
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_missing_lesson(self):
  d=copy.deepcopy(self.d);d['lessons'].pop()
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_false_update_count(self):
  d=copy.deepcopy(self.d);d['lessons'][0]['updates']+=1
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_wrong_gate(self):
  d=copy.deepcopy(self.d);d['gate']=not d['gate']
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_credit_leverage_tamper(self):
  d=copy.deepcopy(self.d);d['credit'][0]['self_leverage']=2.;d['lessons'][0]['credit'][0]['self_leverage']=2.
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
 def test_bank_tamper(self):
  d=copy.deepcopy(self.d);d['credit'][0]['bank_size']=9;d['lessons'][0]['credit'][0]['bank_size']=9
  with self.assertRaises(AssertionError):audit.verify(d,self.vocab)
if __name__=='__main__':unittest.main()
