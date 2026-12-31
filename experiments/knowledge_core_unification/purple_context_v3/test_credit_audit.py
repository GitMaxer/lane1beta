import copy,json,os,unittest
from pathlib import Path
import credit_audit
class TestCreditReceipts(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=Path(os.environ.get('PURPLE_CREDIT_RAW_DIR',Path(__file__).parent/'credit_raw'))
  assets=Path(os.environ.get('PURPLE_ASSETS',Path(__file__).resolve().parents[2]/'independent-position/assets'))
  cls.vocab=json.loads((assets/'data/gpt2/vocab.json').read_text())
  cls.d=json.loads((raw/'4041_projection.json').read_text())
 def test_audit(self):
  z=credit_audit.verify(self.d,self.vocab);self.assertEqual(z['credit']['calls'],z['updates'])
 def test_protection_count(self):
  d=copy.deepcopy(self.d);d['lessons'][0]['credit'][0]['protected']=99;d['credit'][0]['protected']=99
  with self.assertRaises(AssertionError):credit_audit.verify(d,self.vocab)
 def test_credit_mismatch(self):
  d=copy.deepcopy(self.d);d['credit'].pop()
  with self.assertRaises(AssertionError):credit_audit.verify(d,self.vocab)
 def test_dose_tamper(self):
  d=copy.deepcopy(self.d);d['credit'][0]['actual_norm_ratio']=2.;d['lessons'][0]['credit'][0]['actual_norm_ratio']=2.
  with self.assertRaises(AssertionError):credit_audit.verify(d,self.vocab)
 def test_bank_tamper(self):
  d=copy.deepcopy(self.d);d['credit'][0]['bank_size']=9;d['lessons'][0]['credit'][0]['bank_size']=9
  with self.assertRaises(AssertionError):credit_audit.verify(d,self.vocab)
if __name__=='__main__':unittest.main()
