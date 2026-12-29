import copy,json,unittest
from pathlib import Path
from phase_selection import one,select
ROOT=Path(__file__).parent
class PhaseTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.d=[json.loads((ROOT/f'{s}_stock.json').read_text()) for s in (302,304)]
 def test_selection(self):self.assertEqual(select([one(d) for d in self.d]),['continuation'])
 def test_tamper_phase(self):
  d=copy.deepcopy(self.d[0]);d['rows'][0]['phase']='continuation'
  with self.assertRaises(AssertionError):one(d)
 def test_tamper_gap(self):
  d=copy.deepcopy(self.d[0]);d['rows'][1]['before']['factor'][0]+=.001;d['rows'][1]['after']['factor'][0]+=.001
  with self.assertRaises(AssertionError):one(d)
 def test_tamper_formula(self):
  d=copy.deepcopy(self.d[0]);d['rows'][1]['formula']['factor'][0]+=.001
  with self.assertRaises(AssertionError):one(d)
 def test_tamper_direction(self):
  d=copy.deepcopy(self.d[0]);d['rows'][0]['actual_direction_sha']='x'
  with self.assertRaises(AssertionError):one(d)
if __name__=='__main__':unittest.main()
