import copy,json,unittest
from pathlib import Path
from verify_rebuild import eq
class TestReceipt(unittest.TestCase):
 def setUp(self):self.a=json.loads((Path(__file__).parent.parent/'prior/wave-26-functional-drift/summary.json').read_text())
 def test_same(self):eq(self.a,copy.deepcopy(self.a))
 def test_count(self):
  b=copy.deepcopy(self.a);b[0]['corrected']-=1
  with self.assertRaises(AssertionError):eq(self.a,b)
 def test_margin(self):
  b=copy.deepcopy(self.a);b[0]['median_corrected_margin_gain']+=.01
  with self.assertRaises(AssertionError):eq(self.a,b)
 def test_hash(self):
  with self.assertRaises(AssertionError):eq({'sha':'abc'},{'sha':'def'})
if __name__=='__main__':unittest.main()
