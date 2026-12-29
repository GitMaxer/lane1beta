import sys,unittest,torch
from pathlib import Path
for v in (19,28):sys.path.insert(0,str(Path(__file__).resolve().parents[1]/f"purple_context_v{v}"))
from precondition import precondition
class Tests(unittest.TestCase):
 def setUp(self):
  self.x=torch.nn.functional.normalize(torch.tensor([1.,.1,0.,0.]),dim=0);self.q=torch.tensor([1.,0.,0.,0.])
 def test_dominant_direction_suppressed_norm_matched(self):
  a,r=precondition(self.x,[self.q]*4,"true");b,s=precondition(self.x,[self.q]*4,"sham")
  self.assertTrue(r["applied"]);self.assertAlmostEqual(r["angle"],s["angle"],places=7)
  self.assertLess(float(a@self.q),float(self.x@self.q));self.assertAlmostEqual(float(a.norm()),float(b.norm()),places=6)
  self.assertAlmostEqual(float(a@self.x),float(b@self.x),places=6);self.assertEqual(r["rank"],1)
 def test_empty_and_collinear_no_invention(self):
  z,r=precondition(self.x,[],"true");self.assertIs(z,self.x)
  z,r=precondition(self.q,[self.q],"sham");self.assertIs(z,self.q);self.assertFalse(r["applied"])
 def test_fixed_cap(self):
  _,r=precondition(self.x,[self.q],"true",lam=.00001,cap=.3);self.assertLessEqual(r["angle"],.3)
 def test_bad_nonfinite(self):
  with self.assertRaises(RuntimeError):precondition(self.x,[torch.tensor([float("nan"),0.,0.,0.])],"true")
if __name__=="__main__":unittest.main()
