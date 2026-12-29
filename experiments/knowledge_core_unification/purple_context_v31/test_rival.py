import sys,unittest,torch
from pathlib import Path
for v in (19,28):sys.path.insert(0,str(Path(__file__).resolve().parents[1]/f"purple_context_v{v}"))
from rival import emphasize
class Tests(unittest.TestCase):
 def setUp(self):self.e=torch.tensor([.9,-.05,-.3,-.55])
 def test_norm_single_teacher(self):
  z,r=emphasize(self.e,0,1)
  self.assertAlmostEqual(float(z.norm()),float(self.e.norm()),places=6);self.assertEqual(z.argmax().item(),0);self.assertEqual(torch.count_nonzero(z>0).item(),1)
  self.assertLess(float(z[1]),float(self.e[1]));self.assertTrue(r["applied"])
 def test_no_peer_no_op(self):
  z,r=emphasize(self.e,0,None);self.assertIs(z,self.e);self.assertFalse(r["applied"])
 def test_wrong_or_same_teacher_refuses(self):
  for a,b in [(1,0),(0,0),(0,5)]:
   with self.assertRaises(RuntimeError):emphasize(self.e,a,b)
 def test_preserve_balanced_error(self):
  z,_=emphasize(self.e,0,2);self.assertAlmostEqual(float(z.sum()),0.,places=6)
if __name__=="__main__":unittest.main()
