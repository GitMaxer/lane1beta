import sys,unittest,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
from frame import Frame
class Tests(unittest.TestCase):
 def setUp(self):self.r=torch.nn.functional.normalize(torch.arange(1,65,dtype=torch.float32),dim=0)
 def test_orthogonal_context_blocks(self):
  f=Frame(("north","east"),"orthogonal");a,_=f.transform(self.r,"giver","north");b,_=f.transform(self.r,"giver","east")
  self.assertEqual(float(a[24:48]@b[24:48]),0.);self.assertTrue(torch.equal(a[:24],self.r[:24]));self.assertTrue(torch.equal(b[48:],self.r[48:]))
 def test_signed_antipodal(self):
  f=Frame(("north","east"),"signed");a,_=f.transform(self.r,"receiver","north");b,_=f.transform(self.r,"receiver","east")
  self.assertTrue(torch.equal(a[:24],-b[:24]));self.assertTrue(torch.equal(a[24:],self.r[24:]))
 def test_novel_no_existing_change(self):
  f=Frame(("north","east"),"signed");a,_=f.transform(self.r,"giver","north")
  x,changed=f.transform(self.r,"giver","third")
  self.assertIs(x,self.r);self.assertFalse(changed)
  b,_=f.transform(self.r,"giver","north");self.assertTrue(torch.equal(a,b))
 def test_invalid_source_shape(self):
  f=Frame(("north","east"),"signed")
  with self.assertRaises(RuntimeError):f.transform(torch.ones(63),"giver","north")
if __name__=="__main__":unittest.main()
