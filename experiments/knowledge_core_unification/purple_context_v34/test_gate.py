import unittest,torch
from position_writer_guard import direction
class Tests(unittest.TestCase):
 def setUp(self):self.u=torch.ones(3,3);self.old=torch.zeros_like(self.u);self.alpha=.01
 def test_freeze_exact(self):
  for role in ("ONSET","CONTINUE","STOP"):
   y,w,r=direction(self.u,self.old,self.alpha,role,"freeze")
   self.assertEqual(y.count_nonzero().item(),0);self.assertTrue(torch.equal(w,self.old));self.assertFalse(r["admitted"])
 def test_content_only_exact_stop_refuse(self):
  y,w,r=direction(self.u,self.old,self.alpha,"STOP","content_only")
  self.assertTrue(torch.equal(w,self.old));self.assertFalse(r["admitted"])
  for role in ("ONSET","CONTINUE"):
   y,w,r=direction(self.u,self.old,self.alpha,role,"content_only")
   self.assertTrue(torch.equal(w,self.old+self.u*self.alpha));self.assertTrue(r["admitted"])
if __name__=="__main__":unittest.main()
