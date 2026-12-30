import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
import torch
from cache import BasisMemo,VerifyMemo,reference
class Tests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);g=torch.Generator().manual_seed(7)
  self.x=torch.randn(64,generator=g);self.a=[torch.randn(64,generator=g)for _ in range(8)]
 def check(self,c,a,mode="hard"):
  x,r=c.direction(self.x,a,mode);y,s=reference(self.x,a,mode)
  self.assertTrue(torch.equal(x,y));self.assertEqual(r,s)
 def test_exact_and_hit(self):
  c=BasisMemo()
  for mode in ("stock","hard","dose"):self.check(c,self.a,mode)
  self.assertEqual((c.hit,c.miss),(2,1))
 def test_actual_subset_order(self):
  c=BasisMemo();self.check(c,self.a);self.check(c,self.a[::-1]);self.check(c,self.a[:-1]);self.assertEqual(c.miss,3)
 def test_versioned_mutation(self):
  c=BasisMemo();self.check(c,self.a);self.a[0].add_(.5);self.check(c,self.a);self.assertEqual(c.miss,2)
 def test_nonversioned_mutation(self):
  c=BasisMemo();self.check(c,self.a);v=self.a[0]._version
  self.a[0].numpy()[0]+=1.;self.assertEqual(self.a[0]._version,v)
  self.check(c,self.a);self.assertEqual(c.content_reject,1)
 def test_lru_bound(self):
  c=BasisMemo(2)
  for n in (1,2,3,1):self.check(c,self.a[:n])
  self.assertEqual((len(c.entries),c.miss),(2,4))
 def test_degenerate(self):
  c=BasisMemo();self.check(c,[]);self.check(c,[self.x,self.x]);self.check(c,[self.x,self.x])
 def test_observed_verifier(self):
  c=VerifyMemo()
  for _ in range(4):c(self.x,self.a,"hard")
  r=c.summary();self.assertEqual((r["calls"],r["exact"],r["hits"]),(4,4,3))
if __name__=="__main__":unittest.main()
