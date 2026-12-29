import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
import torch
from cache_private_qualified import BasisMemo,VerifyMemo,reference
import threading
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
  self.assertEqual((c.retained,c.miss),(2,4))
 def test_degenerate(self):
  c=BasisMemo();self.check(c,[]);self.check(c,[self.x,self.x]);self.check(c,[self.x,self.x])
 def test_observed_verifier(self):
  c=VerifyMemo()
  for _ in range(4):c(self.x,self.a,"hard")
  r=c.summary();self.assertEqual((r["calls"],r["exact"],r["hits"]),(4,4,3))
 def test_public_basis_readback_cannot_corrupt_private_cache(self):
  c=BasisMemo();self.check(c,self.a);x=c.basis(self.a,self.x)
  x.zero_();self.check(c,self.a);self.assertEqual(c.miss,1)
  y=c.basis(self.a,self.x);self.assertGreater(float(y.norm()),0.)
 def test_nonversioned_signed_zero_byte_change_refuses_stale_content(self):
  c=BasisMemo();self.a[0][0]=0.;self.check(c,self.a);v=self.a[0]._version
  self.a[0].numpy()[0]=-0.;self.assertEqual(self.a[0]._version,v)
  self.check(c,self.a);self.assertEqual(c.content_reject,1)
 def test_unsupported_dtype_uncached_reference(self):
  c=BasisMemo();a=[z.double()for z in self.a]
  self.check(c,a);self.check(c,a);self.assertEqual((c.retained,c.bypass),(0,2))
 def test_foreign_thread_cannot_borrow_basis(self):
  c=BasisMemo();self.check(c,self.a);fail=[]
  def run():
   try:c.basis(self.a,self.x)
   except RuntimeError:fail.append(True)
  t=threading.Thread(target=run);t.start();t.join()
  self.assertEqual(fail,[True]);self.check(c,self.a)
if __name__=="__main__":unittest.main()
