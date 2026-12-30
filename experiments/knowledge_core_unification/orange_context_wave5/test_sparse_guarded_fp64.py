"""Orange10S qualified face and separate rounded full-vocab postcheck."""
import unittest
import torch
from local_margin_credit import guarded_scale,waterfill
from sparse_guarded_fp64 import sparse_guarded_scale_fp64,rounded_full_vocabulary_ok
class Test(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def compare(self,s,y,p,h):
  a,b,c=guarded_scale(s,y,p,h);x,z,w=sparse_guarded_scale_fp64(s,y,p,h)
  self.assertEqual(a,x);self.assertTrue(torch.equal(b,z));self.assertTrue(torch.equal(c,w))
 def test_exact_fresh_and_full_vocabulary(self):
  g=torch.Generator().manual_seed(9417);checks=0
  for rows,v in ((1,2),(4,7),(8,251),(12,50257)):
   for k in (0,1,min(9,v),v):
    for _ in range(3):
     s=torch.randn(rows,v,generator=g);y=s.argmax(1);y[::3]=0
     p=torch.randn(rows,dtype=torch.float64,generator=g)
     h=torch.zeros(v,dtype=torch.float64);ix=torch.randperm(v,generator=g)[:k]
     h[ix]=torch.randn(k,dtype=torch.float64,generator=g)
     self.compare(s,y,p,h);checks+=1
  self.assertEqual(checks,48)
 def test_actual_waterfill_output_dtype(self):
  s=torch.randn(50257,generator=torch.Generator().manual_seed(9419))
  h,_=waterfill(s,101,1.3,.25)
  self.assertEqual(h.dtype,torch.float64)
  old=torch.stack((s,s.roll(19)));y=old.argmax(1);p=torch.tensor([.3,-.6],dtype=torch.float64)
  self.compare(old,y,p,h)
 def test_fp32_counterexample_must_refuse(self):
  s=torch.tensor([[.2,.3,-1.]]);y=torch.tensor([1]);p=torch.tensor([1.],dtype=torch.float64)
  h=torch.tensor([.11,-.19,0.],dtype=torch.float32)
  self.assertNotEqual(guarded_scale(s,y,p,h)[0],guarded_scale(s,y,p,h.double())[0])
  with self.assertRaises(ValueError):sparse_guarded_scale_fp64(s,y,p,h)
  self.compare(s,y,p,h.double())
 def test_dtype_labels_and_bounds(self):
  s=torch.tensor([[3.,2.,2.,1.],[2.,2.,1.,0.],[1.,2.,3.,4.]])
  y=torch.tensor([0,1,1]);p=torch.tensor([1.,-2.,3.],dtype=torch.float64)
  h=torch.tensor([-2.,0.,1.,0.],dtype=torch.float64);self.compare(s,y,p,h)
  bad=[(s.double(),y,p,h),(s,y.int(),p,h),(s,y,p.float(),h),
       (s,y,p,h.float()),(s,torch.tensor([-1,1,1]),p,h),
       (s,y,p*1e101,h),(s,y,p,h*1e101),(s,y,p,h*float("nan"))]
  for args in bad:
   with self.assertRaises(ValueError):sparse_guarded_scale_fp64(*args)
  for floor,tol in ((-1.,0.),(.05,float("nan")),(.05,-1.)):
   with self.assertRaises(ValueError):sparse_guarded_scale_fp64(s,y,p,h,floor,tol)
 def test_empty_qualified_and_bad_empty_dtype(self):
  s=torch.empty(0,3);y=torch.empty(0,dtype=torch.long);p=torch.empty(0,dtype=torch.float64)
  h=torch.zeros(3,dtype=torch.float64);self.compare(s,y,p,h)
  with self.assertRaises(ValueError):sparse_guarded_scale_fp64(s,y,p,h.float())
 def test_separate_rounded_check_full_competitor(self):
  s=torch.tensor([[.6,.1,.2],[.4,.5,.9]])
  y=torch.tensor([0,0]);p=torch.tensor([1.,1.],dtype=torch.float64);h=torch.zeros(3,dtype=torch.float64)
  alpha,floor,positive=sparse_guarded_scale_fp64(s,y,p,h);self.assertEqual(alpha,1.)
  self.assertTrue(rounded_full_vocabulary_ok(s,y,floor,positive,0.,0.))
  bad=s.clone();bad[0,2]=.61
  self.assertFalse(rounded_full_vocabulary_ok(bad,y,floor,positive,0.,0.))
  self.assertFalse(rounded_full_vocabulary_ok(s,y,floor,positive,.1,0.))
  self.assertTrue(rounded_full_vocabulary_ok(s,y,floor,positive,.1,.1))
if __name__=="__main__":unittest.main()
