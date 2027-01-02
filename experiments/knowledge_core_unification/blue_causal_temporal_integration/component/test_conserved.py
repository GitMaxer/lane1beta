import unittest
import torch
from conserved_branch import redistribute,MODES,CAP
from conserved_delay import allocate

class ConservedTests(unittest.TestCase):
 def setUp(self):
  g=torch.Generator().manual_seed(7);self.x=torch.rand(8,32,generator=g)+.5;self.h=torch.rand(8,4,32,generator=g);self.perm=torch.randperm(32,generator=g)
 def test_equal_budget(self):
  ds=[]
  for mode in MODES[1:]:
   y,b,d=redistribute(self.x,self.h,self.perm,mode);self.assertTrue(torch.all(y>=0));torch.testing.assert_close(y.sum(1),self.x.sum(1));torch.testing.assert_close(d,b,atol=1e-6,rtol=1e-5);ds.append(d)
  for d in ds[1:]:torch.testing.assert_close(d,ds[0],atol=1e-6,rtol=1e-5)
 def test_stock(self):
  y,*_=redistribute(self.x,self.h,self.perm,'stock');self.assertTrue(torch.equal(y,self.x))
 def test_no_information(self):
  y,b,_=redistribute(self.x,torch.ones_like(self.h),self.perm,'temporal');self.assertTrue(torch.equal(y,self.x));self.assertFalse(b.any())
 def test_invalid(self):
  with self.assertRaises(ValueError):redistribute(self.x,self.h,torch.zeros(32,dtype=torch.long),'temporal')
  with self.assertRaises(ValueError):redistribute(-self.x,self.h,self.perm,'static')
 def test_delay_mass_budget(self):
  masses=[]
  for m in ['fixed','adaptive','sham']:
   h=allocate(self.x,self.h[:,0],self.perm,m);self.assertTrue((h>=0).all());self.assertTrue((h<=self.x*.35+1e-7).all());masses.append(h.sum(1))
  for a in masses[1:]:torch.testing.assert_close(a,masses[0])
 def test_delay_flush(self):
  s=torch.zeros_like(self.x);raw=0;actual=0;prev=s
  for t in range(4):
   x=self.h[:,t];h=allocate(x,prev,self.perm,'adaptive') if t<3 else s*0
   raw=raw+x;actual=actual+x-h+s;s=h;prev=x
  torch.testing.assert_close(raw,actual);self.assertFalse(s.any())
 def test_delay_invalid(self):
  with self.assertRaises(ValueError):allocate(self.x,self.h[:,0],torch.zeros(32,dtype=torch.long),'adaptive')


class CoupledRegression(unittest.TestCase):
 def test_actual_component_prefix_global_and_mass(self):
  import numpy as np
  from coupled_column import panel
  torch.set_num_threads(1)
  r=np.random.default_rng(42).normal(0,.08,(2,8,128)).astype(np.float32);r[1,:4]=r[0,:4];r[1,4:]=r[0,4:][::-1].copy()
  out=panel(r,15517,3.8)
  self.assertEqual(len(out),7)
  for m in out.values():self.assertTrue(m['global_exact']);self.assertLess(m['mass_error'],2e-5)

if __name__ == "__main__": unittest.main()
