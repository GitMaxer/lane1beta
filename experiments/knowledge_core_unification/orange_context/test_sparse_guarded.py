import unittest,torch
from local_margin_credit import guarded_scale
from sparse_guarded import sparse_guarded_scale
class SparseGuardTest(unittest.TestCase):
 def test_random_exact(self):
  g=torch.Generator().manual_seed(941);n=0
  for rows,v in ((1,2),(4,7),(8,251),(12,50257)):
   for k in (0,1,min(4,v),v):
    for _ in range(3):
     s=torch.randn(rows,v,generator=g);y=torch.argmax(s,dim=1);y[::3]=0;proj=torch.randn(rows,dtype=torch.float64,generator=g);h=torch.zeros(v,dtype=torch.float64);idx=torch.randperm(v,generator=g)[:k];h[idx]=torch.randn(k,dtype=torch.float64,generator=g)
     a,b,c=guarded_scale(s,y,proj,h);x,z,w=sparse_guarded_scale(s,y,proj,h);self.assertEqual(a,x);self.assertTrue(torch.equal(b,z));self.assertTrue(torch.equal(c,w));n+=1
  self.assertEqual(n,48)
 def test_tied_and_label_active(self):
  s=torch.tensor([[3.,2.,2.,1.],[2.,2.,1.,0.],[1.,2.,3.,4.]]);y=torch.tensor([0,1,1]);p=torch.tensor([1.,-2.,3.]);h=torch.tensor([-2.,0.,1.,0.]);a,b,c=guarded_scale(s,y,p,h);x,z,w=sparse_guarded_scale(s,y,p,h);self.assertEqual(a,x);self.assertTrue(torch.equal(b,z));self.assertTrue(torch.equal(c,w))
 def test_nonfinite(self):
  with self.assertRaises(ValueError):sparse_guarded_scale(torch.tensor([[float('nan'),1.]]),torch.tensor([0]),torch.tensor([1.]),torch.tensor([0.,1.]))
 def test_empty(self):
  self.assertEqual(sparse_guarded_scale(torch.empty(0,3),torch.empty(0,dtype=torch.long),torch.empty(0),torch.zeros(3))[0],1.)
if __name__=='__main__':unittest.main()
