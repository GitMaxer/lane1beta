import unittest
import torch
from source_causality import gate,support_cmp
class SourceCausalityTests(unittest.TestCase):
 def test_noop_preserves_identity(self):
  x=[torch.randn(64) for _ in range(3)];self.assertTrue(all(a is b for a,b in zip(x,gate(0,*x))))
 def test_all_masks_only_zero_selected(self):
  x=[torch.rand(64) for _ in range(3)]
  for mask in range(8):
   y=gate(mask,*x)
   for i,z in enumerate(y):
    if mask&(1<<i):self.assertTrue(torch.equal(z,torch.zeros_like(x[i])))
    else:self.assertIs(z,x[i])
 def test_context_input_unchanged(self):
  x=[torch.ones(64)*(i+1) for i in range(3)];before=[z.clone() for z in x];gate(7,*x);self.assertTrue(all(torch.equal(a,b) for a,b in zip(x,before)))
 def test_conditional_common_support(self):
  a=dict(active=torch.tensor([[True,False],[True,True]]),aff=torch.tensor([[[1.,0.],[0.,0.]],[[1.,0.],[0.,1.]]]),mass=torch.ones(2,2),field=torch.ones(2,2,2),read=torch.ones(2),input=torch.ones(2));b={**a,'active':torch.tensor([[False,True],[True,False]]),'aff':torch.tensor([[[0.,0.],[1.,0.]],[[1.,0.],[0.,0.]]])};r=support_cmp(a,b);self.assertEqual(r['shared'],1);self.assertEqual(r['union'],4);self.assertEqual(r['jaccard'],.25);self.assertAlmostEqual(r['common_afferent']['cos'],1.)
 def test_no_common_is_not_zero_cos(self):
  a=dict(active=torch.tensor([[True,False]]),aff=torch.ones(1,2,2),mass=torch.ones(1,2),field=torch.ones(1,2,2),read=torch.ones(2),input=torch.ones(2));b={**a,'active':torch.tensor([[False,True]])};self.assertIsNone(support_cmp(a,b)['common_afferent'])
if __name__=='__main__':unittest.main()
