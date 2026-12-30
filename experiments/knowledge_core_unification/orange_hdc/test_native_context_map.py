import unittest,torch
from native_context_map import typed_mask
class NativeMAPMathTests(unittest.TestCase):
 def test_self_inverse_and_semantic_sham(self):
  g=torch.Generator().manual_seed(1);x=torch.randn(516,generator=g);y=torch.randn(516,generator=g)
  for mode in ('raw','shared','typed'):
   a=typed_mask(516,'giver','north archive','partner',mode).to(x);b=typed_mask(516,'giver','east archive','partner',mode).to(x)
   self.assertTrue(torch.equal(x*a*a,x));self.assertTrue(torch.equal(torch.zeros_like(x)*a,torch.zeros_like(x)));self.assertTrue(torch.equal((x*a).square(),x.square()));self.assertTrue(torch.equal((x*a)*y,x*(a*y)))
   if mode in ('raw','shared'):self.assertTrue(torch.equal(a,b))
   else:self.assertFalse(torch.equal(a,b))
if __name__=='__main__':unittest.main()
