import unittest,torch
from native_identity_map import identity_mask
from native_context_map import typed_mask
class IdentityMAPTests(unittest.TestCase):
 def test_anchor_and_inverse(self):
  x=torch.randn(516,generator=torch.Generator().manual_seed(7))
  for c in('north archive','east archive'):
   a=identity_mask(516,'giver',c,'partner','Mia','identity_context');b=typed_mask(516,'giver',c,'partner','typed');self.assertTrue(torch.equal(a,b));z=identity_mask(516,'giver',c,'partner','Ada','identity_context');self.assertFalse(torch.equal(z,b));self.assertTrue(torch.equal(x*z.to(x)*z.to(x),x))
  # Factorization separates domains while preserving exact reversible role.
  a=identity_mask(516,'giver','north archive','partner','Ada','identity_context');b=identity_mask(516,'giver','east archive','partner','Ada','identity_context');c=identity_mask(516,'giver','north archive','partner','Mia','identity_context');d=identity_mask(516,'giver','east archive','partner','Mia','identity_context');self.assertTrue(torch.equal(a*b,c*d))
if __name__=='__main__':unittest.main()
