import unittest,torch
from native_involution_map import MODES,transform_spec
class NativeInvolutionMathTests(unittest.TestCase):
 def test_actual_transform(self):
  g=torch.Generator().manual_seed(7);x=torch.randn(516,generator=g);y=torch.randn(516,generator=g)
  for mode in MODES:
   i,s=transform_spec(516,'giver','north archive','partner',mode);j,t=transform_spec(516,'giver','east archive','partner',mode);z=x[i]*s;self.assertTrue(torch.equal(z[i]*s,x));self.assertTrue(torch.equal(i[i],torch.arange(516)));self.assertTrue(torch.equal(s[i],s));self.assertTrue(torch.allclose(torch.dot(z,y),torch.dot(x,y[i]*s),rtol=1e-5,atol=1e-5));self.assertTrue(torch.equal(torch.zeros_like(x)[i]*s,torch.zeros_like(x)))
   if mode in ('raw','inv_shared'):self.assertTrue(torch.equal(i,j)and torch.equal(s,t))
   else:self.assertFalse(torch.equal(i,j)and torch.equal(s,t))
if __name__=='__main__':unittest.main()
