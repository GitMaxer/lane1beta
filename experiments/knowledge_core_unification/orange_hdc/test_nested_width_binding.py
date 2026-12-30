import unittest,torch
from nested_width_binding import init,binding
class TestNested(unittest.TestCase):
 def test_dyadic(self):
  p,t=init(128,23901)
  for w in (256,512,1024,2048):
   e,u=init(w,23901);self.assertTrue(torch.equal(t,u));self.assertLess(float((e.reshape(-1,2,128,256).sum(1)-p).abs().max()),2e-6);p=e
  self.assertLess(abs(float(e.var())*2048-1),.05)
 def test_binding(self):
  x=torch.eye(128);p,t=init(128,23903);e,_=init(4096,23903)
  for m in ('square','absolute','linear','signed_square'):self.assertLess(float((binding(x,p,m)-binding(x,e,m)).norm(dim=1).max()),2e-6)
  self.assertTrue(torch.equal(binding(torch.zeros(1,128),e,'square'),torch.zeros(1,256)))
  with self.assertRaises(ValueError):init(384,1)
  with self.assertRaises(ValueError):binding(torch.full((1,128),float('nan')),e,'linear')
 def test_nonfinite_norm_rejected(self):
  x=torch.full((1,128),3e38,dtype=torch.float32)
  e=torch.full((1,128,256),.001,dtype=torch.float32)
  with self.assertRaises(ValueError):
   binding(x,e,'linear')
