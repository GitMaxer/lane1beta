import unittest,torch,base64,hashlib
from credit import rotate,rounded_stock,error_receipt
from ziwago.cortex.spiking_language import _update_projector
class Test(unittest.TestCase):
 def test_equal_norm_angle(self):
  for seed in range(20):
   g=torch.Generator().manual_seed(seed);x=torch.randn(516,generator=g);u=x.double()/x.double().norm();d=torch.randn(516,generator=g).double();d-=torch.dot(d,u)*u;d=(d/d.norm()).float()
   z=rotate(x,d);self.assertAlmostEqual(float(z.double().norm()/x.double().norm()),1.,places=6)
   self.assertAlmostEqual(float((z.double()/z.double().norm())@u),1/(1+.125**2)**.5,places=6)
 def test_rounded_native(self):
  w=torch.randn(516,73);x=torch.randn(516);e=torch.randn(73);o=w.clone();n=rounded_stock(w,x,e,.1);actual=_update_projector(o,x,e,.1)
  self.assertEqual(n,actual[1]);self.assertFalse(torch.equal(w,o))
 def test_error_receipt(self):
  e=torch.linspace(-1,1,50257);r=error_receipt(e);raw=base64.b64decode(r["b64"],validate=True)
  self.assertEqual(raw,e.numpy().tobytes());self.assertEqual(r["sha256"],hashlib.sha256(raw).hexdigest())
  with self.assertRaises(RuntimeError):error_receipt(e[:-1])
 def test_non_tangent(self):
  with self.assertRaises(RuntimeError):rotate(torch.ones(516),torch.ones(516))
if __name__=='__main__':unittest.main()
