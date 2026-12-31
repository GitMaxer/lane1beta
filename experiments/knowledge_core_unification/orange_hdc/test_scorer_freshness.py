import unittest,torch
from scorer_freshness import certificate,pack_delta,unpack_delta
class TestFreshness(unittest.TestCase):
 def test_margin_and_refusal(self):
  g=torch.Generator().manual_seed(23601)
  n=0
  for i in range(200):
   s=torch.randn(31,generator=g,dtype=torch.float64); d=torch.randn(31,generator=g,dtype=torch.float64)*(.01 if i%2 else 1)
   z=certificate(s,d)
   if z['certified']:
    n+=1;self.assertEqual(int(s.argmax()),int((s+d).argmax()))
  self.assertGreater(n,30)
  self.assertFalse(certificate(torch.zeros(3,dtype=torch.float64),torch.zeros(3,dtype=torch.float64))['certified'])
  with self.assertRaises(ValueError):certificate(torch.tensor([0.,float('nan')],dtype=torch.float64),torch.ones(2,dtype=torch.float64))
  with self.assertRaises(ValueError):certificate(torch.ones(3),torch.zeros(3))
 def test_quant(self):
  g=torch.Generator().manual_seed(23701)
  for n in (1,31,32,33,516,517):
   v=torch.randn(n,generator=g,dtype=torch.float64)
   for bits in (4,8):
    p=pack_delta(v,bits);y=unpack_delta(p);sc=p[1].repeat_interleave(32)[:n]
    self.assertTrue(((v-y).abs()<=sc/2+1e-15).all());self.assertEqual(len(y),n)
    self.assertTrue(torch.equal(unpack_delta(pack_delta(torch.zeros(n,dtype=torch.float64),bits)),torch.zeros(n,dtype=torch.float64)))
  with self.assertRaises(ValueError):unpack_delta((b'\xf1',torch.ones(1),1,4,32))
 def test_mixed(self):
  from scorer_freshness import mixed_delta
  v=torch.randn(517,generator=torch.Generator().manual_seed(23801),dtype=torch.float64)
  for budget in (100.,1.,.1,0.):
   q,md=mixed_delta(v,1.,budget)
   self.assertAlmostEqual(md['bound'],2*float((q-v).norm()),places=12)
   self.assertEqual(md['budget_pass'],md['bound']+1e-10<budget)
   self.assertTrue(all(b in (4,8)for b in md['bits']))
 def test_nonfinite_arithmetic_rejected(self):
  t=lambda x:torch.tensor(x,dtype=torch.float64)
  for s,d in (([1e308,-1e308],[1e307,-1e307]),([1.,0.],[1e308,-1e308]),([1e308,0.],[1e308,0.])):
   with self.assertRaises(ValueError):
    certificate(t(s),t(d))
  with self.assertRaises(ValueError):
   unpack_delta((bytes([127]),t([1e308]),1,8,1))
