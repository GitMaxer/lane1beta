import unittest,types
import torch
from credit_probe import LocalCredit
class TestCredit(unittest.TestCase):
 def make(self,mode):
  loop=types.SimpleNamespace(w_projector=torch.zeros(3,4));return loop,LocalCredit(loop,mode)
 def exercise(self,mode):
  loop,c=self.make(mode);a=torch.tensor([1.,0.,0.]);b=torch.tensor([.8,.6,0.])
  c.call(loop.w_projector,a,torch.tensor([.75,-.25,-.25,-.25]),.2)
  before=(a@loop.w_projector).clone()
  c.call(loop.w_projector,b,torch.tensor([-.25,.75,-.25,-.25]),.2)
  return c.records,a@loop.w_projector-before
 def test_projector_preserves_exact_old_direction(self):
  r,d=self.exercise('projection');self.assertEqual(r[1]['protected'],1);self.assertLess(float(d.abs().max()),1e-7)
  self.assertAlmostEqual(r[1]['actual_norm_ratio'],.6,places=6)
 def test_dose_matches_norm_not_direction(self):
  a,x=self.exercise('projection');b,y=self.exercise('dose')
  self.assertAlmostEqual(a[1]['actual_norm_ratio'],b[1]['actual_norm_ratio'],places=6)
  self.assertGreater(float(y.abs().max()),.01)
 def test_stock_interferes(self):
  r,d=self.exercise('stock');self.assertGreater(float(d.abs().max()),.01);self.assertEqual(r[1]['actual_norm_ratio'],1.)
 def test_reject_weight_decay(self):
  l,c=self.make('projection')
  with self.assertRaises(AssertionError):c.call(l.w_projector,torch.ones(3),torch.tensor([.75,-.25,-.25,-.25]),.2,weight_decay=.01)
 def test_reject_wrong_owner(self):
  l,c=self.make('projection')
  with self.assertRaises(AssertionError):c.call(torch.zeros(3,4),torch.ones(3),torch.tensor([.75,-.25,-.25,-.25]),.2)
if __name__=='__main__':unittest.main()
