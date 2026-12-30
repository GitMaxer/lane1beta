import unittest,types,torch
from run import Credit,scale_for
class TestCredit(unittest.TestCase):
 def make(self,mode):
  loop=types.SimpleNamespace(w_projector=torch.zeros(3,4));return loop,Credit(loop,mode)
 def exercise(self,mode):
  l,c=self.make(mode);a=torch.tensor([1.,0.,0.]);b=torch.tensor([.8,.6,0.])
  c.key='a';c.position=0;c.teacher=0;c.call(l.w_projector,a,torch.tensor([.75,-.25,-.25,-.25]),.2)
  before=(a@l.w_projector).clone()
  c.key='b';c.position=0;c.teacher=1;c.call(l.w_projector,b,torch.tensor([-.25,.75,-.25,-.25]),.2)
  return c.records,a@l.w_projector-before
 def test_gain_cap(self):
  self.assertAlmostEqual(scale_for(.8),1/.64);self.assertEqual(scale_for(.1),3.);self.assertEqual(scale_for(0.),1.)
 def test_compensation_restores_support_with_bound(self):
  x,d=self.exercise('compensated');self.assertAlmostEqual(x[1]['self_leverage'],.9,places=5)
  self.assertAlmostEqual(x[1]['actual_norm_ratio'],1.5,places=5)
  self.assertLess(float(d.abs().max()),1e-7)
 def test_projection_weaker(self):
  x,d=self.exercise('projection');self.assertAlmostEqual(x[1]['self_leverage'],.36,places=5);self.assertLess(float(d.abs().max()),1e-7)
 def test_dose_matches_norm_not_direction(self):
  a,x=self.exercise('compensated');b,y=self.exercise('dose')
  self.assertAlmostEqual(a[1]['actual_norm_ratio'],b[1]['actual_norm_ratio'],places=6)
  self.assertGreater(float(y.abs().max()),.01)
 def test_stock_interferes(self):
  x,d=self.exercise('stock');self.assertGreater(float(d.abs().max()),.01);self.assertEqual(x[1]['actual_norm_ratio'],1.)
 def test_bad_gain(self):
  for x in (-1, float('nan'), 1.1):
   with self.assertRaises(ValueError):scale_for(x)
 def test_unauthorized_no_teacher(self):
  l,c=self.make('projection')
  with self.assertRaises(AssertionError):c.call(l.w_projector,torch.ones(3),torch.tensor([.75,-.25,-.25,-.25]),.2)
if __name__=='__main__':unittest.main()
