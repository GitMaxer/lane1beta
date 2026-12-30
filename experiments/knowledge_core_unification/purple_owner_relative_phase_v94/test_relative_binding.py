import unittest,numpy as np,torch
from relative_binding import RelativeBinding,modify
import binding
class Tests(unittest.TestCase):
 def setUp(self):
  self.src=np.zeros(64);self.src[0]=1.
  self.x=torch.arange(516,dtype=torch.float32)/515
 def test_matched_relative_and_sham(self):
  stock=binding.phase_mask(self.src,1,'contrast');prior=binding.phase_mask(self.src,0,'contrast')
  cand=modify(stock,self.x,prior,'relative');sham=modify(stock,self.x,prior,'sham')
  for m in (cand,sham):
   self.assertEqual(int((m!=stock).sum()),64);self.assertEqual(float(torch.norm(m*self.x)),float(torch.norm(self.x)));self.assertTrue(torch.equal(m*(m*self.x),self.x))
  self.assertFalse(torch.equal(cand,sham))
 def test_actual_chain_and_frozen_credit(self):
  b=RelativeBinding(self.src,'relative');b.begin();onset=b.mask.clone();b.apply(self.x);b.observe_actual(self.x,True);b.apply(self.x);b.apply(self.x)
  self.assertTrue(torch.equal(b.mask,onset));b.finish(True);b.begin();self.assertEqual(b.record['changed_signs'],64)
  m=b.mask.clone();b.apply(self.x);b.observe_actual(self.x,True);b.apply(self.x);b.apply(self.x)
  self.assertTrue(torch.equal(m,b.mask));b.finish(True)
 def test_eventless_break_and_denied(self):
  for src,event in ((self.src,False),(None,True)):
   b=RelativeBinding(src,'relative');b.begin();b.apply(self.x);b.observe_actual(self.x if event else torch.zeros(516),event);b.finish(event);b.begin();self.assertIsNone(b.mask)
 def test_missing_observation_refuses(self):
  b=RelativeBinding(self.src,'relative');b.begin();b.apply(self.x);b.finish(True)
  with self.assertRaises(RuntimeError):b.begin()
if __name__=='__main__':unittest.main()
