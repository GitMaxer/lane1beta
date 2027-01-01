import unittest,torch
from .local_margin_rule import local_error_adjunct,MAX_ERROR
class TestMarginRule(unittest.TestCase):
 def setUp(self):
  self.v=torch.tensor([[-60.,-52.,-51.,-50.,-48.,-53.,-54.,-57.]])
  self.theta=torch.full_like(self.v,-50.);self.refr=torch.zeros_like(self.v);self.refr[0,2]=1.
  self.s=torch.zeros_like(self.v);self.down=torch.zeros_like(self.v,dtype=torch.bool);self.down[0,5]=True
 def test_only_real_silent_eligible(self):
  e=local_error_adjunct(self.v,self.theta,self.refr,self.s,down_mask=self.down)
  self.assertEqual(e[0,0],0);self.assertEqual(e[0,2],0);self.assertEqual(e[0,4],0);self.assertEqual(e[0,5],0);self.assertEqual(e[0,7],0)
  self.assertAlmostEqual(float(e[0,1]),.03,places=6);self.assertAlmostEqual(float(e[0,3]),MAX_ERROR,places=6);self.assertAlmostEqual(float(e[0,6]),.01,places=6)
 def test_sham_exact_values_norm_count_and_position_scope(self):
  a=local_error_adjunct(self.v,self.theta,self.refr,self.s,down_mask=self.down)
  b=local_error_adjunct(self.v,self.theta,self.refr,self.s,down_mask=self.down,arm='sham')
  self.assertTrue(torch.equal(torch.sort(a).values,torch.sort(b).values));self.assertFalse(torch.equal(a,b))
  self.assertEqual(b[0,2],0);self.assertEqual(b[0,4],0);self.assertEqual(b[0,5],0)
 def test_actual_spike_disables_adjunct(self):
  self.s[0,4]=1
  for a in ('margin','sham'):self.assertFalse(bool(local_error_adjunct(self.v,self.theta,self.refr,self.s,arm=a).any()))
 def test_malformed_receipts_refuse(self):
  with self.assertRaises(ValueError):local_error_adjunct(self.v,self.theta,self.refr[:,:-1],self.s)
  self.v[0,0]=float('nan')
  with self.assertRaises(ValueError):local_error_adjunct(self.v,self.theta,self.refr,self.s)
if __name__=='__main__':unittest.main()
