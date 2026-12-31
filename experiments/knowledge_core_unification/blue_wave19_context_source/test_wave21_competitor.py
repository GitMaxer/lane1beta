import unittest,torch
from .wave21_competitor import redistribute
class CreditTests(unittest.TestCase):
 def test_exact_budget_and_control(self):
  p=torch.tensor([.08,.14,.30,.40,.08]);err=-p;err[1]+=1
  a,ra=redistribute(err,{1,2,3},1,'hardest');b,rb=redistribute(err,{1,2,3},1,'runner_up')
  self.assertEqual((ra['actual'],ra['used'],rb['used']),(3,3,2));self.assertAlmostEqual(float(a.norm()),float(err.norm()),places=6);self.assertAlmostEqual(float(b.norm()),float(err.norm()),places=6);self.assertAlmostEqual(float(a.sum()),0.,places=6);self.assertFalse(torch.equal(a,b))
 def test_unknown_and_stock_noop(self):
  p=torch.tensor([.1,.2,.3,.4]);err=-p;err[1]+=1
  self.assertIs(redistribute(err,{0,1,2},1,'hardest')[0],err);self.assertIs(redistribute(err,{0,1,2},1,'stock')[0],err)
if __name__=='__main__':unittest.main()
