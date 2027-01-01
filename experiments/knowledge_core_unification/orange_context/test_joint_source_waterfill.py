import math,unittest
import torch
from joint_source_waterfill import joint_source_waterfill
from local_margin_credit import waterfill

class TestJointSource(unittest.TestCase):
 def test_two_columns_analytic(self):
    s=torch.tensor([[0.,.2],[0.,.5]],dtype=torch.float64)
    h,r=joint_source_waterfill(s,0,[1.,.5],.2)
    self.assertAlmostEqual(float(h[0]),.2/math.sqrt(2),places=8)
    self.assertAlmostEqual(float(h[1]),-.2/math.sqrt(2),places=8)
    self.assertAlmostEqual(min(r['predicted_margins']),-.5+.5*math.sqrt(2)*.2,places=8)
 def test_zero_budget(self):
    h,r=joint_source_waterfill(torch.tensor([[0.,1.],[2.,0.]]),0,[1.,1.],0.)
    self.assertTrue(torch.equal(h,torch.zeros_like(h)));self.assertEqual(r['pre_margins'],r['predicted_margins'])
 def test_cap_achieved_minimum(self):
    s=torch.tensor([[0.,.2,-1.],[0.,.1,-.4]],dtype=torch.float64)
    h,r=joint_source_waterfill(s,0,[1.,1.],1.)
    self.assertAlmostEqual(float(h[0]),.15);self.assertAlmostEqual(float(h[1]),-.15);self.assertEqual(float(h[2]),0.)
    self.assertGreaterEqual(min(r['predicted_margins']),.10-1e-12)
 def test_already_positive(self):
    h,r=joint_source_waterfill(torch.tensor([[2.,.1],[2.,0.]]),0,[1.,1.],1.)
    self.assertEqual(float(h.norm()),0.);self.assertEqual(r['margin_lower'],.1)
 def test_full_vocab_sparse_dense_and_teacher_control(self):
    g=torch.Generator().manual_seed(8501)
    for n in (8,64,50257):
     s=torch.randn(2,n,generator=g,dtype=torch.float64)*.1
     p=[.3,.07];bud=.4
     a,ra=joint_source_waterfill(s,0,p,bud);b,rb=joint_source_waterfill(s,0,p,bud,sparse=False)
     self.assertTrue(torch.equal(a,b));self.assertEqual(ra,rb)
     old,_=waterfill(s[0],0,p[0],bud)
     sb=s+torch.tensor(p,dtype=torch.float64)[:,None]*old
     q=(sb[:,0,None]-sb);q[:,0]=torch.inf
     self.assertGreaterEqual(min(ra['predicted_margins'])+1e-9,min(.1,float(q.min())))
     self.assertLessEqual(float(a.norm()),bud+1e-12)
     self.assertLess(ra['bisection_gap'],2e-8)
 def test_invalid_support(self):
    with self.assertRaises(ValueError):joint_source_waterfill(torch.zeros(2,2),0,[0.,1.],1.)
    with self.assertRaises(ValueError):joint_source_waterfill(torch.zeros(2,2),0,[1.,float('nan')],1.)
    with self.assertRaises(ValueError):joint_source_waterfill(torch.zeros(3,2),0,[1.,1.],1.)
 def test_conflicting_rivals(self):
    s=torch.tensor([[0.,.4,-.2],[0.,-.2,.4]],dtype=torch.float64)
    h,r=joint_source_waterfill(s,0,[1.,1.],1.)
    self.assertAlmostEqual(float(h[0]),1/3,places=8)
    self.assertAlmostEqual(float(h[1]),-1/6,places=8);self.assertAlmostEqual(float(h[2]),-1/6,places=8)
if __name__=='__main__':unittest.main()
