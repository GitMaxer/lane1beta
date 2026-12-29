import unittest,torch
from independent_run import Gate

class GateTests(unittest.TestCase):
 def test_position_gate(self):
  U=torch.randn(11,7);B=torch.randn(11,7)
  for mode,allowed in (('stock',[True]*3),('content_only',[True,True,False]),('eos_only',[False,False,True]),('freeze',[False]*3)):
   g=Gate(mode)
   for i,(onset,target,admit) in enumerate(zip((True,False,False),(1,2,99),allowed)):
    y=g.project(U,onset,target,99,.01,i)
    self.assertTrue(torch.equal(y,U if admit else torch.zeros_like(U)))
    g.measure(B,B+y*.01,i)
    self.assertEqual(g.rec[-1]['admitted'],admit)
    self.assertEqual(g.actual[-1]['actual_delta_norm']>0,admit)
 def test_count_control(self):
  g=Gate('count_matched',{'training':{'encoder_applied':[{}]*6}},{'training':{'encoder_applied':[{'actual_delta_norm':1.}]*3}})
  U=torch.ones(3,3);B=torch.zeros_like(U)
  for i in range(6):
   y=g.project(U,False,i,99,.01,i);g.measure(B,B+y*.01,i)
  self.assertEqual(g.slots,{1,3,5});self.assertEqual(g.budget()['actual_count'],3)
 def test_norm_budget_control(self):
  g=Gate('norm_matched',{'training':{'encoder_applied':[{}]*4}},{'training':{'encoder_applied':[{'actual_delta_norm':.08}]}})
  U=torch.ones(3,3);B=torch.zeros_like(U)
  for i in range(4):
   y=g.project(U,False,i,99,.01,i);g.measure(B,B+y*.01,i)
  self.assertTrue(all(0<=r['scale']<=1. for r in g.rec))
  self.assertAlmostEqual(g.budget()['actual_path_norm'],.08,places=7)
if __name__=='__main__':unittest.main()
