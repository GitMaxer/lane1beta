import unittest
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from experiments.knowledge_core_unification.yellow.y641.policy import seal,choose,original
from experiments.knowledge_core_unification.yellow.y641.run import compare,ORDERS
class Policy(unittest.TestCase):
 def test_no_future_control(self):
  p=stamp(dict(tick=8,requested_coordinates=3,status='complete_nominal_proposal_panel',candidates=[dict(zone=z,current_mass_units=7+z,physical_authority=False) for z in range(4)]));x=seal(p,dict(clock=[7]*2,owner_sha='o',root_sha='r'));self.assertEqual(original(x,1)['selected']['zone'],1);self.assertEqual(choose(x,[1,3],[False]*4,True,1)['selected']['zone'],3);self.assertIsNone(choose(x,[1,3],[False]*4,False,1));self.assertEqual(choose(x,[1,3],[False,True,False,True],False,1)['selected']['zone'],1)
 def test_strict_cost_and_noop(self):
  def a(s,n,m,u=0,tr=None):return dict(status=s,route_ticks=n,final_ledger=dict(spent=[m,16]),tonic_units=u,trigger=tr)
  base=a('qualified_complete_field',10,10);self.assertFalse(compare(base,a('qualified_complete_field',9,11))['strict_benefit']);self.assertFalse(compare(base,a('qualified_complete_field',9,9,1))['strict_benefit']);self.assertTrue(compare(base,a('qualified_complete_field',9,9))['strict_benefit']);self.assertTrue(compare(base,a('stock_refusal',64,8))['completion_regression']);self.assertTrue(compare(a('stock_refusal',64,8),a('qualified_complete_field',40,10,2,{}))['strict_benefit']);self.assertFalse(compare(base,base)['strict_benefit']);self.assertEqual(ORDERS[28783],('adaptive','stock'))
if __name__=='__main__':unittest.main()
