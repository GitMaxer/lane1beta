import unittest
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from experiments.knowledge_core_unification.yellow.y629.policy import seal,choose,original
class Policy(unittest.TestCase):
 def setUp(self):
  self.p=stamp(dict(tick=86,requested_coordinates=4,status='complete_nominal_proposal_panel',candidates=[dict(zone=z,current_mass_units=10+z,physical_authority=False) for z in range(4)]));self.c=dict(clock=[85]*2,owner_sha='o',root_sha='r')
 def test_current_only(self):
  x=seal(self.p,self.c);self.assertEqual(original(x)['selected']['zone'],0);self.assertEqual(choose(x,[3,0],[False]*4,True)['selected']['zone'],3);self.assertIsNone(choose(x,[3,0],[False]*4,False));self.assertEqual(choose(x,[3,0],[True,False,False,True],False)['selected']['zone'],0)
 def test_invalid_prior_and_unknown(self):
  with self.assertRaises(ValueError):seal(self.p,{**self.c,'clock':[84]*2})
  x=seal(stamp({**{k:v for k,v in self.p.items() if k!='sha'},'status':'bounded_search_unknown_no_nomination'}),self.c);self.assertIsNone(choose(x,[3,0],[False]*4,True))
if __name__=='__main__':unittest.main()
