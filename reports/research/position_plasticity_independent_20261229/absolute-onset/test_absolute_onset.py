import unittest,torch
from absolute_onset import feasible,score,G,Q,P,EOS
def row(x,m,short=True,fresh=True):
 return dict(read=x,scores=[m,0.,0.,0.],pos=0,target=G if short else Q,fresh=fresh)
class AbsoluteTests(unittest.TestCase):
 def test_both_constraints(self):
  a=row([1.,0.],-.5);b=row([0.,1.],.4,False);r=feasible(a,b,[a,b])
  self.assertEqual(r['status'],'feasible_pairwise_only');self.assertAlmostEqual(r['new'][0],.1);self.assertAlmostEqual(r['new'][1],.1)
  self.assertAlmostEqual(r['delta_norm'],(.6**2+.5**2)**.5)
 def test_eventless(self):self.assertEqual(feasible(row([0.,0.],0.,fresh=False),row([1.,0.],0.,False),[])['status'],'eventless')
 def test_old_satisfied(self):self.assertEqual(feasible(row([1.,0.],.2),row([0.,1.],-.2,False),[])['delta_norm'],0.)
 def test_degenerate_conflict(self):self.assertEqual(feasible(row([1.,0.],0.),row([1.,0.],0.,False),[])['status'],'infeasible_or_degenerate')
 def test_full_rival_not_tracked(self):
  ids=list(range(50257));v=torch.zeros(len(ids));v[G]=.2;v[12]=.7
  r=score(ids,v,G);self.assertEqual(r['rival'],12);self.assertEqual(r['rank'],2);self.assertAlmostEqual(r['margin'],-.5)
 def test_top_target_uses_second(self):
  ids=list(range(50257));v=torch.zeros(len(ids));v[G]=1.;v[Q]=.5
  r=score(ids,v,G);self.assertEqual(r['rival'],Q);self.assertEqual(r['rank'],1);self.assertAlmostEqual(r['margin'],.5)
if __name__=='__main__':unittest.main()
