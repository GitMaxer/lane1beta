import unittest,numpy as np
from test_pair_local import rec
from balanced_credit import balanced_endpoint,acquire_balanced
from consolidation import Memory
class Balanced(unittest.TestCase):
 def test_no_one_sided_change(self):
  a=rec([-.001,-.002],[0,0]);g,r=balanced_endpoint(a,np.array([1.,-1.]),np.zeros(2));self.assertEqual(r['pairs'],0);self.assertEqual(np.linalg.norm(g),0.)
 def test_two_opposite_crossings(self):
  a=rec([-.002,.002],[0,1]);g,r=balanced_endpoint(a,np.array([1.,-1.]),np.full(2,.001));self.assertEqual(r['pairs'],1);self.assertGreater(np.linalg.norm(g),0.)
 def test_no_peer_witness(self):
  a=rec([-.001,.002],[0,1]);b=rec([-.01,.01],[0,1]);p=[dict(phase=1,zones={0:(a,b)}),dict(phase=1,zones={0:(a,b)})];d,r=acquire_balanced(p,[Memory.empty(2)]);self.assertEqual(d[0].norm,0.)
if __name__=='__main__':unittest.main()
