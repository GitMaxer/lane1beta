import unittest,numpy as np
from .allocator import optimize
class Test(unittest.TestCase):
 def test_conserved_swap(self):
  g=np.linspace(-.8,.8,128);k=np.ones(128);e=np.ones(128,bool);s=g>0;b=np.linspace(10,0,128)
  a,r=optimize(g,k,e,s,b);actual=(g+k*(a-1.5)>0)&e
  self.assertEqual(int(actual.sum()),64);self.assertEqual(float(a.astype(float).sum()),192.);self.assertGreater(len(r['swaps']),0);self.assertGreater(r['priority_gain'],0);self.assertLessEqual(r['l1'],24.)
 def test_no_feasible(self):
  g=np.full(128,-10.);a,r=optimize(g,np.ones(128),np.ones(128,bool),g>0,np.ones(128))
  np.testing.assert_array_equal(a,np.full(128,1.5));self.assertEqual(r['swaps'],[])
if __name__=='__main__':unittest.main()
