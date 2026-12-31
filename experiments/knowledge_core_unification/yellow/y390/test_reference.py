import unittest,numpy as np
from .reference import choose
class Test(unittest.TestCase):
 def test_feasible(self):
  g=np.linspace(-.8,.8,128);k=np.ones(128);e=np.ones(128,bool);p=np.linspace(10,0,128)
  for n in (16,32,64,96):
   q,status=choose(g,k,e,p,n,limit=1.)
   self.assertIsNotNone(q);v,s,_=q;self.assertEqual(int(s.sum()),n);self.assertEqual(float(v.sum()),192.);np.testing.assert_array_equal(e&(g+k*(v-1.5)>0),s)
 def test_impossible(self):
  v,status=choose(np.full(128,-10.),np.ones(128),np.ones(128,bool),np.ones(128),1)
  self.assertIsNone(v);self.assertEqual(status,'count_bound')
if __name__=='__main__':unittest.main()
