import unittest,numpy as np
from .guard import choose,GUARD
class Test(unittest.TestCase):
 def test_target(self):
  g=np.linspace(-.8,.8,128);k=np.ones(128);e=np.ones(128,bool);p=np.linspace(10,0,128)
  for n in (16,32,64,96):
   q,status=choose(g,k,e,p,n,limit=1.)
   self.assertIsNotNone(q);v,s,_=q;self.assertEqual(int(s.sum()),n);self.assertEqual(float(v.sum()),192.);self.assertTrue(np.all((g+k*(v-1.5))[s]>GUARD))
if __name__=='__main__':unittest.main()
