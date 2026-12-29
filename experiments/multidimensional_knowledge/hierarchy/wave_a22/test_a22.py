import unittest,numpy as np
from experiment_a22 import Endpoint,selector
class Test(unittest.TestCase):
 def test_no_peek_duplicate(self):
  y=np.array([[1,2],[0,1]]);o=np.full_like(y,-1);e=Endpoint(y,o,1)
  with self.assertRaises(ValueError):e.oracle_choose(np.array([0]),0,1,np.random.default_rng(1))
  self.assertEqual(e.reveal(np.array([0]),0)[0],1)
  with self.assertRaises(ValueError):e.reveal(np.array([0]),0)
 def test_selector_no_target(self):
  r=np.random.default_rng(1);x=r.normal(size=(10,4));o=np.full((10,2),-1);o[:4,0]=[0,1,0,1];b=r.normal(size=(5,2));b[-1]=[2,2];w=r.normal(size=(5,2));i=np.arange(4,10)
  for p in ('random','uncertainty','diversity','context_coverage'):
   a=selector(p,x,o,0,i,2,w,b,np.random.default_rng(2));self.assertEqual(len(set(a)),2);self.assertTrue(np.all(np.isin(a,i)))
if __name__=='__main__':unittest.main()
