import unittest,numpy as np
from experiment_a12 import split,choose_conditional,leaf_cut,evaluate
class Test(unittest.TestCase):
 def test_no_forced_singleton(self):
  p,c=choose_conditional(np.array([[.4,.9],[.8,.1]]),np.array([0,1]),np.array([0,1]),np.array([0,1]));self.assertTrue(np.array_equal(p,[0,1]));self.assertTrue(np.allclose(c,[.2,.05]))
 def test_separate_unknown_gate(self):
  p=np.array([0,0,0,0]);m=np.array([.9,.8,.7,.1]);y=np.array([0,1,2,2]);a=np.ones(4,bool);cut=leaf_cut(p,m,y,[0],[1],a,a);self.assertGreater(cut,.8)
 def test_coarse_only(self):
  y=np.array([0,1,2]);gp=np.array([0,0,0]);ga=np.array([True,True,False]);lp=np.zeros(3,int);la=np.array([True,False,False]);r=evaluate(gp,ga,lp,la,y,np.array([0,0,1]),[0],[0],[0],[1]);self.assertEqual(r['unknown_leaf_partial_correct'],1);self.assertEqual(r['unknown_coarse_false_accept'],0)
if __name__=='__main__':unittest.main()
