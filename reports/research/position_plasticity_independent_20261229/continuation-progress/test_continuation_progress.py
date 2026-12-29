import unittest
import numpy as np
from continuation_progress import maximin,worst_rows
from direction_credit import project,intervals
class ProgressTests(unittest.TestCase):
 def test_balanced_real_reads(self):
  A=np.eye(2);x=np.array([1.,0.]);z=np.zeros((2,2));e=np.array([1.,0.]);t=[0,0];lo=np.full(2,-np.inf);hi=np.full(2,np.inf)
  y,r=maximin(x,A,lo,hi,z,t,e,1.,[0,1],1.)
  np.testing.assert_allclose(y,[2**-.5,2**-.5],atol=1e-6);self.assertEqual(r['status'],'progress_solved');self.assertAlmostEqual(r['objective_gain'],2**-.5,places=6)
 def test_protect_anchor(self):
  A=np.eye(2);x=np.array([1.,0.]);z=np.zeros((2,2));e=np.array([1.,0.]);lo=np.array([-np.inf,-np.inf]);hi=np.array([np.inf,.2]);y,r=maximin(x,A,lo,hi,z,[0,0],e,1.,[0,1],1.)
  self.assertLessEqual(y[1],.2000001);self.assertAlmostEqual(r['predicted_worst'],.2,places=6);self.assertLessEqual(np.linalg.norm(y),1.0000001)
 def test_new_rival_cut(self):
  A=np.array([[1.,0.],[0.,1.]]);x=np.array([0.,1.]);z=np.array([[0.,0.,-.1],[0.,0.,-.1]]);e=np.array([1.,0.,.99]);lo=np.full(2,-np.inf);hi=np.full(2,np.inf)
  y,r=maximin(x,A,lo,hi,z,[0,0],e,1.,[0,1],1.);vals,rv=worst_rows(A,z,[0,0],e,1.,y,[0,1])
  self.assertEqual(rv,[2,2]);self.assertAlmostEqual(min(vals),.1+.01/np.sqrt(2),places=6);self.assertGreaterEqual(r['cut_iterations'],2)
 def test_single_current_no_better_same_projection_radius(self):
  x=np.array([1.,1.]);A=np.eye(2);lo=np.array([-np.inf,-np.inf]);hi=np.array([.2,np.inf]);near,_=project(x,A,lo,hi);B=np.vstack([A,x]);l=np.r_[lo,-np.inf];h=np.r_[hi,np.inf];z=np.zeros((3,2));e=np.array([1.,0.]);y,r=maximin(x,B,l,h,z,[0,0,0],e,1.,[2],np.linalg.norm(near));self.assertLess(r['objective_gain'],1e-6);np.testing.assert_allclose(y,near,atol=1e-6)
 def test_zero_cap(self):
  A=np.eye(2);x=np.ones(2);z=np.zeros((2,2));e=np.array([1.,0.]);y,r=maximin(x,A,np.full(2,-np.inf),np.full(2,np.inf),z,[0,0],e,1.,[0,1],0.);np.testing.assert_array_equal(y,[0.,0.]);self.assertEqual(r['status'],'zero_budget')
if __name__=='__main__':unittest.main()
