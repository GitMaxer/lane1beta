import unittest,numpy as np
from experiment_a24 import reliability,context_counts,update_context,R
class Test(unittest.TestCase):
 def test_no_evidence_no_prior(self):
  a=np.zeros((R,5,7),int);b=a.copy();rel,f=reliability(a,b);self.assertTrue(np.all(rel==0));self.assertTrue(np.all(f==1))
 def test_conflicting_witness_refusal(self):
  a=np.zeros((R,5,7),int);b=a.copy();a[0,0,1]=100;b[0,0,2]=100;r,f=reliability(a,b);self.assertEqual(r[0,0],0);b[0,0,2]=0;b[0,0,1]=100;r,f=reliability(a,b);self.assertGreater(r[0,0],0)
 def test_exact_context_update(self):
  o=np.array([[0,1,1,2,0,0],[0,-1,1,2,0,0]]);r=np.array([0,1]);C=context_counts(o,r);old=o[0,:2].copy();o[0,1]=2;update_context(C,r,0,1,old,o[0,:2]);self.assertTrue(all(np.array_equal(a,b)for a,b in zip(C,context_counts(o,r))))
if __name__=='__main__':unittest.main()
