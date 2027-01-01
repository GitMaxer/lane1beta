import unittest
import numpy as np
from .priority import matched
from .state import _masked
class Test(unittest.TestCase):
 def test_exact_cost_different_mask(self):
  g=np.full(128,-.5);s=np.ones(128);e=np.ones(128,bool);p=np.zeros(128);p[:2]=[2.,1.]
  a,r=matched(g,s,e,p,2,sham=False);b,q=matched(g,s,e,p,2,sham=True)
  self.assertTrue(r['matched_cost'] and q['matched_cost']);self.assertFalse(r['mask_equal']);self.assertFalse(np.array_equal(a,b));self.assertEqual(r['tonic_l1'],q['tonic_l1'])
 def test_unequal_refused(self):
  g=np.full(128,-.5);g[17:19]=-2.;s=np.ones(128);e=np.ones(128,bool);p=np.zeros(128);p[:2]=[2.,1.]
  a,r=matched(g,s,e,p,2,sham=False);b,q=matched(g,s,e,p,2,sham=True)
  self.assertIsNone(a);self.assertIsNone(b);self.assertEqual(r['reason'],'unequal_exact_tonic_cost')
 def test_unreachable(self):
  a,r=matched(np.full(128,-100.),np.ones(128),np.ones(128,bool),np.ones(128),2,sham=False);self.assertIsNone(a);self.assertEqual(r['reason'],'candidate_unreachable')
 def test_masked_copy(self):
  x={'a':{'b':2,'c':3},'d':[4,5]};z=_masked(x,[('a','b'),('d',0)]);self.assertEqual(x,{'a':{'b':2,'c':3},'d':[4,5]});self.assertEqual(z,{'a':{'b':None,'c':3},'d':[None,5]})
if __name__=='__main__':unittest.main()
