import itertools,unittest
import numpy as np
from map_capacity import pair_tails,distances,target_bounds,admission
class Capacity(unittest.TestCase):
 def test_exact_enumeration(self):
  for h in range(1,5):
   for m in range(1,4):
    for f in range(h+1):
     n=h*(m-1);s=h-2*f;p=sum(s+sum(x)<=0 for x in itertools.product((-1,1),repeat=n))/2**n
     self.assertAlmostEqual(float(pair_tails(h,m,f)),p);self.assertGreaterEqual(float(pair_tails(h,m,f,'hoeffding'))+1e-14,p)
 def test_duplicates_and_bounds(self):
  a=np.array([[1,1,-1],[-1,-1,1],[1,1,-1]]);h=distances(a);self.assertEqual(h[0,1],3);self.assertEqual(h[0,2],0);self.assertEqual(admission(h,0),0);self.assertEqual(target_bounds(h,1)[0],1)
  b=np.array([[1,1,1,1],[-1,-1,-1,-1]]);self.assertEqual(target_bounds(distances(b),1,0).max(),0);self.assertEqual(target_bounds(distances(b),1,2).max(),1)
