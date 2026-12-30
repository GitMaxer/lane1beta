import unittest,numpy as np
from adaptive_context_binding import Allocator
class AllocationTests(unittest.TestCase):
 def test_no_remap(self):
  r=np.random.default_rng(42);x=r.normal(size=(6,516));a=Allocator(9011,516);p=a.allocate('north',x);q=a.allocate('east',x)
  self.assertIs(p,a.choices['north']);self.assertTrue(np.array_equal(q.transform.transform(q.transform.transform(x)),x));self.assertLessEqual(q.max_cross,float(np.abs(a.prior['north']@a.code('east',0).transform(x/np.linalg.norm(x,axis=1,keepdims=True)).T).max()))
  with self.assertRaises(ValueError):a.allocate('north',x)
if __name__=='__main__':unittest.main()
