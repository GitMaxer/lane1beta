import unittest,numpy as np
from bounded_resonator import solve,commitment,MODES
class ResonatorTests(unittest.TestCase):
 def test_no_false_verification(self):
  rng=np.random.default_rng(42);books=[rng.choice([-1.,1.],size=(8,512)).astype(np.float32)for _ in range(3)];truth=(2,4,6);q=np.prod([b[i]for b,i in zip(books,truth)],axis=0);a=[tuple(range(8))]*3
  for m in MODES:
   v=solve(q,books,a,commitment(truth),m,42);self.assertEqual(v['candidate'],truth if v['status']=='verified'else None)
   self.assertIsNone(solve(q,books,a,commitment((100,100,100)),m,42)['candidate']);self.assertEqual(solve(q,books,a,None,m,42)['sweeps'],0)
 def test_constrained(self):
  b=[np.array([[1.,-1.],[-1.,1.]],dtype=np.float32)]*2;q=np.array([1.,1.],dtype=np.float32)
  for m in MODES:self.assertEqual(solve(q,b,[(1,),(1,)],commitment((1,1)),m,42)['candidate'],(1,1))
if __name__=='__main__':unittest.main()
