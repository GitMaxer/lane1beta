import unittest,numpy as np
from .project import project_fast
from ..y418.bank import project
class Test(unittest.TestCase):
 def test_exact_random_ties_and_bounds(self):
    rng=np.random.default_rng(20261231)
    for _ in range(500):
        lo=rng.integers(0,100,16);hi=lo+rng.integers(0,129-lo);m=lo+rng.integers(0,hi-lo+1);total=int(rng.integers(lo.sum(),hi.sum()+1));np.testing.assert_array_equal(project_fast(m,lo,hi,total),project(m,lo,hi,total))
 def test_tie_index_and_refusal(self):
    m=np.full(16,3);lo=np.zeros(16,dtype=int);hi=np.full(16,6)
    self.assertEqual(project_fast(m,lo,hi,49).ravel().tolist(),[4]+[3]*15);self.assertEqual(project_fast(m,lo,hi,47).ravel().tolist(),[2]+[3]*15)
    with self.assertRaises(ValueError):project_fast(m,lo,hi,100)
if __name__=='__main__':unittest.main()
