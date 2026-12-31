from itertools import product
import unittest
import numpy as np
from .robust import robust

class Test(unittest.TestCase):
 def test_exact_bruteforce_small(self):
    rng=np.random.default_rng(20261231)
    for _ in range(24):
        v=rng.integers(0,4,(3,2,2));flat=v.reshape(3,4);total=int(flat.sum(1).min());lo=flat.min(0);hi=flat.max(0)
        feasible=[np.array(p) for p in product(*(range(a,b+1) for a,b in zip(lo,hi))) if sum(p)==total]
        loss=lambda x:int(abs(flat-x).sum(1).max())
        baseline=max(feasible,key=loss).reshape(2,2)
        out,r=robust(v,baseline)
        opt=min(map(loss,feasible));self.assertEqual(r['optimum'],opt);self.assertEqual(loss(out.ravel()),opt)
        if opt==loss(baseline.ravel()):np.testing.assert_array_equal(out,baseline)
        else:self.assertEqual(tuple(out.ravel()),min(tuple(p) for p in feasible if loss(p)==opt))
 def test_reject_invalid(self):
    v=np.ones((3,8,2),dtype=int)
    with self.assertRaises(ValueError):robust(v,np.zeros((8,2),dtype=int))
    with self.assertRaises(ValueError):robust(v.astype(float),v[0])
if __name__=='__main__':unittest.main()
