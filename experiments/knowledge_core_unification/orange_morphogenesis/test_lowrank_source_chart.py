import unittest,numpy as np
from .lowrank_source_chart import fit_lowrank
class TestLowRank(unittest.TestCase):
    def test_select_known_rank(self):
        r=np.random.default_rng(121);x=r.normal(size=(20,16));q=r.normal(size=(8,16));u=r.normal(size=16);v=r.normal(size=16);y=2+np.outer(x@u,v);z=2+np.outer(q@u,v)
        c,d=fit_lowrank('a','b',x,y,q,z,tuple(range(20)));self.assertEqual(d['rank'],1);self.assertLessEqual(d['cal_error'],d['best_cal']*1.05+1e-12)
        self.assertEqual(np.linalg.matrix_rank(np.asarray(c.alpha),tol=1e-8),1)
