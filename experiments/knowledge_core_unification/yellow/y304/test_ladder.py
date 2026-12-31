import unittest
import numpy as np
from .ladder import nested,Ladder,Prepared
class Tests(unittest.TestCase):
    def test_exact_fallback_and_nested(self):
        r=np.random.default_rng(42);u,_=np.linalg.qr(r.normal(size=(128,20)));data=r.normal(size=(50,20))@u.T
        bases=nested(u[:,:4],data,(4,8,12,16));w=r.normal(size=(128,256));x=r.normal(size=(8,4))@u[:,:4].T;x[3]+=r.normal(size=128)
        p=Ladder(bases,w);q=p.prepare(x,1e-8);self.assertEqual(q.rank[3],0);self.assertTrue(np.all(q.rank[[0,1,2,4,5,6,7]]==4))
        for a,b in zip(bases,bases[1:]):np.testing.assert_array_equal(a,b[:,:a.shape[1]])
        np.testing.assert_array_equal(q.base,x@p.U);np.testing.assert_allclose(p.read(q),x@w,rtol=0.,atol=1e-8)
        q0=p.prepare(x,0.);np.testing.assert_array_equal(p.read(q0),x@w)
        with self.assertRaises(ValueError):p.read(Prepared(q.x,q.groups,q.fallback,q.rank,q.bound,q.base,q.atol,q.root))
