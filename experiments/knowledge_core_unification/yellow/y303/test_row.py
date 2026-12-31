import unittest
import numpy as np
from ..y302.read import Projector
from .row import RowProjector,Rows
class Tests(unittest.TestCase):
    def test_row_bound(self):
        r=np.random.default_rng(42);u,_=np.linalg.qr(r.normal(size=(128,4)));w=r.normal(size=(128,256));x=r.normal(size=(12,4))@u.T;x[3]+=r.normal(size=128)
        a=Projector(u,w);p=a.prepare(x);b=RowProjector(u,w);q=b.prepare(x)
        np.testing.assert_array_equal(q.bound,p.bound.max(1));y,g=b.read(q,1e-8);self.assertEqual(g.sum(),11);np.testing.assert_allclose(y,x@w,rtol=0.,atol=1e-8)
        y,g=b.read(q,0.);self.assertFalse(g.any());np.testing.assert_array_equal(y,x@w)
        with self.assertRaises(ValueError):b.read(Rows(q.x,q.c,q.bound,q.direct_round_bound,q.root),1e-8)
    def test_low_coverage(self):
        u=np.eye(16)[:,:4];w=np.ones((16,8));x=np.zeros((16,16));x[1:,7]=1
        b=RowProjector(u,w);p=b.prepare(x);y,g=b.read(p,1e-6);self.assertFalse(g.any());np.testing.assert_array_equal(y,x@w)
