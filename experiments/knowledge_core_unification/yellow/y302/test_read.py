import unittest
import numpy as np
from .read import Projector,Prepared
class Tests(unittest.TestCase):
    def test_bound_and_fallback(self):
        rng=np.random.default_rng(42);u,_=np.linalg.qr(rng.normal(size=(128,4)));w=rng.normal(size=(128,256));x=rng.normal(size=(8,4))@u.T;x[3]+=rng.normal(size=128)
        p=Projector(u,w);q=p.prepare(x);exact=x@w;y,safe=p.read(q,1e-8)
        self.assertTrue(safe[0].all());self.assertFalse(safe[3].all());np.testing.assert_allclose(y,exact,atol=1e-8,rtol=0.)
        direct,mask=p.read(q,0.);np.testing.assert_array_equal(direct,exact);self.assertFalse(mask.any())
        self.assertTrue(np.all(abs(q.c@p.T-exact)<=q.bound))
        with self.assertRaises(ValueError):p.read(Prepared(q.x,q.c,q.bound,q.root),1e-8)
    def test_no_large_projection_escape(self):
        u=np.eye(16)[:,:4];w=np.ones((16,8));x=np.zeros((2,16));x[1,8]=1
        p=Projector(u,w);q=p.prepare(x);y,s=p.read(q,1e-6);self.assertTrue(s[0].all());self.assertFalse(s[1].any());np.testing.assert_array_equal(y,x@w)
