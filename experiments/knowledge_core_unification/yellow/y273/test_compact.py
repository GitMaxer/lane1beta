import unittest
import numpy as np
from .compact import MeshFactor,pin,frames,windows
from ..y270.identify import Response

class TestCompact(unittest.TestCase):
    def test_isometry_and_stale(self):
        r=np.random.default_rng(42);W=r.normal(size=(128,256));f=MeshFactor(W,expected_pin=pin(W));x=r.normal(size=(12,128))
        z=f.encode(x);y=x@W
        np.testing.assert_allclose(f.decode(z),y,atol=2e-12)
        np.testing.assert_allclose(z@z.T,y@y.T,rtol=1e-10,atol=2e-10)
        self.assertTrue(f.verify(W));self.assertFalse(f.verify(W+1))
        with self.assertRaises(ValueError):f.left.setflags(write=True)
        with self.assertRaises(ValueError):MeshFactor(W+1,expected_pin=pin(W))
    def test_model_commutes(self):
        r=np.random.default_rng(4);W=r.normal(size=(128,256));f=MeshFactor(W);X=r.normal(size=(12,128));Y=r.normal(size=(3,12,128));q=r.normal(size=128)
        for m in ('candidate','shared','sham','nearest','mean','identity'):
            a=Response(X@W,Y@W,m,.1);b=Response(f.encode(X),f.encode(Y),m,.1)
            for g in (.35,.4,.55,.7,.75):
                np.testing.assert_allclose(a.read(q@W,g),f.decode(b.read(f.encode(q),g)),atol=4e-12,rtol=1e-10)
    def test_event_mask(self):
        X=np.ones((8,128));w=[0,5,0,0,7,0,0,6];v=frames(X,w)
        self.assertEqual(np.count_nonzero(v),3*128);self.assertEqual(windows(v,128).shape,(2,128));self.assertEqual(windows(v,256).shape,(2,256))
if __name__=='__main__':unittest.main()
