import unittest
import numpy as np
from .memory import Memory
from ..y334.secant import step
from ..y332.geometry import old_span
class TestMemory(unittest.TestCase):
    def test_exact_axis(self):
        m=Memory(4,2);a=np.eye(4);y=np.arange(8).reshape(4,2)
        for x,t in zip(a,y):
            self.assertTrue(m.add(x,t))
        np.testing.assert_array_equal(m.dense,y);np.testing.assert_array_equal(m.predict(a),y);self.assertFalse(m.add(a[0],y[1]))
    def test_protection_and_fallback(self):
        rng=np.random.default_rng(42);a=rng.normal(size=(8,32));a/=np.linalg.norm(a,axis=1)[:,None];y=rng.normal(size=(8,6));base=np.zeros((32,6));m=Memory(32,6);h=[]
        for x,t in zip(a,y):
            old=m.C.copy();base,r=step(base,x,t,old_span(h,32),2);self.assertEqual(m.add(x,t),r['applied']);np.testing.assert_array_equal(old,m.C[:-1]);np.testing.assert_allclose(m.dense,base,atol=1e-13);h.append(x)
        x=a[0]+1e-11*a[1];x/=np.linalg.norm(x);base,r=step(base,x,y[0],old_span(h,32),2);self.assertEqual(m.add(x,y[0]),r['applied']);self.assertTrue(m.span.fallback);np.testing.assert_allclose(m.dense,base,atol=1e-13)
if __name__=='__main__':unittest.main()
