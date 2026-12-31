import unittest
import numpy as np
from .span import Span
from ..y332.geometry import old_span
class TestSpan(unittest.TestCase):
    def test_independent_and_exact_duplicates(self):
        rng=np.random.default_rng(42);a=rng.normal(size=(20,64));a/=np.linalg.norm(a,axis=1)[:,None];s=Span(64)
        for i,row in enumerate(a):
            s.add(row);Q=old_span(a[:i+1],64);np.testing.assert_allclose(s.basis@s.basis.T,Q@Q.T,atol=2e-14)
        s.add(a[2]);self.assertEqual(s.duplicates,1);self.assertEqual(s.basis.shape,(64,20));self.assertFalse(s.fallback)
    def test_uncertain_fallback_and_history(self):
        s=Span(4);a=np.array([1.,0,0,0]);b=np.array([1.,1e-11,0,0]);b/=np.linalg.norm(b)
        s.add(a);s.add(b);self.assertTrue(s.fallback)
        c=np.array([0.,0.,1.,0]);s.add(c);self.assertEqual(s.rebuilds,2);self.assertEqual(len(s.rows),3)
        D=old_span([a,b,c],4);np.testing.assert_array_equal(s.basis,D)
    def test_full_rank(self):
        s=Span(4)
        for a in np.eye(4):s.add(a)
        s.add(np.ones(4)/2);self.assertFalse(s.fallback);np.testing.assert_allclose(s.basis@s.basis.T,np.eye(4),atol=1e-14)
    def test_bad(self):
        s=Span(4)
        with self.assertRaises(ValueError):s.add(np.ones(4))
if __name__=='__main__':unittest.main()
