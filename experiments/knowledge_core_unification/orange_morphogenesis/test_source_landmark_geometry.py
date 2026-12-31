import unittest
import numpy as np
from .source_landmark_geometry import landmarks,target,fit_nonnegative_landmark
class TestLandmarks(unittest.TestCase):
    def test_fit_only_nonnegative_geometry(self):
        rows=[{'x':1.,'z':.5},{'x':.5},{'y':1.},{'y':.5},{'z':1.},{}];ids,w=landmarks(rows,max_landmarks=3,min_count=2);self.assertEqual(set(ids),{'x','y','z'});y=target(rows,ids,w);self.assertEqual(y.shape,(6,3));self.assertTrue(np.all(y>=0));g=np.random.default_rng(42);X=g.normal(size=(6,4));coef,info=fit_nonnegative_landmark(X,y,X,y);self.assertEqual(coef.shape,(4,3))
