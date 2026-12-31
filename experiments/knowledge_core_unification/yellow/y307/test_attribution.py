import unittest
import numpy as np
from .attribution import Attribution
class Tests(unittest.TestCase):
    def test_trace_conservation_and_saturation(self):
        a=Attribution(np.array([2.,8.,0.],dtype='f4'))
        q=a.step('A',np.array([3.,8.,1.],dtype='f4'));np.testing.assert_allclose(q['effective_increment'],[1.3,1.2,1.],atol=1e-12)
        old=a.parts['A'].copy()
        v=np.minimum(np.float32(.85)*a.previous.astype('f4')+np.array([1.,0.,5.],dtype='f4'),8.);q=a.step('B',v)
        np.testing.assert_allclose(a.parts['A'],old*.85,atol=1e-7)
        self.assertTrue(np.all(q['source_trace']<=v));np.testing.assert_allclose(q['source_trace']+q['foreign_trace'],v,atol=1e-12)
        q=a.step('A',np.minimum(np.float32(.85)*a.previous.astype('f4')+.5,8.));self.assertTrue(np.all(q['source_trace']>=q['effective_increment']))
        with self.assertRaises(ValueError):a.step('B',np.zeros(3))
