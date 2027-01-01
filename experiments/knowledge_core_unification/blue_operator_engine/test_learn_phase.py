import unittest
import numpy as np
from .learn_phase import acquire
from .phasors import PhasePermutation
class LearnPhaseTests(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.x=r.normal(size=(28,12))+1j*r.normal(size=(28,12))
        self.op=PhasePermutation(r.permutation(12),r.uniform(-np.pi,np.pi,12))
        self.y=self.op.apply(self.x)
    def test_unknown_assignment_recovered(self):
        a=acquire(self.x[:12],self.y[:12],self.x[12:20],self.y[12:20])
        self.assertEqual(a.status,'qualified')
        np.testing.assert_array_equal(a.operator.permutation,self.op.permutation)
        np.testing.assert_allclose(a.operator.apply(self.x[20:]),self.y[20:],atol=1e-12)
    def test_ambiguity_and_reuse(self):
        x=self.x.copy();x[:,1]=x[:,0]
        a=acquire(x[:12],self.op.apply(x[:12]),x[12:20],self.op.apply(x[12:20]))
        self.assertEqual(a.status,'ambiguous')
        with self.assertRaises(ValueError):acquire(self.x[:12],self.y[:12],self.x[4:12],self.y[4:12])
    def test_cal_refusal(self):
        a=acquire(self.x[:12],self.y[:12],self.x[12:20],self.y[12:20]*-1)
        self.assertEqual(a.status,'calibration_refused')
if __name__=='__main__':unittest.main()
