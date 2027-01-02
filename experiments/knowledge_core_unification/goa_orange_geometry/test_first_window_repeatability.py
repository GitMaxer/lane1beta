import unittest
import numpy as np
from .first_window_repeatability import repeatability,fit_combined
from .extract_first_window_repeatability import read_fixed_first
from .benchmark_first_window_repeatability import models,acquire,compare


class FirstRepeatabilityTest(unittest.TestCase):
    def fixture(self,n=24):
        rng=np.random.default_rng(42)
        raw=rng.normal(size=(n,200,6))*.3
        raw[:,:,2]+=1
        return raw

    def test_repeatability_rotation_invariance_and_constant(self):
        raw=self.fixture();q,_=np.linalg.qr(np.random.default_rng(77).normal(size=(3,3)))
        rotated=np.concatenate([raw[:,:,:3]@q,raw[:,:,3:]@q],2)
        np.testing.assert_allclose(repeatability(raw),repeatability(rotated),rtol=1e-12,atol=1e-12)
        constant=np.zeros((1,200,6));constant[:,:,2]=1
        np.testing.assert_array_equal(repeatability(constant),np.zeros((1,12)))
        with self.assertRaises(ValueError):repeatability(np.zeros((1,2,200,6)))
        with self.assertRaises(ValueError):repeatability(np.zeros((1,200,6)))

    def test_fixed_first_interpolation_only_local_range(self):
        dt=50_000_000;t=np.arange(202,dtype=np.int64)*dt+dt
        v=np.tile(np.array([1.,2.,3.]),(len(t),1))
        x=read_fixed_first((t,v),(t,v),int(t[1]))
        self.assertEqual(x.shape,(200,6))
        np.testing.assert_allclose(x[:,:3],np.tile(np.array([1,2,3])/9.80665,(200,1)))
        with self.assertRaises(ValueError):read_fixed_first((t,v),(t,v),int(t[0]))

    def test_same_budget_and_poisoned_unselected_second(self):
        raw=self.fixture(80);rng=np.random.default_rng(42)
        w=rng.random((80,2,12));y=w.mean(1)+rng.normal(size=(80,12))*.05;g=np.repeat(np.arange(8),10)
        m=models(w,raw,y,g)
        pred,risk,sel,count=acquire(w,raw,m,'repeat_gain',23,42,proof=True)
        self.assertEqual(pred.shape,(80,12));self.assertEqual(sel.sum(),23)
        self.assertEqual(count['poison_unselected_exact'],57)
        self.assertEqual(m['repeat_gain'].nbytes,m['gain'].nbytes)
        self.assertEqual(m['combined_gain'].nbytes,584)

    def test_combined_shape_and_actor_balance(self):
        rng=np.random.default_rng(123);x=rng.normal(size=(80,24));g=np.repeat(np.arange(8),10);y=x[:,3]
        m=fit_combined(x,y,g)
        m2=fit_combined(np.r_[x,x[:10]],np.r_[y,y[:10]],np.r_[g,g[:10]])
        np.testing.assert_allclose(m(x),m2(x),rtol=1e-12,atol=1e-12)
        self.assertEqual(m.nbytes,584)
        with self.assertRaises(ValueError):m(np.zeros((1,12)))
