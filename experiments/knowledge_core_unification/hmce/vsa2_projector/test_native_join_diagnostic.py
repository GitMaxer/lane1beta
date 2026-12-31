import unittest
import numpy as np
from .native_join_diagnostic import join_moments,moments,transition_moments,join_transition
from .contextual import _unit

class JoinControls(unittest.TestCase):
    def test_moment_and_transition_oracles(self):
        rng=np.random.default_rng(7633)
        for _ in range(256):
            a,b=(rng.normal(size=(rng.integers(2,12),64)) for _ in range(2))
            ma,mb=(rng.random(len(x))>.5 for x in (a,b));v=np.vstack((a,b));m=np.r_[ma,mb];pos=np.arange(len(v))
            w=np.where(m,3.5*(1+.15*pos/len(v)),.25)
            ref=_unit((v*w[:,None]).sum(0)/w.sum())
            np.testing.assert_allclose(join_moments(moments(a,ma),moments(b,mb)),ref,rtol=0,atol=6e-16)
            u=np.stack([_unit(x) for x in v]);direct=_unit((np.roll(u[:-1],1,axis=1)*u[1:]).sum(0))
            t=join_transition(transition_moments(a),transition_moments(b))
            np.testing.assert_allclose(t,direct,rtol=0,atol=6e-16)
    def test_distinct_unit_vectors_can_have_same_delay(self):
        a=np.full(64,.125);b=a.copy();b[:2]+=(.003,-.003);b=_unit(b)
        self.assertGreater(np.linalg.norm(a-b),0.)
        np.testing.assert_array_equal(np.rint((1-a/.5)*.5*80),np.rint((1-b/.5)*.5*80))
    def test_invalid_moment_shape(self):
        with self.assertRaises(ValueError):moments(np.zeros((2,64)),[True])
        with self.assertRaises(ValueError):moments(np.full((2,64),np.nan),[True,False])

if __name__=="__main__":unittest.main()
