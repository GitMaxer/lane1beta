import unittest,numpy as np
from .reciprocal_cue_geometry import wedge_feature,fit,predict
class TestReciprocalCue(unittest.TestCase):
    def test_antisymmetric_feature_and_fit(self):
        r=np.random.default_rng(139);a=r.normal(size=(5,64));np.testing.assert_allclose(wedge_feature(a),-wedge_feature(a[::-1]),atol=1e-12)
        x=r.normal(size=(20,64));x=np.r_[x,-x];v=r.normal(size=(20,3));w=r.normal(size=(20,3));y=np.r_[np.c_[v,w],np.c_[v,-w]];pairs=[(i,i+20) for i in range(20)]
        p=predict(fit(x,y,pairs,ridge=.1,beta=10),x)
        self.assertLess(float(np.mean((p[:20,:3]-p[20:,:3])**2)),1e-2)
        self.assertLess(float(np.mean((p[:20,3:]+p[20:,3:])**2)),1e-2)
