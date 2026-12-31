import unittest
import numpy as np
from .role_phase_carrier import carrier,event_burst_features
class TestRolePhase(unittest.TestCase):
    def test_equal_norm_and_controls(self):
        e=np.array([1.,0.]);i=np.array([0.,1.])
        for t in range(8):
            a=carrier(e,i,'phase',t);b=carrier(e,i,'reverse',t)
            self.assertAlmostEqual(np.linalg.norm(a),1.);self.assertAlmostEqual(np.linalg.norm(b),1.);self.assertAlmostEqual(a[0],b[0]);self.assertAlmostEqual(a[1],-b[1])
        np.testing.assert_array_equal(carrier(e,i,'static',2),carrier(e,i,'phase',0))
    def test_bursts_are_real_spikes(self):
        p=np.zeros((2,2));p[-1,1]=1;s=np.zeros((9,2));s[[0,1,6],0]=1;s[[0,4],1]=1
        e,b,ec,bc,bf=event_burst_features(p,s)
        np.testing.assert_array_equal(ec,[2,1]);np.testing.assert_array_equal(bc,[1,0]);np.testing.assert_array_equal(bf,[.5,0.])
