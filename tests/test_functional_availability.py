import unittest
import numpy as np
from ziwago.scco.functional_availability import evidence,fit,calibrate_threshold,admit

class AvailabilityTests(unittest.TestCase):
    def test_silence_not_similarity(self):
        f=np.zeros((4,3),np.uint8);a=np.zeros((3,3),np.uint8)
        v=evidence([.6,.4],[.4],f,a,np.stack([a,a]));self.assertEqual(v[3],1);self.assertEqual(v[2],0)
    def test_identity(self):
        f=np.eye(3,dtype=np.uint8);v=evidence([.8,.2],[.5],f,f,f[None]);self.assertEqual(v[3],0);self.assertAlmostEqual(v[4],1/3)
    def test_fit_no_outcomes_at_inference(self):
        x=np.tile([.9,.5,.5,.1,.4],(20,1));x[10:,3]=.9;y=np.r_[np.ones(10),np.zeros(10)];m=fit(x,y);p=m.confidence(x);self.assertGreater(p[0],p[-1]);self.assertFalse(m.weights.flags.writeable);self.assertEqual(m.payload_bytes,88+40) # 5+5+6 doubles
    def test_phase_and_threshold(self):
        p=np.array([.9,.8,.7,.6]);a=np.array([False,True,True,True]);t=calibrate_threshold(p,a,2/3);self.assertEqual(t,.7);np.testing.assert_array_equal(admit(p,a,t),[False,True,True,False])
    def test_invalid(self):
        with self.assertRaises(ValueError):fit(np.zeros((2,5)),[0,2])
        with self.assertRaises(ValueError):admit([.5],[1],float('nan'))
        with self.assertRaises(ValueError):calibrate_threshold([.5],[False])
