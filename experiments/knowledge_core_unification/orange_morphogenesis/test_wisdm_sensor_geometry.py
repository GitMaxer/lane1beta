import unittest,numpy as np
from .wisdm_sensor_geometry import signature,aligned_windows,DT,N
class TestWisdmGeometry(unittest.TestCase):
    def test_phase_and_alignment(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(N,6))
        np.testing.assert_allclose(signature(x),signature(np.roll(x,47,axis=0)),atol=1e-13)
        t=np.arange(3600,dtype=np.int64)*DT+10**12
        z=np.c_[np.sin(np.arange(3600)/10),np.zeros((3600,2))]
        windows=aligned_windows((t,z),(t+DT//3,z))
        self.assertEqual(len(windows),2);self.assertEqual(windows[0][1].shape,(N,6))
        self.assertGreater(windows[1][0]-windows[0][0],N*DT)
