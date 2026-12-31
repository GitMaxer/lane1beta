import unittest
import numpy as np
from .local_dendritic_intervention import interaction
class TestAmplitude(unittest.TestCase):
    def test_fixed_prefix_bounded_rich_and_sign(self):
        c=np.arange(64,dtype=float);z=np.ones(256);base=interaction(c,z)
        low=interaction(c,z,field_scale=32.);hi=interaction(c,100*z,field_scale=32.);neg=interaction(c,-z,field_scale=32.)
        np.testing.assert_array_equal(low[:64],base[:64]);np.testing.assert_allclose(low[64:],base[64:]*.5);np.testing.assert_allclose(hi,base);np.testing.assert_allclose(neg[64:],-low[64:])
        self.assertAlmostEqual(np.linalg.norm(low[64:]),.375)
        with self.assertRaises(ValueError):interaction(c,z,field_scale=0.)
