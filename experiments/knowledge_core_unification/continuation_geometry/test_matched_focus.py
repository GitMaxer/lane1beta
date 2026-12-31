"""Arithmetic only. No native speech conclusions from these controls."""
import unittest

import numpy as np

from matched_focus import paired_focus
from tools.probes.frontier_continuation import focus


class TestPairedFocus(unittest.TestCase):
    def test_matched_tangents(self):
        rng = np.random.default_rng(336)
        for k in range(256):
            x, q = rng.normal(size=(2, 64)).astype(np.float32)
            x *= 1 + k % 5
            m = x.astype(float)
            u = m / np.linalg.norm(m)
            t = q - (q @ u)*u
            for angle in (None, .125):
                pair = paired_focus(x, q, 1, angle=angle)
                self.assertEqual(pair.status, "paired")
                self.assertAlmostEqual(pair.sham @ t, 0., places=9)
                self.assertGreater(pair.aligned @ t, 0.)
                for y in (pair.aligned, pair.sham):
                    self.assertAlmostEqual(np.linalg.norm(y), np.linalg.norm(m), places=9)
                    self.assertAlmostEqual((y @ u)/np.linalg.norm(m), np.cos(pair.radians), places=9)
                if angle is None:
                    np.testing.assert_allclose(pair.aligned, focus("focus", 1, x, q), atol=1e-11)
                else:
                    self.assertEqual(pair.radians, angle)

    def test_shared_skip(self):
        a = np.eye(64)[0]
        for x, q in ((a, a), (a, -a), (0*a, a), (a, a*0)):
            p = paired_focus(x, q, 1)
            self.assertNotEqual(p.status, "paired")
            np.testing.assert_equal(p.aligned, x)
            np.testing.assert_equal(p.sham, x)
        for pos in (0, 2, 50):
            self.assertEqual(paired_focus(a, None, pos).status, "inactive")

    def test_negative_axial_and_invalid(self):
        a, b = np.eye(64)[:2]
        p = paired_focus(a, -2*a+b, 1)
        self.assertGreater(p.radians, np.pi/2)
        np.testing.assert_allclose(p.aligned, focus("focus", 1, a, -2*a+b), atol=1e-12)
        for bad in (a[:-1], np.ones(64, dtype=int), np.full(64, np.nan)):
            with self.assertRaises(ValueError):
                paired_focus(a, bad, 1)
        for value in (False, -1, 0.1):
            with self.assertRaises(ValueError):
                paired_focus(a, b, value)
