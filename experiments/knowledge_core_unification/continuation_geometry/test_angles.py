"""Check the scalar reconstruction against the actual 64-D pair."""
import unittest

import numpy as np

from angles import FIXED, angles
from matched_focus import paired_focus


class TestAngles(unittest.TestCase):
    def test_vector_matches_scalar(self):
        x, t = np.eye(64)[:2]
        for c in (-.99, -.7, -.25, 0., .7, .99999):
            q = c*x + np.sqrt(1-c*c)*t
            full = paired_focus(x, q, 1)
            fixed = paired_focus(x, q, 1, angle=FIXED)
            observed = full.aligned @ q
            turn, _, _, real, sham = angles(c, observed)
            self.assertAlmostEqual(turn, full.radians)
            self.assertAlmostEqual(real, fixed.aligned @ q)
            self.assertAlmostEqual(sham, fixed.sham @ q)

    def test_damaged_and_collinear(self):
        for value in (0., -1., 1., 1.01, np.inf, np.nan):
            with self.assertRaises(ValueError):
                angles(value, .1)
