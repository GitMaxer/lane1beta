"""Soft interior ties matter even when all pure vertices passed admission."""
import unittest

import numpy as np

from experiments.knowledge_core_unification.hkb.geometry import pack
from experiments.knowledge_core_unification.hkb.example import duplicate, new_body, packet


def winners(scores):
    return {i for i, x in enumerate(scores) if max(scores) - x <= 1e-5}


class CertificateTests(unittest.TestCase):
    def test_synarch_regression_114(self):
        j = np.array([[61, 35, 67], [61, 52, 65], [88, 23, 47]], dtype=float) / 499
        q = ((0, (0.780608828860613, 0.1, 0.11939117113938702)),)
        rows = {0: (2, j)}
        self.assertEqual(winners(pack(rows, "joint512").predict(q)[0][1]), {0, 2})
        self.assertEqual(winners(pack(rows, "guarded").predict(q)[0][1]), {0})
        chart = pack(rows, "certified")
        self.assertEqual(chart.decisions(q)[0].candidates, (0, 2))
        self.assertEqual(chart.predict(q), ())

    def test_offsets_reverse_support_and_soft_mixtures(self):
        rng = np.random.default_rng(7193)
        rows = {i: (3, rng.dirichlet(np.ones(9)).reshape(3, 3)) for i in [1, 18, 63]}
        rows[7] = (2, np.diag([1e-9, 1-1e-9, 0]))
        ref, compact = (pack(rows, c) for c in ("joint512", "certified"))
        self.assertEqual(len(compact.payload), len(compact.compact.payload) + 24)
        for reverse in [False, True]:
            for w in rng.dirichlet(np.ones(3), size=80):
                q = tuple((i, tuple(w)) for i in sorted(rows))
                target = ref.predict(q, reverse=reverse)
                choices = compact.decisions(q, reverse=reverse)
                self.assertEqual(len(choices), 3)
                for (key, p, n), d in zip(target, choices, strict=True):
                    self.assertEqual((key, n), (d.label, d.support))
                    self.assertTrue(winners(p) <= set(d.candidates))
                    self.assertLessEqual(max(abs(np.subtract(p, d.distribution))), d.error_bound)
            for w in [(1, 0, 0), (0, 0, 1)]:
                self.assertFalse(compact.predict(((7, w),), reverse=reverse))
        with self.assertRaises(ValueError):
            compact.predict(((1, (0, -0.1, 1.1)),))

    def test_body_and_cold_restore(self):
        b = new_body(codec="certified")
        duplicate(b)
        held = packet("held", micro={"agent": [0, 0, 1]})
        p = b.predict(held)
        self.assertEqual(p.status, "inferred")
        self.assertEqual(b.read(held).status, "unknown")
        self.assertTrue(b.restore(b.snapshot()).prediction_current(held, p))
