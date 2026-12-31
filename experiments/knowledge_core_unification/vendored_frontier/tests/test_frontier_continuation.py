import unittest

import numpy as np

from tools.probes import frontier_continuation as study
from tools.probes.frontier_episode_panel import schedule


class TestContinuation(unittest.TestCase):
    def test_credit_budget(self):
        for mode in study.CONDITIONS:
            for pos, n in enumerate((18, 18, 9)):
                factors = [study.multiplier(mode, pos, stop=len(t.answer) == pos)
                           for t in schedule(1) if len(t.answer) >= pos]
                self.assertEqual(len(factors), n)
                self.assertEqual(sum(factors), n)
                self.assertEqual(len(set(factors)), 1+int(pos == 1 and mode in ("credit", "combined", "recovery")))
        with self.assertRaises(ValueError):
            study.multiplier("combined", 3, stop=False)

    def test_direction(self):
        x, y = np.eye(64)[:2]
        for mode in study.CONDITIONS:
            self.assertIsNone(study.focus(mode, 0, x, y))
            self.assertIsNone(study.focus(mode, 2, x, y))
            z = study.focus(mode, 1, x*3, y*7)
            if mode in ("reference", "credit"):
                self.assertIsNone(z)
            else:
                self.assertAlmostEqual(np.linalg.norm(z), 3.)
                self.assertGreater(z @ y, 2.9)
                self.assertGreater(z @ x, 0.)
                np.testing.assert_allclose(study.focus(mode, 1, -x, x), x)

    def test_counterfactual(self):
        q, pause = np.eye(64)[[0, 10]]
        for arm in study.ARMS:
            self.assertIsNone(study.phase(arm, 0, q, pause))
        for pos in range(3):
            self.assertIsNone(study.phase("stock", pos, q, pause))
        np.testing.assert_allclose(study.phase("quiet", 1, 2*q, pause), 2*pause)
        np.testing.assert_allclose(study.phase("roll", 1, q, pause), np.eye(64)[1])
        np.testing.assert_allclose(study.phase("bound", 2, q, pause), pause)
        self.assertIsNone(study.phase("hold", 2, q, pause))
        with self.assertRaises(ValueError):
            study.phase("bad", 1, q, pause)

    def test_fixed_panel(self):
        b = {name: tests for name, _, tests in study.blocks()}
        self.assertEqual(study.SIZE, 224)
        self.assertEqual(b["bound"], b["stock"])
        self.assertEqual(b["before"], b["after"])
        known = {t.answer for t in b["before"]}
        for t in b["quiet"]:
            self.assertNotIn(t.answer, known)
            self.assertIn(t, b["bound"])
            self.assertIn(t, b["roll"])
            self.assertIn(t, b["hold"])
        self.assertEqual(len(b["quiet"]), 18)
