"""One loop without simulator or target access inside the decision rule."""
import unittest
from unittest.mock import patch
from hkb import build_theory
from hkb.witness import Unresolved
from experiments.u16.joint import freeze
from experiments.u16.novelty import Shuffled
from experiments.u16.worlds import World


class JointTests(unittest.TestCase):
    def setUp(self):
        self.world = World(16613, "sum", .0003)
        self.meter = Shuffled(self.world, 16613)
        axis, self.labels = self.world.opening()
        self.samples = self.meter._samples(axis.rows, "axis")
        self.requested = []

    def measure(self, point, number):
        self.requested.append(point)
        return self.meter._samples([point], "probe"+str(number))

    def test_limit_and_holdout(self):
        result = build_theory(self.samples, self.meter.target, self.labels,
                              [self.world.plan.menu], self.measure)
        self.assertEqual(len(self.requested), 1)
        self.assertEqual(result.status, "ambiguous")
        with self.assertRaises(Unresolved):
            result.audit(None, None)

    def test_exhaustion(self):
        result = build_theory(self.samples, self.meter.target, self.labels,
                              [[(5, 5)]]*2, self.measure)
        self.assertEqual(result.status, "empty_menu")
        self.assertEqual(self.requested, [(5, 5)])

    def test_target_excluded(self):
        with self.assertRaises(ValueError):
            build_theory(self.samples, next(iter(self.samples)), self.labels,
                         [self.world.plan.menu], self.measure)
        self.assertFalse(self.requested)

    def test_no_hidden_labels_during_selection(self):
        with patch.object(World, "reveal", side_effect=AssertionError):
            row = freeze(16613, "sum")
        self.assertEqual(row["runs"]["blind"]["status"], "issued")
        self.assertEqual(len(row["runs"]["blind"]["predictions"]), 32)

    def test_delayed_refutation(self):
        row = freeze(16401, "12")
        self.assertFalse(row["runs"]["previous"]["predictions"])
        self.assertTrue(row["runs"]["blind"]["revised_at"])
        self.assertLess(row["runs"]["blind"]["revised_at"], 4)
        self.assertEqual(len(set(map(tuple, row["runs"]["blind"]["probes"]))), 4)

    def test_independent_inputs(self):
        result = build_theory(self.samples, self.meter.target, self.labels,
                              [self.world.plan.menu]*3, self.measure)
        self.assertEqual(result.status, "ready")
        self.assertEqual(len(set(self.requested)), 3)
        panels = [(self.meter._samples(b.rows, stage), b.target)
                  for b, stage in zip(self.world.audits(), ("A", "B"))]
        self.assertTrue(result.audit(*panels).passed)
        with self.assertRaises(ValueError):
            result.audit(panels[0], panels[0])


class SealedTests(unittest.TestCase):
    def test_simultaneous_sign_change_can_hide_failed_forecast(self):
        from experiments.u16.score import evaluate
        prior = dict(status="issued", predictions=[.4, -.4], probes=[])
        result = evaluate(prior, (-.4, .4))
        self.assertTrue(result["hit"])
        self.assertFalse(result["success"])

    def test_refusal_retains_error_and_zero_credit(self):
        from experiments.u16.score import evaluate
        decision = dict(status="ambiguous", predictions=[], probes=[])
        result = evaluate(decision, (.2, .2))
        self.assertAlmostEqual(result["rms"], .2)
        self.assertFalse(result["success"])
        with self.assertRaises(ValueError):
            evaluate(dict(decision, status="issued"), (.2, .2))
