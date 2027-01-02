from dataclasses import replace
import unittest
import numpy as np
from experiments.u11.paths import Continuous, PATHS, trial
from experiments.u11.mixtures import data, TRAIN, AUDIT, CUT, trial as mix
from hkb import Source, interrogate_stream, investigate_series
from hkb.separation import separate, START
from hkb.stream import _test, plan
from hkb.witness import Unresolved


class SingleTrajectory(unittest.TestCase):
    def test_schedule(self):
        pulses = plan(11300, PATHS)
        self.assertEqual(len(pulses), 48)
        self.assertEqual([k for q in pulses for k in q.ticks], list(range(384)))
        self.assertTrue(all(a.sign == -b.sign for a, b in zip(pulses[::2], pulses[1::2])))
        self.assertNotEqual(pulses, plan(11301, PATHS))

    def test_extreme_and_tied_nulls(self):
        cs = np.column_stack((np.ones(12), np.zeros(12)))
        mean, p = _test(cs)
        np.testing.assert_equal(mean, [1., 0.])
        np.testing.assert_equal(p, [2/4096, 1.])

    def test_twins(self):
        a, b = [trial(11301, k) for k in ("object", "pickup")]
        self.assertEqual(a["primary"], b["primary"])
        self.assertEqual((a["single"], b["single"]), ("unattributed", "unattributed"))
        self.assertEqual((a["status"], b["status"]), ("object", "pickup"))

    def test_null_and_cancellation(self):
        a, b = [trial(11300, k) for k in ("drift", "cancel")]
        self.assertEqual(a["primary"], b["primary"])
        self.assertFalse(a["detected"] or b["detected"])
        self.assertEqual((a["status"], b["status"]), ("below_margin", "both"))

    def test_declared_overlap_before_measurement(self):
        paths = (PATHS[0], Source("copy", ("main",)), PATHS[2])
        result = interrogate_stream(paths, lambda _: self.fail("read"), seed=37)
        self.assertEqual(result.status, "dependent_paths")
        self.assertIsNone(result.estimate)

    def test_wrong_ticks_and_width(self):
        for fault in ("time", "channel", "nan", "wrong"):
            w = Continuous(11305, "both")

            def bad(q):
                r = w.read(q)
                return {"time": replace(r, ticks=r.ticks[::-1]),
                        "channel": replace(r, values=r.values[:, :2]),
                        "nan": replace(r, values=r.values*np.nan),
                        "wrong": replace(r, request=replace(q, sign=-q.sign))}[fault]
            with self.assertRaises(ValueError):
                interrogate_stream(PATHS, bad, seed=11305)

    def test_controls(self):
        for case, reason in (("broken", "inconsistent_paths"), ("tail", "carryover"),
                             ("lead", "anticipation"), ("change", "unstable"),
                             ("small", "weak_or_uncertain")):
            r = trial(11302, case)
            self.assertEqual(r["status"], reason)
            self.assertIsNone(r["estimate"])

    def test_hidden_shared_failure_is_a_real_counterexample(self):
        r = trial(11303, "shared_fault")
        twin = trial(11303, "object")
        self.assertTrue(r["wrong"])
        self.assertEqual(r["record"], twin["record"])


class ProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, _, _ = data(11404, "three")
        cls.d = investigate_series(cls.x[:CUT], cls.y[:CUT], train=TRAIN, audit=AUDIT)

    def test_distinct_lag_profiles(self):
        for k in ("two", "three", "second_lag"):
            r = mix(11401, k)["results"]
            self.assertTrue(r["joint"]["exact"])
            if k == "second_lag":
                self.assertEqual(r["lag1"]["status"], "unseparated_profiles")

    def test_prefix_independent_of_future(self):
        history = self.x[CUT-START:].copy()
        pred = self.d.predict(history)
        history[START+50:] += 1.
        np.testing.assert_allclose(self.d.predict(history)[:51], pred[:51], atol=1e-12)

    def test_two_audits_cannot_teach(self):
        y = self.y[:CUT].copy()
        y[-AUDIT:] *= -1
        failed = investigate_series(self.x[:CUT], y, train=TRAIN, audit=AUDIT)
        self.assertEqual(failed.status, "audit_failed")
        self.assertEqual(failed.candidate, self.d.candidate)
        with self.assertRaises(Unresolved):
            failed.predict(self.x[CUT:])

    def test_axis_selection_does_not_read_target(self):
        other = investigate_series(self.x[:CUT], self.y[:CUT][::-1], train=TRAIN, audit=AUDIT)
        self.assertEqual(other.directions, self.d.directions)
        self.assertEqual(other.status, "poor_fit")

    def test_ambiguity_and_rank(self):
        for k, why in (("four", "unsupported_rank"), ("shift", "audit_failed"),
                       ("future", "poor_fit"), ("identical", "unseparated_profiles")):
            self.assertEqual(mix(11402, k)["results"]["joint"]["status"], why)
        with self.assertRaises(Unresolved):
            separate(np.zeros((256, 6)))

    def test_reject_lookahead_and_bad_frame(self):
        with self.assertRaises(ValueError):
            investigate_series(self.x, self.y, train=TRAIN, audit=AUDIT)
        with self.assertRaises(ValueError):
            self.d.predict(self.x[:8, :-1])
        with self.assertRaises(ValueError):
            self.d.predict(self.x[:START])
        with self.assertRaises(ValueError):
            self.d.predict(self.x[:15]*np.nan)
        with self.assertRaises(ValueError):
            replace(self.d.candidate, terms=((0, 1),)*3).predict(self.x[:16])

    def test_scaling(self):
        alt = separate(self.x[:TRAIN]*3.7)
        np.testing.assert_allclose(alt.project(self.x[CUT:]*3.7),
                                   self.d.directions.project(self.x[CUT:]), atol=1e-10)
