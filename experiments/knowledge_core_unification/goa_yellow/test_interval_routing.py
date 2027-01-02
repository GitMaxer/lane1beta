"""Tests for empirical interval policy and phase-2 direct/transfer controls."""
import unittest

try:
    from .adaptive_routing import Feedback, Mode, Observation, Offer, Signals, WorkLedger, WorkReceipt
    from .interval_routing import IntervalRouter
    from .benchmark_routing_phase2 import cohort, indexed, oracle_dfs, run_operator, run_phase2, HELD, HELD_FAMILIES
    from .benchmark_routing import OFFERS, score
except ImportError:
    from adaptive_routing import Feedback, Mode, Observation, Offer, Signals, WorkLedger, WorkReceipt
    from interval_routing import IntervalRouter
    from benchmark_routing_phase2 import cohort, indexed, oracle_dfs, run_operator, run_phase2, HELD, HELD_FAMILIES
    from benchmark_routing import OFFERS, score


def observation(current=None, remaining=32):
    return Observation(Signals(1., .2, .5, 1., 0., 0., 0., 0.), current, 32, remaining)


def rows(prefix, mode, *, predecessor=None, gain=.8, work=4, groups=3):
    return [
        Feedback(f"{prefix}-{g}", observation(predecessor), Offer(mode, 16), 0., gain,
                 WorkReceipt(mode, 16, work, True), "unit-test-independent-score")
        for g in range(groups) for _ in range(4)
    ]


class IntervalTests(unittest.TestCase):
    def test_group_support_and_leakage(self):
        fit = rows("fit", Mode.FAST)
        with self.assertRaises(ValueError):
            IntervalRouter.fit(fit, fit)
        c = rows("cal", Mode.FAST, groups=2)
        r = IntervalRouter.fit(fit, c)
        self.assertIsNone(r.estimate(observation(), Offer(Mode.FAST, 16)))

    def test_root_action_required_and_no_duplicate_offers(self):
        r = IntervalRouter.fit([], [])
        d = r.choose(observation(), [Offer(Mode.FAST, 4)], fallback=None, robust=True)
        self.assertEqual(d.mode, Mode.FAST)
        self.assertEqual(d.reason, "unsupported_fixed_fallback")
        with self.assertRaises(ValueError):
            r.choose(observation(Mode.FAST), [Offer(Mode.FAST, 4)] * 2, fallback=None, robust=True)
        with self.assertRaises(ValueError):
            r.choose(observation(Mode.FAST), [Offer(Mode.DEEP, 4)], fallback=Mode.FAST, robust=True)
        self.assertIsNone(r.choose(observation(Mode.FAST, 0), [Offer(Mode.DEEP, 4)], fallback=None, robust=True).mode)

    def test_expected_vs_robust_gain(self):
        fit = rows("fit", Mode.LOCAL, gain=.9, work=2) + rows("fit", Mode.DEEP, gain=.5, work=12)
        cal = rows("cal", Mode.LOCAL, gain=.9, work=2) + rows("cal", Mode.DEEP, gain=.5, work=12)
        r = IntervalRouter.fit(fit, cal)
        offers = [Offer(Mode.LOCAL, 16), Offer(Mode.DEEP, 16)]
        expected = r.choose(observation(), offers, fallback=Mode.DEEP, robust=False)
        robust = r.choose(observation(), offers, fallback=Mode.DEEP, robust=True)
        self.assertEqual(expected.mode, Mode.LOCAL)
        self.assertEqual(robust.mode, Mode.LOCAL)
        self.assertEqual(robust.reason, "empirical_lower_utility_dominates")
        for v in expected.alternatives:
            self.assertLessEqual(v.gain_lower, v.gain)
            self.assertLessEqual(v.gain, v.gain_upper)
            self.assertLessEqual(v.work_lower, v.work)
            self.assertLessEqual(v.work, v.work_upper)
            self.assertLessEqual(v.utility_lower, v.utility)
            self.assertLessEqual(v.utility, v.utility_upper)

    def test_calibration_overlap_holds_static(self):
        fit = rows("fit", Mode.LOCAL, gain=.9, work=2) + rows("fit", Mode.DEEP, gain=.5, work=12)
        cal = rows("cal", Mode.LOCAL, gain=.1, work=12) + rows("cal", Mode.DEEP, gain=.9, work=2)
        r = IntervalRouter.fit(fit, cal)
        d = r.choose(observation(), [Offer(Mode.LOCAL, 16), Offer(Mode.DEEP, 16)], fallback=Mode.DEEP, robust=True)
        self.assertEqual(d.mode, Mode.DEEP)

    def test_robust_stop_only_supported_all_upper(self):
        fit = rows("fit", Mode.DEEP, predecessor=Mode.FAST, gain=0., work=16)
        cal = rows("cal", Mode.DEEP, predecessor=Mode.FAST, gain=0., work=16)
        r = IntervalRouter.fit(fit, cal)
        d = r.choose(observation(Mode.FAST), [Offer(Mode.DEEP, 16)], fallback=Mode.DEEP, robust=True)
        self.assertIsNone(d.mode)
        self.assertEqual(d.reason, "all_empirical_upper_utilities_nonpositive")
        d = r.choose(observation(Mode.FAST), [Offer(Mode.LOCAL, 16), Offer(Mode.DEEP, 16)], fallback=Mode.LOCAL, robust=True)
        self.assertEqual(d.mode, Mode.LOCAL)


class Phase2GraphTests(unittest.TestCase):
    def test_direct_flood_by_one_exact_key_all_modes(self):
        for f in cohort(HELD, HELD_FAMILIES):
            if f.family != "direct_flood":
                continue
            gold = oracle_dfs(f)
            ix = indexed(f.facts)
            for mode in Mode:
                ledger = WorkLedger(1)
                result = ledger.execute(OFFERS[mode], lambda quota: run_operator(ix, f.query, mode, quota)).value
                self.assertEqual(score(result, gold), 1.)
                self.assertEqual(ledger.used, 1)

    def test_all_novel_operators_safe_under_caps(self):
        for f in cohort(HELD, HELD_FAMILIES):
            gold, ix = oracle_dfs(f), indexed(f.facts)
            for mode in Mode:
                for cap in (1, 12, 24, 48, 96, 160):
                    ledger = WorkLedger(cap)
                    r = ledger.execute(OFFERS[mode], lambda quota: run_operator(ix, f.query, mode, quota)).value
                    self.assertLessEqual(ledger.used, cap)
                    if r.terminal:
                        self.assertEqual(score(r, gold), 1.)

    def test_all_candidates_vetoed_and_held_not_used_to_repair(self):
        r = run_phase2()
        self.assertTrue(all(not a["admitted"] for a in r["gate"].values()))
        self.assertEqual(r["selected_policy"], "depth_cascade")
        self.assertEqual(r["held_diagnostic"]["fit_single"]["correct"], 71)
        self.assertEqual(r["held_diagnostic"]["direct_deep"]["work"], 3373)
        self.assertEqual(r["held_diagnostic"][r["selected_policy"]]["correct"], 67)
        for report in r["held_diagnostic"].values():
            self.assertEqual(report["direct_queries"], 16)
            self.assertEqual(report["direct_work"], 16)
            self.assertEqual(report["unsafe"], 0)
            self.assertEqual(report["cap_violations"], 0)


if __name__ == "__main__":
    unittest.main()
