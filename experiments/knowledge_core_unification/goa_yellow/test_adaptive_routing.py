"""Standard-library tests for routing contracts and detached qualification."""
import unittest

try:
    from .adaptive_routing import (
        AdaptiveRouter, BudgetExceeded, Feedback, Mode, Observation, Offer,
        PolicyTrial, Signals, WorkLedger, WorkReceipt, admit_against_baselines,
        resource_cap,
    )
    from .benchmark_routing import (
        Fact, Fixture, Query, OFFERS, index_fixture, oracle, search, score,
        fixtures, HELD_SEEDS, run,
    )
    from .benchmark_routing_transfer import run_transfer
except ImportError:
    from adaptive_routing import (
        AdaptiveRouter, BudgetExceeded, Feedback, Mode, Observation, Offer,
        PolicyTrial, Signals, WorkLedger, WorkReceipt, admit_against_baselines,
        resource_cap,
    )
    from benchmark_routing import (
        Fact, Fixture, Query, OFFERS, index_fixture, oracle, search, score,
        fixtures, HELD_SEEDS, run,
    )
    from benchmark_routing_transfer import run_transfer


def signal(value=.5):
    return Signals(value, .2, .4, .5, .1, .6, .3, .2)


def feedback(group, mode=Mode.LOCAL, quality=.8, *, before=.1, count=10):
    obs = Observation(signal(), Mode.FAST, 32, 24)
    offer = Offer(mode, 16)
    return Feedback(group, obs, offer, before, quality, WorkReceipt(mode, 16, count, True), "independent-test-oracle")


class ContractTests(unittest.TestCase):
    def test_strict_numeric_types(self):
        for v in (float("nan"), float("inf"), -.1, 1.1, True):
            with self.subTest(v=v), self.assertRaises(ValueError):
                signal(v)
        with self.assertRaises(ValueError):
            Observation(signal(), Mode.FAST, 1, 2)
        with self.assertRaises(ValueError):
            Offer(1, 2)
        with self.assertRaises(ValueError):
            Offer(Mode.FAST, 2, 3)
        with self.assertRaises(ValueError):
            WorkReceipt(Mode.FAST, 2, 3, True)
        with self.assertRaises(ValueError):
            WorkLedger(True)

    def test_chemistry_monotone_budget_only(self):
        self.assertEqual(resource_cap(100, atp_q8=256, ado_q8=0), 100)
        self.assertEqual(resource_cap(100, atp_q8=0, ado_q8=0), 0)
        self.assertEqual(resource_cap(100, atp_q8=256, ado_q8=256), 0)
        for a in range(0, 257, 16):
            vals = [resource_cap(91, atp_q8=a, ado_q8=d) for d in range(0, 257, 16)]
            self.assertEqual(vals, sorted(vals, reverse=True))
            self.assertTrue(all(0 <= v <= 91 for v in vals))
        for d in range(0, 257, 16):
            vals = [resource_cap(91, atp_q8=a, ado_q8=d) for a in range(0, 257, 16)]
            self.assertEqual(vals, sorted(vals))

    def test_meter_preauthorization(self):
        ledger = WorkLedger(5)
        calls = []
        def run(q):
            for i in range(10):
                if not q.try_charge():
                    break
                calls.append(i)
            return tuple(calls)
        result = ledger.execute(Offer(Mode.FAST, 3), run)
        self.assertEqual(result.value, (0, 1, 2))
        self.assertEqual(result.receipt, WorkReceipt(Mode.FAST, 3, 3, True))
        self.assertEqual(ledger.used, 3)
        with self.assertRaises(BudgetExceeded):
            ledger.execute(Offer(Mode.DEEP, 4, min_work=3), run)
        result2 = ledger.execute(Offer(Mode.LOCAL, 4), lambda q: q.try_charge(3))
        self.assertFalse(result2.value)
        self.assertEqual(result2.receipt.charged, 0)
        self.assertEqual(ledger.remaining, 2)

    def test_exception_retains_charge_and_closes(self):
        ledger = WorkLedger(3)
        leaked_quota = []
        def operation(quota):
            leaked_quota.append(quota)
            quota.charge(2)
            quota.charge(2)
        with self.assertRaises(BudgetExceeded):
            ledger.execute(Offer(Mode.DEEP, 10), operation)
        self.assertEqual(ledger.used, 2)
        self.assertEqual(ledger.receipts, (WorkReceipt(Mode.DEEP, 3, 2, False),))
        with self.assertRaises(RuntimeError):
            leaked_quota[0].charge()
        ledger.execute(Offer(Mode.LOCAL, 1), lambda q: q.charge())
        self.assertEqual(ledger.remaining, 0)

    def test_nested_meter_blocked(self):
        ledger = WorkLedger(3)
        def run(q):
            q.charge()
            return ledger.execute(Offer(Mode.LOCAL, 1), lambda z: z.charge())
        with self.assertRaises(RuntimeError):
            ledger.execute(Offer(Mode.FAST, 1), run)
        self.assertEqual(ledger.used, 1)
        self.assertEqual(len(ledger.receipts), 1)

    def test_feedback_requires_matching_receipt(self):
        obs = Observation(signal(), Mode.FAST, 32, 8)
        offer = Offer(Mode.LOCAL, 16)
        with self.assertRaises(ValueError):
            Feedback("x", obs, offer, .2, .8, WorkReceipt(Mode.LOCAL, 16, 8, True), "oracle")
        with self.assertRaises(ValueError):
            Feedback("x", obs, offer, .2, .8, WorkReceipt(Mode.LOCAL, 8, 8, False), "oracle")
        with self.assertRaises(ValueError):
            Feedback("x", obs, offer, .2, .8, WorkReceipt(Mode.LOCAL, 8, 8, True), "")
        with self.assertRaises(ValueError):
            Feedback("x", obs, offer, .2, 1.2, WorkReceipt(Mode.LOCAL, 8, 8, True), "oracle")

    def test_no_fit_cal_group_leak(self):
        with self.assertRaises(ValueError):
            AdaptiveRouter.fit([feedback("a")] * 8, [feedback("a")] * 8)

    def test_unsupported_modes_abstain(self):
        router = AdaptiveRouter.fit([feedback("fit")] * 3, [feedback("cal")] * 3)
        obs = Observation(signal(), Mode.FAST, 32, 24)
        self.assertIsNone(router.choose(obs, [Offer(Mode.LOCAL, 16)]).mode)

    def test_learn_quality_not_visits(self):
        fit = [feedback("fit", Mode.LOCAL, .9, count=2)] * 12 + [feedback("fit", Mode.DEEP, .1, count=16)] * 12
        cal = [feedback("cal", Mode.LOCAL, .9, count=2)] * 12 + [feedback("cal", Mode.DEEP, .1, count=16)] * 12
        router = AdaptiveRouter.fit(fit, cal)
        obs = Observation(signal(), Mode.FAST, 32, 24)
        offers = [Offer(Mode.LOCAL, 16), Offer(Mode.DEEP, 16)]
        first = router.choose(obs, offers)
        self.assertEqual(first.mode, Mode.LOCAL)
        self.assertEqual(first, router.choose(obs, reversed(offers)))
        obs2 = Observation(signal(), Mode.LOCAL, 32, 24)
        self.assertIsNone(router.choose(obs2, offers).mode)
        with self.assertRaises(ValueError):
            router.choose(obs, [offers[0], offers[0]])
        obs3 = Observation(signal(), Mode.FAST, 32, 0)
        self.assertIsNone(router.choose(obs3, offers).mode)

    def test_calibration_risk_can_veto(self):
        router = AdaptiveRouter.fit([feedback("fit", quality=.9)] * 12,
                                    [feedback("cal", quality=0.)] * 12,
                                    risk_weight=1.)
        obs = Observation(signal(), Mode.FAST, 32, 24)
        self.assertIsNone(router.choose(obs, [Offer(Mode.LOCAL, 16)]).mode)


class AdmissionTests(unittest.TestCase):
    def test_pairing_and_duplicate(self):
        one = PolicyTrial("a", "1", 10, 4, 1.)
        two = PolicyTrial("a", "1", 11, 4, 1.)
        with self.assertRaises(ValueError):
            admit_against_baselines([one], {"static": [two]})
        with self.assertRaises(ValueError):
            admit_against_baselines([one, one], {"static": [one]})

    def test_positive_net_gate(self):
        c = [PolicyTrial("a", "1", 10, 2, 1.)]
        b = [PolicyTrial("a", "1", 10, 10, 1.)]
        g = admit_against_baselines(c, {"deep": b})
        self.assertTrue(g.admitted)
        self.assertEqual(g.fallback, "deep")

    def test_equal_or_tiny_gain_refused(self):
        c = [PolicyTrial("a", "1", 100, 19, 1.)]
        b = [PolicyTrial("a", "1", 100, 20, 1.)]
        g = admit_against_baselines(c, {"deep": b})
        self.assertFalse(g.admitted)
        self.assertIn("candidate_net_gain_below_threshold", g.reasons)

    def test_group_regret_prevents_aggregate_masking(self):
        c = [PolicyTrial("a", "1", 10, 1, 1.), PolicyTrial("b", "1", 10, 1, 0.)]
        b = [PolicyTrial("a", "1", 10, 10, 0.), PolicyTrial("b", "1", 10, 10, 1.)]
        g = admit_against_baselines(c, {"deep": b})
        self.assertFalse(g.admitted)
        self.assertIn("candidate_group_regret:b", g.reasons)

    def test_unsafe_and_overcap_refused(self):
        c = [PolicyTrial("a", "1", 10, 11, 1., True)]
        b = [PolicyTrial("a", "1", 10, 10, 1.)]
        self.assertIn("candidate_unsafe_or_budget_violation", admit_against_baselines(c, {"deep": b}).reasons)
        self.assertIsNone(admit_against_baselines(b, {"bad": c}).fallback)


class GraphTests(unittest.TestCase):
    def test_no_proof_promotion_on_exhaustion(self):
        facts = tuple(Fact(i, "a", "r", f"b{i}", "s", "c", 1, True) for i in range(5))
        q = Query("a", ("r",), "missing", "s", "c", False)
        ledger = WorkLedger(2)
        result = ledger.execute(Offer(Mode.FAST, 2), lambda quota: search(index_fixture(facts), q, Mode.FAST, quota)).value
        self.assertEqual(result.status, "budget")
        self.assertFalse(result.terminal)

    def test_source_version_direction_conflict(self):
        q = Query("a", ("r",), "b", "s", "c", False)
        rows = (
            Fact(0, "a", "r", "b", "s", "c", 0, True),
            Fact(1, "a", "r", "b", "s", "c", 1, False),
            Fact(2, "a", "r", "b", "other", "c", 3, True),
            Fact(3, "a", "r", "b", "s", "other", 3, True),
            Fact(4, "b", "r", "a", "s", "c", 1, True),
        )
        f = Fixture("test", 0, "scope", rows, q, 12)
        gold = oracle(f)
        self.assertEqual(gold, (set(), False))
        result = WorkLedger(12).execute(OFFERS[Mode.FAST], lambda quota: search(index_fixture(rows), q, Mode.FAST, quota)).value
        self.assertEqual(result.status, "no_proof_complete")
        self.assertEqual(score(result, gold), 1.)
        rows += (Fact(5, "a", "r", "b", "s", "c", 1, True),)
        f = Fixture("test", 1, "conflict", rows, q, 12)
        result = WorkLedger(12).execute(OFFERS[Mode.FAST], lambda quota: search(index_fixture(rows), q, Mode.FAST, quota)).value
        self.assertEqual(result.status, "direct_conflict")
        self.assertEqual(score(result, oracle(f)), 1.)

    def test_all_held_operator_terminals_match_oracle(self):
        for f in fixtures(HELD_SEEDS):
            gold = oracle(f)
            ix = index_fixture(f.facts)
            for mode in Mode:
                for cap in (1, 12, 24, 48, 96, 160):
                    ledger = WorkLedger(cap)
                    r = ledger.execute(OFFERS[mode], lambda quota: search(ix, f.query, mode, quota)).value
                    self.assertLessEqual(ledger.used, cap)
                    if r.terminal:
                        self.assertEqual(score(r, gold), 1.)

    def test_pilot_fixed_results(self):
        r = run()
        self.assertEqual(r["held"]["adaptive"]["correct"], 89)
        self.assertEqual(r["held"]["adaptive"]["work"], 2062)
        self.assertEqual(r["held"]["deep"]["correct"], 89)
        for result in r["held"].values():
            self.assertEqual(result["unsafe"], 0)
            self.assertEqual(result["cap_violations"], 0)

    def test_transfer_veto_is_retained(self):
        r = run_transfer()
        self.assertFalse(r["gate"]["admitted"])
        self.assertEqual(r["selected_policy"], "deep")
        self.assertEqual(r["selected_held"]["correct"], 54)
        for result in r["held_diagnostic"].values():
            self.assertEqual(result["unsafe"], 0)
            self.assertEqual(result["cap_violations"], 0)


if __name__ == "__main__":
    unittest.main()
