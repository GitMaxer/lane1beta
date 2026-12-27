import unittest
from dataclasses import replace
from predictive_metabolic import MetabolicProfile, PredictivePolicy, Predictor, zone_profile


def profile(ticks=64, counts=(32, 0), gains=(.9, .2), retention=.7, release=1.):
    return zone_profile(32, 3, ticks, retention, release, counts, gains, (.7, .3))


A = profile()
B = profile(counts=(0, 32), gains=(.2, .9))
P = PredictivePolicy(idle_after=64)


def step(p, ctx=A, onset=None, ns=100_000):
    plan = p.choose(ctx if p.needs_profile() else None, ctx.ticks)
    first = plan.first_probe
    if first is None:
        actual = None
    elif onset is not None:
        actual = max(first, onset)
        if actual > ctx.ticks-3:
            actual = None
    else:
        actual = None
    checks = (0 if first is None else max(0, ctx.ticks-2-first)
              if actual is None else actual-first+1)
    p.observe(plan, actual, checks, ns)
    return plan


class PredictiveTests(unittest.TestCase):
    def test_zone_identity_not_mean_alias(self):
        self.assertNotEqual(A, B)
        self.assertEqual(sum(z[0] for z in A.zones), sum(z[0] for z in B.zones))
        self.assertNotEqual(A, profile(retention=.92))
        self.assertNotEqual(A, profile(release=2.))
        with self.assertRaises(ValueError):
            profile(counts=(33, 0))
        with self.assertRaises(ValueError):
            profile(gains=(float("nan"), .1))

    def test_never_predict_from_missing_sentinels(self):
        p = Predictor(P)
        for _ in range(3):
            self.assertEqual(step(p, onset=25).reason, "sentinel")
        q = step(p, onset=25, ns=80_000)
        self.assertEqual((q.reason, q.first_probe), ("trial_delay", 23))
        self.assertEqual(p.trials, 1)
        self.assertEqual(p.cells[A].lease, 0)
        q = step(p, onset=24, ns=81_000)
        self.assertEqual(q.reason, "trial_delay")
        self.assertEqual(p.cells[A].lease, 3)
        self.assertEqual(len(p.cells[A].sentinels), 3)  # probes not onset samples
        for _ in range(3):
            self.assertEqual(step(p, onset=25, ns=80_000).reason, "lease_delay")
        self.assertEqual(step(p, onset=25).reason, "sentinel")
        self.assertEqual(len(p.cells[A].sentinels), 1)

    def test_right_censor_sleep_bounded_and_cost_verified(self):
        p = Predictor(P)
        for _ in range(3):
            self.assertEqual(step(p).reason, "sentinel")
        self.assertIsNone(step(p, ns=80_000).first_probe)
        self.assertEqual(step(p, ns=80_000).reason, "trial_sleep")
        self.assertEqual(p.cells[A].lease, 3)
        for _ in range(3):
            self.assertEqual(step(p, ns=80_000).reason, "lease_sleep")
        self.assertEqual(step(p, onset=0).reason, "sentinel")

    def test_early_shift_left_censor_veto(self):
        p = Predictor(P)
        for _ in range(3):
            step(p, onset=25)
        self.assertEqual(step(p, onset=1, ns=60_000).reason, "trial_delay")
        self.assertEqual(p.events[-1]["reason"], "left_censored_veto")
        self.assertTrue(p.cells[A].inhibited)
        self.assertEqual(step(p, onset=1).reason, "sentinel")
        self.assertEqual(p.trials, 1)

    def test_measured_cost_veto_even_if_probe_count_reduced(self):
        p = Predictor(P)
        for _ in range(3):
            step(p, onset=25)
        step(p, onset=25, ns=99_000)
        self.assertEqual(p.events[-1]["reason"], "cost_veto")
        self.assertEqual(p.cells[A].lease, 0)
        for _ in range(6):
            self.assertEqual(step(p, onset=25).reason, "sentinel")

    def test_lease_slowdown_reverts(self):
        p = Predictor(P)
        for _ in range(3):
            step(p)
        step(p, ns=80_000)
        step(p, ns=80_000)
        self.assertEqual(step(p, onset=0, ns=160_000).reason, "lease_sleep")
        self.assertEqual(p.events[-1]["reason"], "cost_veto")
        self.assertEqual(step(p, onset=0).reason, "sentinel")
        self.assertEqual(p.trials, 2)

    def test_mixed_and_unstable_onsets_do_not_nominate(self):
        p = Predictor(P)
        for onset in (None, 24, 40, None, 45, 50, 20):
            self.assertEqual(step(p, onset=onset).reason, "sentinel")
        self.assertEqual(p.trials, 0)

    def test_dormancy_uses_always_and_returns(self):
        p = Predictor(replace(P, idle_after=3, idle_epochs=2))
        for _ in range(3):
            self.assertEqual(step(p, onset=0).reason, "sentinel")
        self.assertFalse(p.needs_profile())
        for _ in range(2):
            q = step(p, B, onset=0)
            self.assertEqual((q.reason, q.first_probe, q.profile), ("idle_always", 0, None))
        self.assertTrue(p.needs_profile())
        self.assertEqual(step(p, B, onset=0).reason, "sentinel")
        self.assertEqual(len(p.cells[B].sentinels), 1)

    def test_profile_isolation_and_exact_horizon(self):
        p = Predictor(P)
        for _ in range(3):
            step(p, onset=25)
        self.assertEqual(step(p, B, onset=25).reason, "sentinel")
        self.assertEqual(step(p, profile(ticks=48), onset=25).reason, "sentinel")
        self.assertEqual(step(p, onset=25, ns=80_000).reason, "trial_delay")

    def test_global_and_per_profile_trial_limits(self):
        p = Predictor(replace(P, max_trials=2, per_profile_trials=2))
        for _ in range(3):
            step(p, onset=25)
        step(p, onset=25, ns=80_000)
        step(p, onset=25, ns=80_000)
        for _ in range(8):
            step(p, B, onset=25)
        self.assertEqual(p.trials, 2)
        self.assertEqual(p.cells[B].attempts, 0)
        for _ in range(3):
            step(p, onset=25, ns=80_000)
        for _ in range(8):
            step(p, onset=25)
        self.assertEqual(p.trials, 2)

    def test_old_sentinels_cannot_arm_a_lease(self):
        p = Predictor(replace(P, max_age=8))
        for _ in range(3):
            step(p, onset=25)
        step(p, onset=25, ns=80_000)
        for _ in range(9):
            step(p, B, onset=0)
        self.assertEqual(step(p, onset=25).reason, "sentinel")
        self.assertEqual(p.trials, 1)
        self.assertIn("age_expired", [e["reason"] for e in p.events])

    def test_tiny_horizons_and_context_capacity(self):
        p = Predictor(replace(P, max_contexts=1))
        short = profile(ticks=4)
        for _ in range(5):
            self.assertEqual(step(p, short).reason, "sentinel")
        self.assertEqual(step(p, B).reason, "capacity_always")
        self.assertEqual(p.trials, 0)
        self.assertEqual(len(p.cells), 1)

    def test_exact_receipt_identity_and_validation(self):
        p = Predictor(P)
        with self.assertRaises(ValueError):
            p.observe(None, None, 0, 1)
        plan = p.choose(A, 64)
        with self.assertRaises(ValueError):
            p.choose(A, 64)
        with self.assertRaises(ValueError):
            p.observe(replace(plan), 0, 1, 1)
        with self.assertRaises(ValueError):
            p.observe(plan, 0, 0, 1)
        with self.assertRaises(ValueError):
            p.observe(plan, 63, 64, 1)
        p.observe(plan, 0, 1, 1)
        self.assertIsNone(p.pending)

    def test_sleep_cannot_publish_witness(self):
        p = Predictor(P)
        for _ in range(3):
            step(p)
        plan = p.choose(A, 64)
        self.assertIsNone(plan.first_probe)
        with self.assertRaises(ValueError):
            p.observe(plan, 0, 0, 80_000)
        p.observe(plan, None, 0, 80_000)

    def test_same_prefix_does_not_depend_on_future(self):
        a,b = Predictor(P),Predictor(P)
        for onset in (25,25,25,25,26,26):
            x=step(a,onset=onset,ns=80_000 if a.serial>2 else 100_000)
            y=step(b,onset=onset,ns=80_000 if b.serial>2 else 100_000)
            self.assertEqual(x,y)
        step(a,onset=0,ns=200_000)
        step(b,onset=25,ns=80_000)
        self.assertNotEqual(a.events,b.events)

    def test_permanent_budget_bypass(self):
        p = Predictor(replace(P,max_trials=0))
        for _ in range(10):
            self.assertFalse(p.needs_profile())
            self.assertEqual(step(p,onset=0).reason,"budget_always")
        self.assertEqual(p.cells,{})
        self.assertEqual(p.trials,0)

    def test_invalid_full_policy(self):
        for kwargs in (dict(validation_samples=1),dict(max_blind=4),dict(max_age=7),
                       dict(margin=float("nan")),dict(idle_epochs=0)):
            with self.assertRaises(ValueError):
                replace(P, **kwargs)
        with self.assertRaises(ValueError):
            MetabolicProfile(32,3,64,0,0,((0,0,9),))

if __name__ == "__main__":
    unittest.main()
