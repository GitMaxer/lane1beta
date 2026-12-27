import unittest
import numpy as np
from plasticity_credit import CreditRouter, CreditPolicy, MODES


def fixture(mode="full", policy=CreditPolicy()):
    targets = (np.array([[[0,1],[0,1]],[[0,1],[0,1]]], dtype=np.int64),
               np.array([[0,1],[0,1]], dtype=np.int64))
    masks = tuple(np.ones(t.shape, dtype=bool) for t in targets)
    masks[0][0,0,1] = False
    return CreditRouter(targets, masks, mode, policy)


def values(r, x):
    return tuple(np.full(t.shape, x, dtype=np.float32) for t in r.targets)


GAIN = np.array([1., .2], dtype=np.float32)
CREDIT = np.array([1., -1.], dtype=np.float32)


class CreditTests(unittest.TestCase):
    def test_fixed_cap_and_bounded_amplification(self):
        for mode in MODES:
            r = fixture(mode)
            r.observe(0, values(r, 1.), GAIN)
            p = r.propose(CREDIT, .05, 1., 1.5)
            if mode != "native_raw":
                self.assertAlmostEqual(p.proposed_mass, r.policy.budget)
                self.assertLessEqual(p.scale, r.policy.max_scale)
            else:
                self.assertEqual(p.scale, 1.)
            self.assertEqual(p.traces[0][0,0,1], 0.)
            r.settle(values(r, 0.))
        r = fixture()
        r.observe(0, values(r, 1e-10), GAIN)
        p = r.propose(CREDIT, .05, 1., 1.)
        self.assertEqual(p.scale, r.policy.max_scale)

    def test_delayed_credit_uses_only_observed_events(self):
        r, base = fixture("dual"), fixture("native_budget")
        for t in range(20):
            tr = values(r, np.float32(.85)**t)
            for x in (r, base): x.observe(t, tr, GAIN)
        a = r.propose(CREDIT, .05, 1., 1.)
        b = base.propose(CREDIT, .05, 1., 1.)
        self.assertGreater(a.raw_mass, 10*b.raw_mass)
        self.assertAlmostEqual(a.proposed_mass, b.proposed_mass, places=7)

    def test_chemistry_event_time_not_reward_time(self):
        r = fixture("dual_chemical")
        r.observe(0, values(r, 1.), GAIN)
        r.observe(1, values(r, .85), GAIN[::-1].copy())
        p = r.propose(CREDIT, .05, 1., 1.)
        self.assertGreater(p.traces[0][0,1,0], p.traces[0][1,1,0]*2)
        self.assertAlmostEqual(p.traces[1][0,0], .66*(.2*.85+.8*.975), places=6)

    def test_protection_uses_actual_changes_and_preserves_cooperation(self):
        r = fixture("dual_protected")
        r.observe(0, values(r, 1.), GAIN)
        r.propose(CREDIT, .05, 1., 1.)
        d = tuple(np.where(t==0,.03,-.03).astype(np.float32) for t in r.targets)
        d[0][0,0,1] = 0.
        r.settle(d)
        r.reset_episode()
        r.observe(1, values(r, 1.), GAIN)
        p = r.propose(-CREDIT, .05, 1., 1.)
        self.assertGreater(p.suppressed_mass, .7*p.raw_mass)
        r.settle(values(r, 0.))
        r.reset_episode()
        r.observe(2, values(r, 1.), GAIN)
        p = r.propose(CREDIT, .05, 1., 1.)
        self.assertEqual(p.suppressed_mass, 0.)

    def test_order_and_bad_inputs_fail_before_mutation(self):
        r = fixture()
        with self.assertRaises(ValueError): r.observe(1, values(r, 1.), GAIN)
        with self.assertRaises(ValueError): r.observe(0, values(r, np.nan), GAIN)
        self.assertEqual(r.last_tick, -1)
        r.observe(0, values(r, 1.), GAIN)
        with self.assertRaises(ValueError): r.propose(CREDIT*np.nan, .05, 1., 1.)
        r.propose(CREDIT, .05, 1., 1.)
        with self.assertRaises(ValueError): r.reset_episode()
        with self.assertRaises(ValueError): r.observe(1, values(r, 1.), GAIN)
        with self.assertRaises(ValueError): r.settle(values(r, .1)) # vacancy
        self.assertTrue(r.pending)
        r.settle(values(r, 0.))
        with self.assertRaises(ValueError): r.settle(values(r, 0.))

    def test_history_and_constant_memory(self):
        r = fixture("history_budget")
        size = r.retained_bytes
        for t in range(100):
            r.observe(t, values(r, t%2), GAIN)
        p = r.propose(CREDIT, .05, 1., 1.)
        self.assertAlmostEqual(p.traces[1][0,0], .5, places=6)
        self.assertEqual(r.retained_bytes, size)
        r.settle(values(r, 0.))
        r.reset_episode()
        self.assertFalse(any(np.any(x) for x in r.history))
        self.assertEqual(r.last_tick, 99)

    def test_zero_credit_saturation_and_policy(self):
        r = fixture("full")
        for i in range(100): r.observe(i, values(r, 8.), GAIN)
        p = r.propose(CREDIT*0, .05, 1., 1.)
        self.assertEqual(p.proposed_mass, 0.)
        self.assertEqual(p.scale, 0.)
        self.assertTrue(all(np.isfinite(t).all() for t in p.traces))
        with self.assertRaises(ValueError): CreditPolicy(protection=1.)
