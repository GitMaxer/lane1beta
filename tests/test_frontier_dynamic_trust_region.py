"""Offline Frontier 02 contracts; deliberately no native quality claims."""
import unittest
from dataclasses import replace

import numpy as np

from tools.probes.frontier_dynamic_trust_region import (
    Anchor, MAX_DIM, MAX_ROWS, OldRow, Panel, Policy, Readback, decide,
)
from tools.probes.frontier_trust_region_experiment import (
    RADIUS, TOLERANCE, incompatible_control, run_seed,
)


ORIGIN = "detached-owner-1"
CREDIT = "B/train/content/1"


def panel(*values, eventful=True, split="train", receipt="receipt"):
    return Panel(tuple(OldRow(f"row/{i}", v, eventful, split)
                       for i, v in enumerate(values)), receipt)


def readback(values, loss, **kwargs):
    r = Readback(panel(*values), ORIGIN, CREDIT, loss, True, True)
    return replace(r, **kwargs)


def run(anchor, d, probe, **kwargs):
    return decide(anchor, d, probe=probe, origin=ORIGIN, new_receipt=CREDIT,
                  radius=kwargs.pop("radius", 0.2), **kwargs)


class TrustRegionTests(unittest.TestCase):
    def setUp(self):
        self.anchor = Anchor(panel(0.0), (0.01,))

    def test_linear_projection_preserves_orthogonal_plasticity(self):
        d = np.array([0.1, 0.1])
        original = d.copy()
        inputs = []

        def probe(x):
            self.assertFalse(x.flags.writeable)
            inputs.append(x.copy())
            return readback([x[0]], 1.0 - x[1])

        r = run(self.anchor, d, probe)
        self.assertTrue(r.accepted, r)
        np.testing.assert_allclose(r.update, [0.009, 0.1], atol=1e-8)
        np.testing.assert_array_equal(d, original)
        np.testing.assert_array_equal(inputs[0], [0, 0])
        np.testing.assert_array_equal(inputs[-1], [0, 0])
        self.assertEqual(len(inputs), r.readbacks)
        self.assertLessEqual(r.old_ratio_after, 1)
        self.assertGreater(r.new_gain, 0)

    def test_intersecting_slabs_and_ball(self):
        anchor = Anchor(panel(0.0, 0.0), (0.02, 0.02))
        r = run(anchor, [0.2, 0.2, 0.2],
                lambda x: readback([x[0]+x[1], x[1]-x[0]], 1-x[2]),
                radius=0.1)
        self.assertTrue(r.accepted, r)
        self.assertLessEqual(np.linalg.norm(r.update), 0.1 + 1e-12)
        self.assertLessEqual(r.old_ratio_after, 1)
        self.assertGreater(r.update[2], 0.09)

    def test_duplicate_and_linearly_dependent_rows(self):
        anchor = Anchor(panel(0.0, 0.0), (0.02, 0.04))
        r = run(anchor, [0.1, 0.1],
                lambda x: readback([x[0], 2*x[0]], 1-x[1]))
        self.assertTrue(r.accepted)
        self.assertLessEqual(r.old_ratio_after, 1)
        with self.assertRaises(ValueError):
            Anchor(Panel((OldRow("same", 0, True), OldRow("same", 0, True)), "p"), (1, 1))

    def test_nonlinear_exact_readback_forces_backtracking(self):
        r = run(self.anchor, [0.0, 0.2],
                lambda x: readback([x[1] ** 2], 1-x[1]))
        self.assertTrue(r.accepted)
        self.assertGreater(r.trials, 1)
        self.assertLessEqual(r.update[1], 0.1)
        self.assertGreater(r.linearization_error_ratio, 0)
        self.assertEqual(len(r.trial_log), r.trials)
        self.assertEqual(r.trial_log[0].status, "nonlinear_old_drift")
        self.assertEqual(r.trial_log[-1].status, "candidate_pass")
        self.assertLess(r.next_radius, 0.2)

    def test_inward_reserve_succeeds_at_curved_boundary(self):
        # Current old value 0.01 is already exactly at the hard limit.
        # Tangential increment has positive quadratic old drift.
        def probe(x):
            return readback([0.01 + x[0] + x[1]**2], 1-x[1])

        old = run(self.anchor, [0, 0.02], probe, policy=Policy(recenter=False))
        new = run(self.anchor, [0, 0.02], probe)
        self.assertFalse(old.accepted)
        self.assertTrue(new.accepted, new)
        self.assertLess(new.update[0], 0)
        self.assertLessEqual(new.old_ratio_after, 1)
        self.assertGreater(new.new_gain, 0)

    def test_infeasible_inner_reserve_can_relax_hard_guard(self):
        # Old value constant at 96% of budget: inward reserve is impossible,
        # but old budget remains sound and another local dimension is useful.
        r = run(self.anchor, [0.1], lambda x: readback([0.0096], 1-x[0]))
        self.assertTrue(r.accepted)
        self.assertAlmostEqual(r.old_ratio_after, 0.96)

    def test_frozen_anchor_rejects_accumulated_drift(self):
        r = run(self.anchor, [0.01],
                lambda x: readback([0.0101 + x[0]], 1-x[0]))
        self.assertEqual(r.status, "anchor_already_violated")
        self.assertEqual(r.readbacks, 1)
        self.assertEqual(r.update, (0.0,))

    def test_no_new_gain_no_write(self):
        r = run(self.anchor, [0.1], lambda x: readback([0.0], 1+x[0]))
        self.assertEqual(r.status, "no_new_credit_gain")
        self.assertEqual(r.update, (0.0,))
        self.assertEqual(r.trials, Policy().max_trials)

    def test_no_native_proposal_skips_probe(self):
        def probe(_):
            self.fail("zero proposals must not trigger unearned learning")
        r = run(self.anchor, [0.0], probe)
        self.assertEqual(r.status, "zero_proposal")
        self.assertEqual(r.readbacks, 0)

    def test_silence_not_counted_as_old_retention(self):
        r = run(self.anchor, [0.1], lambda x: readback(
            [0.0], 1, old=panel(0.0, eventful=False)))
        self.assertEqual(r.status, "old_event_unavailable")
        self.assertFalse(r.accepted)

    def test_new_event_required_even_when_loss_improves(self):
        r = run(self.anchor, [0.1], lambda x: readback([0.0], 1, new_eventful=False))
        self.assertEqual(r.status, "new_event_unavailable")

    def test_heldouts_refused_in_anchor_old_and_new(self):
        with self.assertRaises(ValueError):
            Anchor(panel(0.0, split="heldout"), (0.01,))
        r = run(self.anchor, [0.1], lambda x: readback(
            [0.0], 1, old=panel(0.0, split="heldout")))
        self.assertEqual(r.status, "non_training_or_invalid_old_row")
        r = run(self.anchor, [0.1], lambda x: readback([0.0], 1, new_split="heldout"))
        self.assertEqual(r.status, "non_training_new_credit")

    def test_wrong_owner_wrong_credit_or_unrestored_trial_fails(self):
        for fields in ({"origin": "else"}, {"new_receipt": "other-role"},
                       {"restored": False}):
            with self.subTest(fields=fields):
                r = run(self.anchor, [0.1], lambda x: readback([0.0], 1, **fields))
                self.assertEqual(r.status, "invalid_origin_credit_or_restore")
                self.assertEqual(r.update, (0.0,))

    def test_identity_change_not_silently_matched_by_position(self):
        r = run(self.anchor, [0.1], lambda x: readback(
            [0.0], 1, old=Panel((OldRow("different", 0.0, True),), "p")))
        self.assertEqual(r.status, "old_identity_mismatch")

    def test_stateful_probe_cannot_pass_zero_control(self):
        calls = 0

        def probe(x):
            nonlocal calls
            calls += 1
            return readback([0.0], 1-x[0]+0.001*calls)

        r = run(self.anchor, [0.1], probe)
        self.assertEqual(r.status, "zero_control_mismatch")
        self.assertEqual(r.update, (0.0,))

    def test_candidate_bad_receipt_fails_closed(self):
        def probe(x):
            return readback([0.0], 1-x[0],
                            restored=bool(abs(x[0]) <= 0.001))
        r = run(self.anchor, [0.1], probe)
        self.assertEqual(r.status, "invalid_origin_credit_or_restore")
        self.assertFalse(r.accepted)

    def test_nonfinite_and_throwing_probe(self):
        for probe, status in (
            (lambda x: readback([float("nan")], 1), "invalid_old_value"),
            (lambda x: readback([0.0], float("inf")), "invalid_new_loss"),
            (lambda x: readback([np.array(0.0)], 1), "invalid_old_value"),
            (lambda x: 1/0, "probe_failure"),
        ):
            with self.subTest(status=status):
                self.assertEqual(run(self.anchor, [0.1], probe).status, status)

    def test_projection_nonconvergence_is_not_admitted(self):
        d = [0.1, 0.1]
        r = run(self.anchor, d, lambda x: readback([x[0]], 1-x[1]),
                policy=Policy(max_sweeps=1))
        self.assertEqual(r.status, "projection_not_converged")
        self.assertEqual(r.update, (0.0, 0.0))

    def test_bounds_and_immutability_contract(self):
        for d in ([float("nan")], [], np.zeros(MAX_DIM+1), [[0.1]]):
            with self.assertRaises(ValueError):
                run(self.anchor, d, lambda x: readback([0.0], 0))
        with self.assertRaises(ValueError):
            Anchor(panel(0.0), [0.1])
        with self.assertRaises(ValueError):
            Anchor(panel(*([0.0]*(MAX_ROWS+1))), (1.0,)*(MAX_ROWS+1))
        with self.assertRaises(ValueError):
            Policy(max_trials=100000)
        with self.assertRaises(ValueError):
            run(self.anchor, [0.1], lambda x: readback([0.0], 0), radius=0.3)

    def test_probe_and_solver_budgets(self):
        p = Policy(max_trials=3)
        r = run(self.anchor, [0.1, 0.1, 0.1],
                lambda x: readback([0.0], 1+x[0]), policy=p)
        self.assertLessEqual(r.readbacks, 2*3+p.max_trials+2)
        self.assertLessEqual(r.sweeps, 2*p.max_sweeps)

    def test_seed_counterexample_and_negative_heldout(self):
        rows = run_seed(7)
        self.assertGreater(rows["stock"]["peak_old_drift_ratio"], 1)
        self.assertLessEqual(rows["dynamic"]["peak_old_drift_ratio"], 1)
        self.assertLess(rows["dynamic"]["final_new_loss"], rows["static_guard"]["final_new_loss"])
        self.assertLess(rows["dynamic"]["final_new_loss"], rows["dynamic_no_recenter"]["final_new_loss"])
        # Guarding training rows does not constrain an unobserved relation.
        self.assertGreater(rows["dynamic"]["heldout_monitor_drift"], 0.5)
        self.assertTrue(all(t["write_norm"] <= RADIUS+1e-12 for t in rows["dynamic"]["trace"]))

    def test_incompatible_control_abstains_instead_of_faking_success(self):
        row = incompatible_control()
        self.assertLessEqual(row["peak_old_drift"], TOLERANCE)
        self.assertGreater(row["final_new_loss"], 0.45)
        self.assertGreater(row["statuses"]["no_admissible_direction"], 0)


if __name__ == "__main__":
    unittest.main()
