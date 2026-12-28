"""Contract tests require only the standard library, also pytest-discoverable."""
import unittest

from tools.probes.frontier_causal_stability import (
    Cut, Observation, RoleLoss, RolePanel, RollbackError, Signal,
    admit_wave, drift, isolated_trial, localize,
)

SCOPE = "fixed_native_read"


def obs(x=0.0, y=0.0, scope=SCOPE):
    return Observation((Signal("continue/read", x, .1),
                        Signal("stop/margin", y, .2)), True, scope)


def missing():
    return Observation((), False, SCOPE, "eventless")


def roles(a, b, scope=SCOPE, case="B/train"):
    return RolePanel(case, (RoleLoss(0, 7, (), a, a is not None),
                            RoleLoss(1, 9, (7,), b, b is not None)), scope)


def decide(endpoint=None, **kw):
    kwargs = dict(pre_new=roles(2, 3), post_new=roles(1, 2),
                  credit=roles(8, 7, "physical_training_receipt"),
                  expected_origin="owner", actual_origin="owner", restored=True)
    kwargs.update(kw)
    return admit_wave(obs(), endpoint or obs(.04, .1), **kwargs)


class CausalContracts(unittest.TestCase):
    def test_fixed_anchor_boundary_and_worst_key(self):
        self.assertEqual(drift(obs(), obs(.1, -.2)).ratio, 1)
        d = drift(obs(), obs(.21, -.3))
        self.assertAlmostEqual(d.ratio, 2.1)
        self.assertEqual((d.worst_key,d.violations), ("continue/read",2))

    def test_reject_rebase_reorder_and_changed_budgets(self):
        for candidate in (obs(scope="different"),
                          Observation(tuple(reversed(obs().rows)), True, SCOPE),
                          Observation((Signal("continue/read", 0, 10),
                                       Signal("stop/margin", 0, .2)), True, SCOPE)):
            self.assertFalse(drift(obs(), candidate).available)

    def test_bad_values(self):
        for value in (float("nan"), float("inf"), True, -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Observation((Signal("x", value, .1),), True, SCOPE)

    def test_eventless_is_not_zero(self):
        self.assertIsNone(drift(obs(), missing()).ratio)
        with self.assertRaises(ValueError):
            Observation((Signal("x", 0, .1),), False, SCOPE, "eventless")

    def test_first_crossing_retained_even_when_recovered(self):
        names = ("pre", "query", "mesh", "bank")
        cuts = tuple(Cut(n, i, obs(x), True)
                     for i, (n, x) in enumerate(zip(names, (0, .03, .4, 0))))
        l = localize(obs(), names, cuts)
        self.assertEqual((l.first_violated, l.last_verified_stable, l.contiguous),
                         ("mesh", "query", True))

    def test_gap_never_accused_as_exact_component(self):
        cuts = (Cut("pre", 0, obs(), True), Cut("query", 1, missing(), True),
                Cut("mesh", 2, obs(.3), True))
        l = localize(obs(), ("pre", "query", "mesh"), cuts)
        self.assertEqual(l.status,"crossing_with_gap")
        self.assertFalse(l.contiguous)
        self.assertEqual(l.missing_before,("query",))

    def test_unverified_snapshot_does_not_count(self):
        l = localize(obs(), ("pre", "cut"), (Cut("pre", 0, obs(), True),
                     Cut("cut", 1, obs(9), False)))
        self.assertEqual(l.status,"unresolved_missing")
        self.assertEqual(l.trace[1][1].reason,"snapshot_unverified")

    def test_invalid_sequence_clock(self):
        with self.assertRaises(ValueError):
            localize(obs(), ("a", "b"), (Cut("a", 3, obs(), True), Cut("b", 2, obs(), True)))
        with self.assertRaises(ValueError):
            localize(obs(), ("a", "b"), (Cut("b", 1, obs(), True),))

    def test_wave_admits_only_all_matched_qualified_roles(self):
        r = decide()
        self.assertTrue(r.accepted)
        self.assertEqual((r.new_gain,r.reasons),(2,()))

    def test_unavailable_physical_credit(self):
        self.assertIn("physical_training_credit_unavailable",
                      decide(credit=roles(8,None,"physical_training_receipt")).reasons)

    def test_unavailable_new_read(self):
        self.assertIn("new_teacher_read_unavailable",decide(post_new=roles(1,None)).reasons)

    def test_role_regression_not_hidden_by_aggregate(self):
        self.assertIn("new_role_regressed",decide(post_new=roles(0,3.1)).reasons)

    def test_zero_gain(self):
        self.assertIn("new_gain_insufficient",decide(post_new=roles(2,3)).reasons)

    def test_mismatched_case(self):
        self.assertIn("role_or_scope_mismatch",decide(post_new=roles(1,2,case="different")).reasons)

    def test_mismatched_credit_scope(self):
        self.assertIn("role_or_scope_mismatch",decide(credit=roles(1,2)).reasons)

    def test_origin_mismatch(self):
        self.assertIn("origin_or_rollback_unverified",decide(actual_origin="other").reasons)

    def test_unverified_restore(self):
        self.assertIn("origin_or_rollback_unverified",decide(restored=False).reasons)

    def test_endpoint_old_budget_beats_new_gain(self):
        self.assertIn("old_budget_violated",decide(obs(.11)).reasons)
        self.assertIn("old_read_unavailable",decide(missing()).reasons)

    def test_role_prefix_identity_and_eventless_status(self):
        bad = RolePanel("B/train", (RoleLoss(0, 7, (), 1, True),
                                    RoleLoss(1, 9, (6,), 1, True)), SCOPE)
        self.assertIn("invalid_role_panel",decide(post_new=bad).reasons)

    def test_transaction_restores_after_success_and_error(self):
        owner = {"number": 0}
        def effect():
            owner["number"] = 5
            return 12
        args = dict(capture=lambda: dict(owner),
                    fingerprint=lambda: str(owner["number"]),
                    restore=lambda s: owner.update(s))
        self.assertEqual(isolated_trial(work=effect, **args),(12,"0"))
        self.assertEqual(owner,{"number":0})
        def fail():
            effect()
            raise ValueError("expected")
        with self.assertRaisesRegex(ValueError,"expected"):
            isolated_trial(work=fail, **args)
        self.assertEqual(owner,{"number":0})

    def test_rollback_failure_is_not_an_abstention(self):
        owner = {"number": 0}
        with self.assertRaisesRegex(RollbackError,"FAIL CLOSED"):
            isolated_trial(capture=lambda: 0, fingerprint=lambda: str(owner["number"]),
                           restore=lambda s: None, work=lambda: owner.update(number=1))


if __name__=="__main__":
    unittest.main()
