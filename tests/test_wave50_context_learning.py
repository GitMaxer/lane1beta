"""Pure Wave50 behavior contracts, runnable without torch."""
import unittest
from types import SimpleNamespace
from ziwago.organism.token_balance import TokenErrorBalance, token_training_scope, current_training_scope
from tools.probes.context_learning import credit_summary, discrimination, source_states, physical_profile


def receipt(loss=None, status="eventless", event=False):
    return {"loss": loss, "loss_status": status, "mesh_event_available": event}


class TokenBalanceTests(unittest.TestCase):
    def test_only_prior_scored_losses_and_never_raise_physiological_gain(self):
        ctrl = TokenErrorBalance()
        self.assertEqual(ctrl.gain("content", 2.2, enabled=True)["factor"], 1.)
        ctrl.observe("eos", receipt(1., "scored", True))
        ctrl.observe("content", receipt())
        self.assertEqual(ctrl.gain("eos", 2., enabled=True)["factor"], 1.)
        ctrl.observe("content", receipt(4., "scored", True))
        r = ctrl.gain("eos", 2., enabled=True)
        self.assertEqual(r["prior_scored"], {"content": 1, "eos": 1})
        self.assertEqual(r["factor"], .625)
        self.assertEqual(r["applied_gain"], 1.25)
        self.assertEqual(ctrl.gain("content", 2., enabled=True)["applied_gain"], 2.)
        self.assertEqual(ctrl.gain("eos", 2., enabled=False)["applied_gain"], 2.)
        ctrl.observe("eos", receipt(3., "scored", True))
        self.assertEqual(ctrl.gain("eos", 2., enabled=True)["prior_mean_nll"]["eos"], 1.5)
        self.assertEqual(ctrl.gain("eos", 0., enabled=True)["applied_gain"], 0.)

    def test_reject_invented_or_nonfinite_loss_and_gain(self):
        ctrl = TokenErrorBalance()
        for row in (receipt(0.), receipt(1., "scored"), receipt(float("nan"), "scored", True),
                    receipt(-1., "scored", True)):
            with self.assertRaises(ValueError):
                ctrl.observe("content", row)
        for gain in (float("inf"), -1., 2.21, True):
            with self.assertRaises(ValueError):
                ctrl.gain("content", gain, enabled=True)

    def test_scope_is_owner_bound_hard_budget_and_exception_cleanup(self):
        c = SimpleNamespace(learning_enabled=True, _evaluation_depth=0,
                            life=SimpleNamespace(learning_enabled=True, training_active=False))
        with self.assertRaisesRegex(TimeoutError, "training tick budget"):
            with token_training_scope(c, max_ticks=1, balance=True) as scope:
                self.assertIsNone(current_training_scope(SimpleNamespace()))
                with self.assertRaises(RuntimeError):
                    current_training_scope(c)
                self.assertIs(current_training_scope(c, physical_tick=True), scope)
                with self.assertRaises(RuntimeError):
                    with token_training_scope(c, max_ticks=1, balance=False):
                        pass
                c.life.training_active = True
                self.assertIs(current_training_scope(c), scope)
                scope.admit_tick()
                scope.admit_tick()
        self.assertIsNone(current_training_scope(c))

    def test_denominators_eventless_and_unpresented_not_scored(self):
        ctrl = TokenErrorBalance()
        r = {**receipt(), "target_position": 0, "target_token_id": 3,
             "prefix_ids": [], "wave50_balance": ctrl.gain("content", 1., enabled=True)}
        report = credit_summary([{"targets": [3, 5, 9], "receipts": [r]}], 9)
        self.assertEqual(report["content"]["eventless"], 1)
        self.assertEqual(report["content"]["unpresented"], 1)
        self.assertIsNone(report["content"]["mean_native_nll"])
        self.assertEqual(report["eos"]["unpresented"], 1)
        r["target_token_id"] = 4
        with self.assertRaises(ValueError):
            credit_summary([{"targets": [3, 5, 9], "receipts": [r]}], 9)

    def test_differing_wrong_outputs_do_not_pass_discrimination(self):
        def row(onset, selected):
            return {"split": "train", "expected_onsets": [onset], "status": "incorrect",
                    "first": {"selected_id": selected, "eventful": True}}
        rows = {"one": row(2, 4), "two": row(3, 5)}
        self.assertFalse(discrimination(rows)["all_correct_distinct_onsets"])
        rows["one"] = row(2, 2)
        rows["two"] = row(3, 3)
        self.assertTrue(discrimination(rows)["all_correct_distinct_onsets"])
        self.assertEqual(discrimination(rows)["exact_train_recall"], 0)

    def test_context_and_activity_censoring(self):
        ctx = {"readout_norm": 0., "readout_context_candidates": 2,
               "source_score_diagnostics": {"readout": {"candidate_count": 2, "selected_score_span": 0.}},
               "episodic_norm": 0., "episodic_candidates": 0,
               "ca3_norm": 0., "ca3_trace_status": "no_poles", "tdr_norm": 1.}
        states = source_states(ctx)
        self.assertEqual([states[k]["state"] for k in ("readout","episodic","tdr","ca3")],
                         ["flat_scores","no_candidates","active","no_poles"])
        self.assertIsNone(physical_profile([])["supra_fraction"])
        p = physical_profile([{"zones": [{"valid": True, "cell_count": 10, "supra_count": 4,
             "refractory_blocked_supra_count": 2, "metabolic_blocked_supra_count": 0,
             "emitted_supra_count": 2}]}])
        self.assertEqual(p["supra_fraction"], .4)
        self.assertEqual(p["emitted_supra_fraction"], .2)


if __name__ == "__main__":
    unittest.main()
