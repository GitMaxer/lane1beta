"""Wave44 deterministic controls; no claim that simulated recalls are learned."""
import copy
import unittest
from types import SimpleNamespace

from ziwago.scco.replay_balance import balanced_order, event_identity, nrem_bout_marker
from tools.probes.memory_consolidation import (
    ARMS, RetentionCase, panel_sha256, validate_panel, classify_recall, retention_screen, run_experiment,
)


def entry(event, priority=1., offset=0):
    return {"priority": priority, "learning_receipt": {
        "event_id": event, "pair_id": "pair", "loss_status": "scored", "loss": 1.,
        "target_position": 0, "target_token_id": 7, "prefix_ids": [],
        "window_offset": offset, "event_position": offset,
    }}


class BalanceTests(unittest.TestCase):
    def test_round_robin_priority_and_quota_without_mutation(self):
        q = [entry("a", 9.), entry("a", 8., 4), entry("b", 1.), entry("b", 1., 5),
             {"priority": 99.}]
        before = copy.deepcopy(q)
        self.assertEqual(balanced_order(q, {})[0], [0, 1, 2, 3])
        self.assertEqual(balanced_order(q, {"a": 1})[0], [2, 3, 0, 1])
        order, counts = balanced_order(q, {"a": 2})
        self.assertEqual(order, [2, 3])
        self.assertEqual(counts, {"eligible_records": 2, "legacy_or_invalid_receipts": 1,
                                  "quota_deferred_records": 2})
        self.assertEqual(q, before)

    def test_invalid_receipts_never_manufacture_identity(self):
        for mutation in ({"event_position": 8}, {"loss": float("nan")}, {"pair_id": ""},
                         {"prefix_ids": [2]}, {"loss_status": "eventless"}, {"target_token_id": True}):
            e = entry("a")
            e["learning_receipt"].update(mutation)
            self.assertIsNone(event_identity(e))
            self.assertEqual(balanced_order([e], {})[0], [])
        self.assertEqual(event_identity(entry("whole-event", offset=91)), "whole-event")

    def test_invalid_priorities_and_counters(self):
        for priority in (float("nan"), -1, True):
            with self.assertRaises(ValueError):
                balanced_order([entry("a", priority)], {})
        for counts in ({"a": -1}, {"a": 3}, {"a": True}, {"": 1}):
            with self.assertRaises(ValueError):
                balanced_order([entry("a")], counts)

    def test_request_in_same_bout_does_not_reset(self):
        phases = [{"event": "transition", "from": "awake", "to": "nrem"},
                  {"event": "sleep_request", "from": "nrem", "to": "nrem"}]
        self.assertEqual(nrem_bout_marker(phases), 0)
        phases += [{"event": "transition", "from": "nrem", "to": "rem"},
                   {"event": "transition", "from": "rem", "to": "nrem"}]
        self.assertEqual(nrem_bout_marker(phases), 3)
        self.assertIsNone(nrem_bout_marker([]))


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.cases = (RetentionCase("a", "f1", "one", ("answer",)),
                      RetentionCase("b", "f2", "two", ("other",)))
        self.known = {"a": "correct", "b": "correct"}

    def test_nontransactional_hooks_refused_before_native_import(self):
        for name in ("external_sleep_phase_fn", "external_grounding_verifier_fn",
                     "external_think_resolver_fn", "_evaluation_depth"):
            core = SimpleNamespace(**{name: 1 if name == "_evaluation_depth" else lambda: None})
            with self.assertRaisesRegex(ValueError, "callback|evaluation"):
                run_experiment(core, self.cases, expected_panel_sha256=panel_sha256(self.cases),
                               anchor_path="unused", anchor_receipt={}, disposable=True)

    def test_pinned_panel_and_duplicate_rejection(self):
        sha = panel_sha256(self.cases)
        self.assertEqual(validate_panel(self.cases, sha), self.cases)
        with self.assertRaises(ValueError):
            validate_panel(self.cases[::-1], sha)
        dup = (self.cases[0], RetentionCase("b", "f2", "one", ("different",)))
        with self.assertRaises(ValueError):
            validate_panel(dup, panel_sha256(dup))

    def test_only_exact_free_surface_with_committed_eos(self):
        row = dict(main_beam_entered=True, generation_route="beam_decoder",
                   selected_surface_token_ids=[8], selected_decoder_decision_token_ids=[8, 31],
                   generation_finish_reason="learned_eos", eos_selected=True)
        self.assertEqual(classify_recall(row, ((8,),), 31), "correct")
        self.assertEqual(classify_recall(row, ((7,),), 31), "incorrect")
        self.assertEqual(classify_recall(dict(row, eos_selected=False), ((8,),), 31), "incorrect")
        self.assertEqual(classify_recall(dict(row, selected_decoder_decision_token_ids=[8]), ((8,),), 31), "incorrect")
        self.assertEqual(classify_recall(dict(row, generation_route="episodic_memory_recall"), ((8,),), 31), "unavailable")
        self.assertEqual(classify_recall(dict(row, generation_finish_reason="no_mesh_event"), ((8,),), 31), "unavailable")

    def test_a_single_forgotten_fact_blocks(self):
        arms = {a: dict(self.known) for a in ARMS}
        arms["balanced"]["a"] = "incorrect"
        report = retention_screen(self.cases, self.known, arms)
        self.assertEqual(report["status"], "RETENTION_REGRESSION")
        self.assertEqual(report["arms"]["balanced"]["forgotten"], ["a"])
        self.assertFalse(report["release_permitted"])

    def test_missing_control_and_insufficient_baseline(self):
        arms = {a: dict(self.known) for a in ARMS}
        self.assertEqual(retention_screen(self.cases, self.known, arms)["status"],
                         "NO_OBSERVED_BALANCED_FORGETTING")
        arms["no_replay"]["a"] = "incorrect"
        self.assertEqual(retention_screen(self.cases, self.known, arms)["status"],
                         "INCONCLUSIVE_CONTROL_REGRESSION")
        arms["no_replay"]["a"] = "unavailable"
        self.assertEqual(retention_screen(self.cases, self.known, arms)["status"],
                         "INCONCLUSIVE_MISSING_RECALL")
        self.assertEqual(retention_screen(self.cases, {"a": "correct", "b": "incorrect"}, arms)["status"],
                         "INCONCLUSIVE_BASELINE")
        del arms["balanced"]["a"]
        with self.assertRaises(ValueError):
            retention_screen(self.cases, self.known, arms)


if __name__ == "__main__":
    unittest.main()
