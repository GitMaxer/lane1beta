"""Pure receipts and read-only probe contracts, without a torch dependency."""
import copy
from types import SimpleNamespace
import unittest

from tools.probes.causal_recall import localize, analyze_runs
from tools.probes.eos_diagnostics import diagnose_eos
from ziwago.organism.recall_probe import ARMS, recall_probe, current_probe


def output(event=True, selected=0, argmax=0, finish="learned_eos", surface=None):
    if surface is None:
        surface = []
    return {"main_beam_entered": True, "generation_route": "beam_decoder",
            "generation_finish_reason": finish, "eos_selected": finish == "learned_eos",
            "selected_surface_token_ids": surface,
            "selected_decoder_decision_token_ids": [selected] if selected is not None else [],
            "token_evidence_trace": [{"position": 0, "prefix": [],
                "mesh_event_available": event,
                "decision": {"committed": selected is not None, "selected_token_id": selected},
                "wave49_competition": {"available": event, "argmax_id": argmax},
                "wave49_physical": []}]}


def record(arm, out):
    d = diagnose_eos(out, ((1,),), 0, 2)
    return {"case_id": "a", "family_id": "f", "stimulus_sha256": "a"*64,
            "arm": arm, "start_tick": 5, "start_weights_sha256": "b"*64,
            "end_weights_sha256": "b"*64, "selected_clock_ticks": 2, "executed_ticks": 2,
            "status": "unavailable" if not out["token_evidence_trace"][0]["mesh_event_available"] else "incorrect",
            "diagnostic": d, "localization": localize(out, d, 0), "actuator_rows": []}


class RecallTests(unittest.TestCase):
    def test_native_decision_localization_distinguishes_mesh_and_search(self):
        for out, stage in (
            (output(), "mesh_eos_argmax"),
            (output(argmax=1), "search_selected_eos_nonargmax"),
            (output(event=False, selected=None, finish="no_mesh_event"), "first_window_silent"),
            (output(selected=1, argmax=1, finish="max_tokens", surface=[1]), "first_content_committed"),
        ):
            self.assertEqual(localize(out, diagnose_eos(out, ((1,),), 0, 2), 0)["stage"], stage)

    def test_invalid_logits_are_not_physical_silence(self):
        out = output(event=False, selected=None, finish="non_finite_logits")
        out["token_evidence_trace"][0]["decision_status"] = "non_finite_logits"
        self.assertEqual(localize(out, diagnose_eos(out, ((1,),), 0, 2), 0)["stage"], "invalid_native_logits")

    def test_missing_trace_and_positions_are_censored(self):
        out = output()
        out["token_evidence_trace"] = []
        self.assertEqual(localize(out, diagnose_eos(out, ((1,),), 0, 2), 0)["stage"], "missing_native_ledger")
        out = output()
        out["token_evidence_trace"][0]["position"] = 1
        self.assertEqual(localize(out, diagnose_eos(out, ((1,),), 0, 2), 0)["stage"], "missing_first_position")

    def test_analysis_exact_repeat_and_avoidance_not_recall(self):
        rows = [record(arm, output()) for arm in ARMS]
        i = ARMS.index("ahp_block_080")
        rows[i] = record(ARMS[i], output(selected=1, argmax=1, finish="max_tokens", surface=[1]))
        r = analyze_runs(rows)
        self.assertTrue(r["baseline_repeat_matched"])
        self.assertEqual(r["arms"][ARMS[i]]["paired_outcomes"], {"initial_eos_avoided_not_exact_recall": 1})
        self.assertFalse(r["release_permitted"])
        rows[-1]["executed_ticks"] = 3
        self.assertEqual(analyze_runs(rows)["status"], "INCONCLUSIVE_UNMATCHED_REPEAT")

    def test_reject_incomplete_or_unmatched_identity(self):
        rows = [record(arm, output()) for arm in ARMS]
        for bad in (rows[:-1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                analyze_runs(bad)
        bad = copy.deepcopy(rows)
        bad[-1]["start_tick"] += 1
        with self.assertRaises(ValueError):
            analyze_runs(bad)

    def test_probe_scope_admission_budget_and_rollback(self):
        c = SimpleNamespace(_evaluation_depth=0, learning_enabled=True,
                            life=SimpleNamespace(learning_enabled=True))
        with self.assertRaises(RuntimeError):
            with recall_probe(c, "baseline", 2):
                pass
        self.assertIsNone(current_probe(c))
        c._evaluation_depth = 1
        c.learning_enabled = c.life.learning_enabled = False
        with recall_probe(c, "ahp_block_080", 2) as p:
            with self.assertRaises(RuntimeError):
                with recall_probe(c, "baseline", 2):
                    pass
            self.assertIsNone(current_probe(SimpleNamespace()))
            p.admit_tick()
            ctx = {"ahp_block": .2, "gaba_tonic": 1.5}
            p.apply(ctx, "nrem", 1)
            self.assertEqual(ctx["ahp_block"], .2)
            p.apply(ctx, "awake", 1)
            self.assertEqual(ctx, {"ahp_block": .8, "gaba_tonic": 1.5})
            p.admit_tick()
            with self.assertRaises(TimeoutError):
                p.admit_tick()
        self.assertIsNone(current_probe(c))
        with recall_probe(c, "gaba_tonic_075", 1) as p:
            ctx = {"gaba_tonic": 2., "ahp_block": .2}
            p.apply(ctx, "awake", 1)
            self.assertEqual(ctx, {"gaba_tonic": 1.5, "ahp_block": .2})
