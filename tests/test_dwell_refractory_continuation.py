"""Focused contracts for the opt-in refractory-aware Adaptive Dwell patch."""
from __future__ import annotations

import importlib.util
import inspect
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegratedOrganism


def _row(tick=3, *, batch=1, qualifying=1, other=0, metabolic=0,
         supra=None, valid=True, nonfinite=0):
    return {
        "tick_id": tick,
        "valid": valid,
        "batch_size": batch,
        "nonfinite_count": nonfinite,
        "supra_count": qualifying + other if supra is None else supra,
        "qualifying_count": qualifying,
        "other_supra_blocker_count": other,
        "metabolic_blocked_supra_count": metabolic,
    }


def _frame(*, tick=3, rows=None, active=(0, 1), event=False,
           spike=False, source_available=True):
    source = torch.full((1, 32), -1, dtype=torch.int64) if source_available else None
    if event and source is not None:
        source[0, 0] = 0
    spikes = torch.zeros(3, 1, 32)
    if spike:
        spikes[0, 0, 0] = 1.0
    return SimpleNamespace(
        tick_id=tick,
        active_zone_ids=active,
        mesh_final_source=source,
        mesh_winner_zones=None,
        spikes_by_zone=spikes,
        refractory_dwell_by_zone=rows,
    )


class TestRefractoryAwareAdaptiveDwell(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_feature_flag_is_off_without_checkpoint_instance_field(self):
        core = tiny_core()
        self.assertFalse(IntegratedOrganism.dwell_refractory_continuation_enabled)
        self.assertNotIn("dwell_refractory_continuation_enabled", vars(core.life))

    def test_gate_requires_only_expiring_refractory_supra_threshold_evidence(self):
        rows = {0: _row(), 1: _row(qualifying=0, supra=0)}
        frame = _frame(rows=rows)
        allowed = IntegratedOrganism._refractory_dwell_decision(
            frames=(frame,), enabled=True, adaptive_path=True, token_event=True,
            planned_ticks=1, max_ticks=4,
            stop_reason="marginal_value_below_cost", phase="awake")
        self.assertTrue(allowed["allow"], allowed)
        self.assertEqual(allowed["reason"], "refractory_expiry_is_only_blocker")
        self.assertEqual(allowed["qualifying_count"], 1)

    def test_gate_rejects_all_subthreshold_and_nonexpiring_refractory(self):
        for rows, reason in (
            ({0: _row(qualifying=0, supra=0), 1: _row(qualifying=0, supra=0)},
             "no_refractory_expiry_candidate"),
            ({0: _row(qualifying=0, other=1), 1: _row(qualifying=0, supra=0)},
             "no_refractory_expiry_candidate"),
        ):
            with self.subTest(reason=reason, rows=rows):
                result = IntegratedOrganism._refractory_dwell_decision(
                    frames=(_frame(rows=rows),), enabled=True,
                    adaptive_path=True, token_event=True, planned_ticks=1,
                    max_ticks=4, stop_reason="marginal_value_below_cost",
                    phase="awake")
                self.assertFalse(result["allow"])
                self.assertEqual(result["reason"], reason)

    def test_gate_rejects_metabolic_nonfinite_stale_and_batch_ambiguity(self):
        cases = (
            ({0: _row(metabolic=1), 1: _row(qualifying=0, supra=0)}, {},
             "metabolic_gate_blocker"),
            ({0: _row(valid=False), 1: _row(qualifying=0, supra=0)}, {},
             "stale_or_invalid_comparator_evidence"),
            ({0: _row(nonfinite=1, valid=False), 1: _row(qualifying=0, supra=0)}, {},
             "stale_or_invalid_comparator_evidence"),
            ({0: _row(batch=2), 1: _row(batch=2, qualifying=0, supra=0)}, {},
             "batch_not_isolated"),
            ({0: _row(tick=2), 1: _row(tick=2, qualifying=0, supra=0)}, {},
             "stale_or_invalid_comparator_evidence"),
            (None, {}, "missing_active_zone_evidence"),
        )
        for rows, kwargs, expected_reason in cases:
            with self.subTest(expected_reason=expected_reason):
                result = IntegratedOrganism._refractory_dwell_decision(
                    frames=(_frame(rows=rows),), enabled=True,
                    adaptive_path=True, token_event=True, planned_ticks=1,
                    max_ticks=4, stop_reason="marginal_value_below_cost",
                    phase="awake", **kwargs)
                self.assertFalse(result["allow"])
                self.assertEqual(result["reason"], expected_reason)

    def test_gate_rejects_event_spike_hard_max_fixed_path_wrong_phase_and_no_onset(self):
        valid_rows = {0: _row(), 1: _row(qualifying=0, supra=0)}
        cases = (
            ((_frame(rows=valid_rows, event=True),), True, 1, 4,
             "marginal_value_below_cost", "awake", True, "already_eventful_window"),
            ((_frame(rows=valid_rows, spike=True),), True, 1, 4,
             "marginal_value_below_cost", "awake", True, "zonal_spike_already_emitted"),
            ((_frame(rows=valid_rows),), True, 4, 4,
             "maximum_budget", "awake", True, "hard_max_exhausted"),
            ((_frame(rows=valid_rows),), False, 1, 4,
             "marginal_value_below_cost", "awake", True, "not_adaptive_language_path"),
            ((_frame(rows=valid_rows),), True, 1, 4,
             "marginal_value_below_cost", "nrem", True, "awake_gate_closed"),
            ((_frame(rows=valid_rows),), True, 1, 4,
             "marginal_value_below_cost", "awake", False, "not_new_logical_decision"),
            ((_frame(rows=valid_rows, source_available=False),), True, 1, 4,
             "marginal_value_below_cost", "awake", True, "missing_or_stale_mesh_event_mask"),
        )
        for frames, adaptive, planned, maximum, stop, phase, onset, reason in cases:
            with self.subTest(reason=reason):
                result = IntegratedOrganism._refractory_dwell_decision(
                    frames=frames, enabled=True, adaptive_path=adaptive,
                    token_event=onset, planned_ticks=planned, max_ticks=maximum,
                    stop_reason=stop, phase=phase)
                self.assertFalse(result["allow"])
                self.assertEqual(result["reason"], reason)

    def test_event_on_earlier_tick_blocks_even_if_last_tick_is_silent(self):
        rows = {0: _row(), 1: _row(qualifying=0, supra=0)}
        result = IntegratedOrganism._refractory_dwell_decision(
            frames=(_frame(tick=2, rows=rows, event=True),
                    _frame(tick=3, rows=rows)),
            enabled=True, adaptive_path=True, token_event=True, planned_ticks=2,
            max_ticks=4, stop_reason="marginal_value_below_cost", phase="awake")
        self.assertFalse(result["allow"])
        self.assertEqual(result["reason"], "already_eventful_window")

    def test_active_zone_change_requires_fresh_evidence_for_new_zones(self):
        prior_rows = {0: _row(), 1: _row(qualifying=0, supra=0)}
        current_rows = {1: _row(tick=4), 2: _row(tick=4)}
        changed = _frame(tick=4, rows=current_rows, active=(1, 2))
        allowed = IntegratedOrganism._refractory_dwell_decision(
            frames=(_frame(tick=3, rows=prior_rows, active=(0, 1)), changed),
            enabled=True, adaptive_path=True, token_event=True, planned_ticks=2,
            max_ticks=4, stop_reason="marginal_value_below_cost", phase="awake")
        self.assertTrue(allowed["allow"], allowed)
        self.assertEqual(allowed["active_zone_ids"], [1, 2])
        stale = _frame(tick=4, rows={1: _row(tick=4), 0: _row(tick=4)}, active=(1, 2))
        rejected = IntegratedOrganism._refractory_dwell_decision(
            frames=(_frame(tick=3, rows=prior_rows, active=(0, 1)), stale),
            enabled=True, adaptive_path=True, token_event=True, planned_ticks=2,
            max_ticks=4, stop_reason="marginal_value_below_cost", phase="awake")
        self.assertFalse(rejected["allow"])
        self.assertEqual(rejected["reason"], "missing_active_zone_evidence")

    def test_gate_has_no_target_input_or_hidden_target_dependency(self):
        parameters = inspect.signature(
            IntegratedOrganism._refractory_dwell_decision).parameters
        self.assertNotIn("target", parameters)
        self.assertNotIn("gold", parameters)

    def test_neuron_summary_is_opt_in_and_attached_only_to_current_tick_frame(self):
        core = tiny_core()
        x = torch.zeros(core.life.n_input)
        with core.evaluation_context():
            out_off = core.life.tick(core, x, token_event=False,
                                     capture_refractory_dwell=False)
            self.assertIsNone(out_off.zone_event_frames[-1].refractory_dwell_by_zone)
        with core.evaluation_context():
            out_on = core.life.tick(core, x, token_event=False,
                                    capture_refractory_dwell=True)
            frame = out_on.zone_event_frames[-1]
            self.assertEqual(frame.tick_id, core.chemistry.tick)
            self.assertEqual(set(frame.refractory_dwell_by_zone), set(frame.active_zone_ids))
            for zone_id, summary in frame.refractory_dwell_by_zone.items():
                self.assertEqual(summary["tick_id"], frame.tick_id)
                self.assertEqual(summary["batch_size"], 1)
                self.assertEqual(summary["cell_count"], 32)
                self.assertTrue(summary["valid"])
        self.assertNotIn("refractory_dwell_summary", vars(core.moe_cortex.columns[0].pyr))

    def test_natural_s003_positive_matches_same_state_reference(self):
        runner_path = ROOT / "reports/speech/SPEECH-004/run_experiment.py"
        spec = importlib.util.spec_from_file_location("speech004_test_runner", runner_path)
        self.assertIsNotNone(spec)
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)
        off = runner.run_arm(20261206, False)
        on = runner.run_arm(20261206, True)
        comparison = runner.compare_arms(off, on)
        self.assertTrue(comparison["initial_state_equal"], comparison)
        self.assertTrue(comparison["initial_weights_equal"], comparison)
        self.assertTrue(comparison["initial_rng_equal"], comparison)
        self.assertTrue(comparison["first_physical_tick_equal"], comparison)
        self.assertTrue(
            comparison["candidate_second_tick_matches_natural_off_reference"], comparison)
        self.assertTrue(comparison["candidate_second_tick_has_no_onset"], comparison)
        self.assertEqual(comparison["candidate_continuation_ticks"], 1)
        first = on["free_run"]["token_trace"][0]
        self.assertTrue(first["mesh_event_available"], first)
        dwell = first["adaptive_dwell"]
        self.assertEqual(dwell["continuation_reason"], "refractory_expiry_is_only_blocker")
        self.assertEqual(dwell["first_valid_event_tick"], 4)
        self.assertFalse(first["mesh_event_frames"][0]["tick_id"] ==
                         first["mesh_event_frames"][1]["tick_id"])
        continuation_row = on["tick_trace_first_adaptive_window"][1]
        self.assertTrue(continuation_row["refractory_dwell_by_zone"])
        self.assertTrue(all(row["ca_delta_mean"] > 0.1 for row in
                            continuation_row["refractory_dwell_by_zone"].values()))
        onset_flags = [row["token_event"] for row in
                       on["tick_trace_first_adaptive_window"]]
        # The runner appends one separately executed natural-reference tick
        # after the actual paired window; it is also a no-onset tick.
        self.assertEqual(onset_flags[:2], [True, False])
        self.assertTrue(all(flag is False for flag in onset_flags[1:]))

    def test_explicit_route_lock_reaches_the_refractory_continuation(self):
        runner_path = ROOT / "reports/speech/SPEECH-004/run_experiment.py"
        spec = importlib.util.spec_from_file_location("speech004_route_lock_runner", runner_path)
        self.assertIsNotNone(spec)
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)
        result = runner.run_arm(20261206, True, explicit_route_lock_ids=[0, 1])
        first_window = result["tick_trace_first_adaptive_window"]
        self.assertGreaterEqual(len(first_window), 2)
        first_window = first_window[:2]
        self.assertEqual(first_window[1]["route_lock_ids"], [0, 1])
        self.assertEqual(first_window[1]["refractory_dwell_by_zone"].keys(), {"0", "1"})

    def test_silent_continuation_finishes_without_a_second_extension(self):
        runner_path = ROOT / "reports/speech/SPEECH-004/run_experiment.py"
        spec = importlib.util.spec_from_file_location("speech004_silent_runner", runner_path)
        self.assertIsNotNone(spec)
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)
        result = runner.run_arm(20261206, True, suppress_continuation_event=True)
        first_window = result["tick_trace_first_adaptive_window"]
        self.assertGreaterEqual(len(first_window), 2, first_window)
        first_window = first_window[:2]
        self.assertTrue(first_window[1]["test_output_suppressed"])
        self.assertFalse(first_window[1]["token_event"])
        self.assertEqual(result["free_run"]["finish_reason"], "no_mesh_event")
        self.assertEqual(result["free_run"]["token_ids"], [])
        self.assertEqual(result["free_run"]["continuation_count"], 1)

    def test_continuation_exception_rolls_back_evaluation_transaction(self):
        runner_path = ROOT / "reports/speech/SPEECH-004/run_experiment.py"
        spec = importlib.util.spec_from_file_location("speech004_fault_runner", runner_path)
        self.assertIsNotNone(spec)
        runner = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runner
        spec.loader.exec_module(runner)
        result = runner.run_fault_rollback()
        self.assertIn("injected fault", result["error"] or "")
        self.assertTrue(result["continuation_mutated_state"], result)
        self.assertIs(result["continuation_token_event"], False)
        self.assertTrue(result["runtime_rollback"], result)
        self.assertTrue(result["weights_rollback"], result)
        self.assertTrue(result["rng_rollback"], result)
        self.assertTrue(result["training_active_restored"], result)

    def test_legacy_recovery_budget_does_not_stack_the_new_policy(self):
        from test_mesh_recovery_dwell import _trained_tiny_core
        core = _trained_tiny_core()
        with patch.object(IntegratedOrganism,
                          "dwell_refractory_continuation_enabled", True):
            result = core.pure_neural_generate_response(
                "What sensory signals?", max_tokens=8, use_ngrams=False,
                enable_multi_hop=False, enable_active_inference=False,
                enable_episode_chain=False, beam_width=1, branch_factor=1,
                mesh_recovery_extra_windows=1)
        self.assertTrue(result["mesh_recovery"]["enabled"])
        for row in result.get("token_evidence_trace", []):
            dwell = row.get("adaptive_dwell", {})
            self.assertNotIn("continuation_ticks", dwell)


if __name__ == "__main__":
    unittest.main()
