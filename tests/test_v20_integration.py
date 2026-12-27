"""v19.5 integration contracts on the small real cortex; no master checkpoints."""
from __future__ import annotations

import sys
import gzip
import json
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test_v19_spiking_language import tiny_core
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
from ziwago.cortex.moe_cortex import export_runtime_paths, load_runtime_paths
import ziwago.organism.flat as flat_module
from ziwago.organism.flat import SixDialogCorporaStreamer


def assert_tree_equal(case, a, b):
    if isinstance(a, torch.Tensor):
        case.assertEqual(a.dtype, b.dtype)
        case.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        case.assertEqual(set(a), set(b))
        for key in a:
            assert_tree_equal(case, a[key], b[key])
    elif isinstance(a, (list, tuple)):
        case.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_tree_equal(case, x, y)
    else:
        case.assertEqual(a, b)


class V20IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_single_clock_owner_and_token_subticks(self):
        core = tiny_core()
        core.enable_integrated_organism()
        core.step(torch.ones(64) * 0.1, 3)
        self.assertEqual(core.chemistry.tick, 3)
        self.assertEqual(core.moe_cortex.global_clock_tick, 3)
        self.assertEqual(core.chemistry.time_ms, 3.0)
        self.assertEqual(core.life.last_tick["tick"], 3)
        before = core.moe_cortex.global_clock_tick
        core._cortical_step(torch.ones(64) * 0.1)
        self.assertEqual(core.moe_cortex.global_clock_tick - before, core.life.cfg.ticks_per_token)
        self.assertFalse(core.life.migration["chemistry_reinitialized"])
        self.assertTrue(core.moe_cortex.integrated_clock_enabled)

    def test_dopamine_and_atp_price_adaptive_cortical_compute(self):
        core = tiny_core()
        life = core.life
        chemistry = core.chemistry
        chemistry.s.da = chemistry.physiology_cfg.da_tonic_target
        chemistry.s.da_phasic = 0.0
        chemistry.zone_atp.fill_(1.0)
        neutral = life.allocate_dwell_budget(core, 0.5)

        chemistry.s.da = 2.0
        chemistry.s.da_phasic = 2.0
        high_expected_value = life.allocate_dwell_budget(core, 0.5)

        chemistry.s.da = chemistry.physiology_cfg.da_tonic_target
        chemistry.s.da_phasic = 0.0
        chemistry.zone_atp.fill_(0.2)
        energy_limited = life.allocate_dwell_budget(core, 0.5)

        self.assertEqual(neutral["allocated_ticks"], 3)
        self.assertEqual(high_expected_value["allocated_ticks"], 4)
        self.assertEqual(energy_limited["allocated_ticks"], 1)
        self.assertEqual(high_expected_value["dopamine_value_multiplier"], 2.0)
        self.assertGreater(energy_limited["atp_cost_estimate_per_tick"],
                           high_expected_value["atp_cost_estimate_per_tick"])

    def test_generation_present_uses_entropy_budget_and_reports_cost(self):
        core = tiny_core()
        x = torch.ones(64) * 0.1
        before = core.moe_cortex.global_clock_tick

        out = core.life.present(core, x, dwell_value_signal=0.0)

        self.assertEqual(out.dwell_telemetry["actual_ticks"], 1)
        self.assertEqual(core.moe_cortex.global_clock_tick - before, 1)
        self.assertEqual(out.dwell_telemetry["value_signal"], 0.0)
        self.assertEqual(out.dwell_telemetry["path"], "life_present_adaptive")

    def test_language_generation_uses_pre_cortical_entropy_budget(self):
        core = tiny_core()
        for token_id in (1, 2, 3):
            core.dendritic_plateau_readout._ensure_token_col(token_id)
        core.spiking_language_loop.ensure_tokens(core.dendritic_plateau_readout.col_to_tok)
        query = torch.ones(64) / 8.0
        before = core.moe_cortex.global_clock_tick

        core._language_token_distribution(query, [], 0, use_tdr=False)

        report = core.last_token_evidence_trace[-1]["adaptive_dwell"]
        self.assertEqual(report["value_signal_source"],
                         "normalized_pre_cortical_candidate_entropy")
        self.assertGreaterEqual(report["actual_ticks"], 1)
        self.assertLessEqual(report["actual_ticks"], core.life.cfg.ticks_per_token)
        self.assertEqual(core.moe_cortex.global_clock_tick - before, report["actual_ticks"])

    def test_trained_root_generation_uses_current_integrated_path(self):
        core = tiny_core()
        core.spiking_language_loop.total_updates = 1
        ro = core.dendritic_plateau_readout
        for token in (1, 2, 3):
            ro._ensure_token_col(token)
        core.spiking_language_loop.ensure_tokens(ro.col_to_tok)

        def confident_logits(*_args, candidate_cols=None, **_kwargs):
            width = len(ro.col_to_tok) if candidate_cols is None else len(candidate_cols)
            values = torch.full((width,), -20.0)
            values[0] = 20.0
            return values

        ro.predict_next_token_logits = confident_logits
        before = core.moe_cortex.global_clock_tick
        core._language_token_distribution(torch.ones(64) / 8.0, [], 0, use_tdr=False)
        report = core.last_token_evidence_trace[-1]

        self.assertEqual(report["adaptive_dwell"]["path"], "life_present_adaptive")
        self.assertGreaterEqual(report["adaptive_dwell"]["actual_ticks"], 1)
        self.assertLessEqual(report["adaptive_dwell"]["actual_ticks"], core.life.cfg.ticks_per_token)
        self.assertEqual(core.moe_cortex.global_clock_tick - before, 1)

    def test_prepare_sequence_fast_mode_uses_single_tick_integrated_driver(self):
        core = tiny_core()
        calls = []

        def fake_fast_step(_x, concepts=None, hippocampal_learning_override=None):
            calls.append((concepts, hippocampal_learning_override))
            return SimpleNamespace(active_expert_names=["test-column"])

        with patch.object(core, "_single_tick_cortical_step", side_effect=fake_fast_step):
            core._prepare_language_sequence(torch.ones(64), [torch.ones(64)], fast=True)

        self.assertEqual(len(calls), 2)  # query pole and motor refresh
        self.assertTrue(all(override is None for _concepts, override in calls))

    def test_oasst2_cursor_resumes_inside_a_tree(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dialog_dir = Path(temp_dir) / "dialog"
            source_dir = dialog_dir / "oasst2"
            source_dir.mkdir(parents=True)
            path = source_dir / "2023-11-05_oasst2_ready.trees.jsonl.gz"
            root = {
                "lang": "en", "role": "prompter",
                "text": "What is the capital city of this country?",
                "replies": [
                    {"lang": "en", "role": "assistant",
                     "text": f"Response number {i} has enough length."}
                    for i in range(4)
                ],
            }
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps({"prompt": root}) + "\n")

            streamer = SixDialogCorporaStreamer.__new__(SixDialogCorporaStreamer)
            streamer.dialog_dir = dialog_dir
            streamer._cursors = {name: 0 for name in streamer.ALL_SOURCES}
            streamer._oasst2_pair_offset = 0
            streamer._parse_rejections = {}

            first = streamer._sample_oasst2(2)
            second = streamer._sample_oasst2(2)
            exhausted = streamer._sample_oasst2(1)

            self.assertEqual([pair[2] for pair in first], [
                "Response number 0 has enough length.",
                "Response number 1 has enough length.",
            ])
            self.assertEqual([pair[2] for pair in second], [
                "Response number 2 has enough length.",
                "Response number 3 has enough length.",
            ])
            self.assertEqual(exhausted, [])
            self.assertEqual(streamer._cursors["oasst2"], 0)
            self.assertEqual(streamer._oasst2_pair_offset, 0)

    def test_apical_cache_uses_exact_query_bytes(self):
        first = torch.zeros(64)
        second = first.clone()
        second[-1] = torch.finfo(second.dtype).tiny
        first_key = tiny_core()._language_apical_cache_key(first)
        second_key = tiny_core()._language_apical_cache_key(second)
        self.assertNotEqual(first_key, second_key)
        self.assertIsInstance(first_key[-1], bytes)

    def test_evaluation_patch_metadata_is_cached_by_class(self):
        core = tiny_core()
        cls = type(core.moe_cortex)
        flat_module._EVALUATION_PATCH_PLAN_CACHE.pop(cls, None)
        original_signature = flat_module.inspect.signature
        with patch.object(flat_module.inspect, "signature", wraps=original_signature) as signature_spy:
            first = flat_module._evaluation_patch_plan(core.moe_cortex)
            first_inspections = signature_spy.call_count
            second = flat_module._evaluation_patch_plan(core.moe_cortex)

        self.assertIs(first, second)
        self.assertGreater(first_inspections, 0)
        self.assertEqual(signature_spy.call_count, first_inspections)

    def test_restore_does_not_reactivate_removed_chemistry_path_policy(self):
        core = tiny_core()
        weights = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        core.chemistry_path_policy_weights = weights.clone()
        report = core.apply_restore_migrations()
        self.assertNotIn("chemistry_path_policy_centering", report)
        torch.testing.assert_close(core.chemistry_path_policy_weights, weights)

    def test_training_writes_weights_and_replay_credit_without_ngrams(self):
        core = tiny_core()
        core.enable_integrated_organism()
        pair = TokenizedDialogPair("lab", [1, 3], [1, 2, 3, 4, 5, 6, 7])
        report = core.train_wave_with_neuromodulator_reward([pair])
        self.assertEqual(report["dendritic_pairs_trained"], 1)
        self.assertEqual(report["physiology_blocked_pairs"], 0)
        self.assertGreater(report["spiking_token_updates"], 0)
        self.assertEqual(core.synaptic_bigram_g, {})
        self.assertEqual(core.synaptic_trigram_g, {})
        self.assertGreater(len(core.life.replay), 0)
        self.assertIn("organism", report)

    def test_sleep_closes_plasticity_and_replays_tagged_cues(self):
        core = tiny_core()
        core.enable_integrated_organism()
        pair = TokenizedDialogPair("lab", [1, 3], [1, 2, 3, 4, 5, 6, 7])
        core.train_wave_with_neuromodulator_reward([pair])
        vocab_before = list(core.dendritic_plateau_readout.col_to_tok)
        core.chemistry.request_sleep()
        self.assertEqual(core.chemistry.f_mod(), 0.0)
        blocked = core.train_wave_with_neuromodulator_reward(
            [TokenizedDialogPair("lab", [1, 3], [2, 3, 4])])
        self.assertEqual(blocked["physiology_blocked_pairs"], 1)
        self.assertEqual(blocked["dendritic_pairs_trained"], 0)
        self.assertEqual(core.dendritic_plateau_readout.col_to_tok, vocab_before)
        for _ in range(96):
            core.life.tick(core, torch.zeros(64))
        self.assertGreater(core.life.replay_events, 0)
        self.assertEqual(core.chemistry.f_mod(), 0.0)

    def test_frozen_evaluation_restores_full_state_even_on_exception(self):
        core = tiny_core()
        core.enable_integrated_organism()
        core.step(torch.ones(64) * 0.2, 5)
        before = core.export_runtime_state()
        with self.assertRaises(ValueError):
            with core.evaluation_context():
                core.step(torch.ones(64) * 0.4, 7)
                raise ValueError("probe")
        assert_tree_equal(self, before, core.export_runtime_state())

    def test_evaluation_rolls_back_late_exception_inside_organism_tick(self):
        core = tiny_core()
        core.enable_integrated_organism()
        before = core.export_runtime_state()

        # Fail after the tick has already advanced chemistry, action selection,
        # TRN and thalamic relay. The public evaluation transaction must restore
        # the complete runtime even when the exception originates mid-tick.
        with patch.object(
            core.life, "_update_limbic",
            side_effect=RuntimeError("injected late tick failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "injected late tick failure"):
                with core.evaluation_context():
                    core.life.tick(core, torch.ones(64) * 0.2)

        assert_tree_equal(self, before, core.export_runtime_state())
        self.assertEqual(core.chemistry.tick, 0)
        self.assertEqual(core.moe_cortex.global_clock_tick, 0)

    def test_generation_transaction_rolls_back_late_failure(self):
        core = tiny_core()
        readout = core.dendritic_plateau_readout
        for token_id in range(1, 17):
            readout._ensure_token_col(token_id)
        core.spiking_language_loop.ensure_tokens(readout.col_to_tok)
        before = core.export_runtime_state()
        original_distribution = core._language_token_distribution

        def fail_after_real_token_distribution(*args, **kwargs):
            original_distribution(*args, **kwargs)
            raise RuntimeError("injected decoder failure")

        with patch.object(core, "_language_token_distribution",
                          side_effect=fail_after_real_token_distribution):
            with self.assertRaisesRegex(RuntimeError, "injected decoder failure"):
                core.pure_neural_generate_response(
                    "neurons integrate sensory signals", max_tokens=4)

        assert_tree_equal(self, before, core.export_runtime_state())
        self.assertEqual(core.chemistry.tick, 0)
        self.assertEqual(core.moe_cortex.global_clock_tick, 0)

    def test_successful_generation_transaction_keeps_runtime_changes(self):
        core = tiny_core()
        before_tick = core.chemistry.tick

        def successful_stateful_generation(*_args, **_kwargs):
            core.life.present(core, torch.ones(64) * 0.2)
            core.last_ba44_syntax_trace = [{"committed_generation": True}]
            return {"pure_weight_generated_response": "sensory signals"}

        with patch.object(core, "_pure_neural_generate_response_impl",
                          side_effect=successful_stateful_generation):
            result = core.pure_neural_generate_response("neurons integrate sensory signals")

        self.assertEqual(result["pure_weight_generated_response"], "sensory signals")
        self.assertGreater(core.chemistry.tick, before_tick)
        self.assertEqual(core.last_ba44_syntax_trace, [{"committed_generation": True}])

    def test_runtime_restore_replays_next_present_identically(self):
        core = tiny_core()
        core.enable_integrated_organism()
        x = torch.ones(64) * 0.2
        snapshot = core.export_runtime_state()

        # Compare the same public dwell path on both sides of restore. Calling
        # tick() directly omits present()'s route-lock policy, so it is not an
        # equivalent reference trajectory for multi-tick awake presentation.
        core.life.present(core, x)
        expected = core.export_runtime_state()

        core.load_runtime_state(snapshot)
        core.life.present(core, x)
        assert_tree_equal(self, expected, core.export_runtime_state())

    def test_single_organism_tick_rejects_batch_before_state_mutation(self):
        core = tiny_core()
        core.enable_integrated_organism()
        before = core.export_runtime_state()

        with self.assertRaisesRegex(ValueError, "configured width"):
            core.life.tick(core, torch.ones(2, 64) * 0.2)

        assert_tree_equal(self, before, core.export_runtime_state())

    def test_core_step_advances_shared_clocks_once_per_elapsed_millisecond(self):
        core = tiny_core()
        core.enable_integrated_organism()
        before_chemistry = core.chemistry.tick
        before_cortex = core.moe_cortex.global_clock_tick

        core.step(torch.ones(64) * 0.1, dt_ms=3)

        self.assertEqual(core.chemistry.tick - before_chemistry, 3)
        self.assertEqual(core.moe_cortex.global_clock_tick - before_cortex, 3)

    def test_invalid_elapsed_time_is_rejected_before_clock_mutation(self):
        core = tiny_core()
        core.enable_integrated_organism()
        before_chemistry = core.chemistry.tick
        before_cortex = core.moe_cortex.global_clock_tick

        for dt_ms in (0, 1.5, core.life.cfg.max_step_ticks + 1):
            with self.subTest(dt_ms=dt_ms):
                with self.assertRaises(ValueError):
                    core.step(torch.ones(64) * 0.1, dt_ms=dt_ms)
                self.assertEqual(core.chemistry.tick, before_chemistry)
                self.assertEqual(core.moe_cortex.global_clock_tick, before_cortex)

    def test_dynamic_snapshot_roundtrip_covers_v20_elapsed_fields(self):
        core = tiny_core()
        core.enable_integrated_organism()
        # MetaHead's input/recurrent projections are fixed reservoir weights,
        # but still belong to a portable snapshot (including across seed changes).
        core.son_column.meta_head.w_in.fill_(0.125)
        core.son_column.meta_head.w_rec.fill_(-0.0625)
        core.step(torch.ones(64) * 0.2, 4)
        core.son_column.last_vte_best_idx = 3
        core.son_column.last_vte_logs = [{"trajectory_idx": 3, "d1_go_gate": 0.75}]
        core.son_column.last_vte_d1_go_gate = 0.75
        snapshot = core.export_language_dynamic_state()
        expected_w_in = core.son_column.meta_head.w_in.clone()
        expected_w_rec = core.son_column.meta_head.w_rec.clone()
        core.step(torch.ones(64) * 0.3, 6)
        core.son_column.meta_head.w_in.zero_()
        core.son_column.meta_head.w_rec.zero_()
        core.son_column.last_vte_best_idx = 9
        core.son_column.last_vte_logs = [{"trajectory_idx": 9, "d1_go_gate": 0.0}]
        core.son_column.last_vte_d1_go_gate = 0.0
        core.load_language_dynamic_state(snapshot)
        assert_tree_equal(self, snapshot, core.export_language_dynamic_state())
        self.assertTrue(torch.equal(core.son_column.meta_head.w_in, expected_w_in))
        self.assertTrue(torch.equal(core.son_column.meta_head.w_rec, expected_w_rec))

    def test_beam_branch_overlay_restores_same_state_as_full_snapshot(self):
        core = tiny_core()
        core.enable_integrated_organism()
        shared = core.export_language_dynamic_state(include_synapse_matrices=False)

        # Model the branch-local effects of choosing a candidate and running SON.
        core.son_column.running_thought_vec = torch.linspace(0.0, 1.0, 64)
        core.son_column.v_son = torch.linspace(-0.5, 0.5, core.son_column.n_son)
        core.son_column.r_son = torch.tanh(torch.relu(core.son_column.v_son))
        core.son_column.epistemic_drive = 0.37
        core.son_column.total_son_steps += 1
        meta = core.son_column.meta_head
        meta.trace_pre.fill_(0.31)
        meta.w_out.add_(0.02)
        core.last_arcuate_token_injections = 3
        expected = core.export_language_dynamic_state(include_synapse_matrices=False)
        fork = core.fork_language_branch_state(shared)

        # A different candidate must not leak into the stored branch.
        core.son_column.running_thought_vec.zero_()
        core.son_column.v_son.zero_()
        core.son_column.r_son.zero_()
        core.son_column.epistemic_drive = 0.91
        core.son_column.total_son_steps += 7
        meta.trace_pre.zero_()
        meta.w_out.zero_()
        core.last_arcuate_token_injections = 9

        core.load_language_branch_state(fork)
        assert_tree_equal(self, expected, core.export_language_dynamic_state(
            include_synapse_matrices=False))

    def test_selective_restore_reuses_shared_tensor_aliases(self):
        shared = torch.tensor([1.0, 2.0])
        state = SimpleNamespace(left=shared, right=shared)
        snapshot = export_runtime_paths(state, [("left",), ("right",)])
        state.left.add_(5.0)

        load_runtime_paths(state, snapshot, reuse_current_tensors=True)

        self.assertIs(state.left, state.right)
        self.assertTrue(torch.equal(state.left, torch.tensor([1.0, 2.0])))

    def test_beam_does_not_restore_state_before_first_viable_child(self):
        core = tiny_core()
        core.dendritic_plateau_readout.max_pos = 8
        core.export_language_dynamic_state = lambda **_kwargs: {}
        full_restores = []
        core.load_language_dynamic_state = lambda _state: full_restores.append("full")
        core.load_language_branch_state = lambda _state: None
        core.fork_language_branch_state = lambda _shared: {"beam_fork_version": 1}
        core._language_token_distribution = lambda *_args, **_kwargs: (
            [8, 9, 10], torch.tensor([3.0, 2.0, 1.0]),
            SimpleNamespace(active_expert_names=[], gating_weights=torch.ones(1, 1)),
            torch.zeros(64),
        )
        core.spiking_language_loop.last_spike_nonzero = True
        core._son_firing_rates_from_output = lambda _out: torch.zeros(
            core.moe_cortex.n_columns)
        core._son_prediction_errors_from_output = lambda _out: torch.zeros(
            core.moe_cortex.n_columns)
        core.moe_cortex._last_col_spikes = [
            torch.zeros(1, 32) for _ in range(core.moe_cortex.n_columns)]
        for column in core.moe_cortex.columns:
            column.dendrite.last_somatic_fep_error = 0.0
            column.dendrite.last_apical_fep_error = 0.0
        core.son_column.observe_and_reflect_step = lambda **_kwargs: SimpleNamespace(
            son_motor_stop_triggered=False, son_free_energy_F=0.0)
        core.decode_token = lambda _token_id: " token"
        core.get_vec64 = lambda _token_id: torch.zeros(64)

        core._synthesize_neural_beam_search(
            q_vec=torch.zeros(64), l5_vec=torch.zeros(64), max_tokens=1,
            beam_width=3, branch_factor=3)

        # Two sibling restores plus the final rollback; the first child starts
        # from the already-current post-distribution state.
        self.assertEqual(len(full_restores), 3)

    def test_action_credit_is_one_shot_and_signed(self):
        core = tiny_core()
        core.enable_integrated_organism()
        life = core.life
        life.action_context = torch.ones(64) * 0.1
        life.action_evidence = torch.tensor([0., 0., 0., 0., 0., 0., 1.])
        decision = None
        for _ in range(life.cfg.decision_budget_ms):
            life.tick(core, life.action_context)
            if life.action_result["committed"]:
                decision = dict(life.action_result)
                break
        self.assertIsNotNone(decision)
        self.assertEqual(decision["action"], 6)
        events_before = core.chemistry.reward_events
        first = life.settle(core, decision["decision_id"], 1.0)
        second = life.settle(core, decision["decision_id"], 1.0)
        self.assertTrue(first["consumed"])
        self.assertFalse(second["consumed"])
        self.assertEqual(core.chemistry.reward_events, events_before + 1)
        self.assertGreater(core.chemistry.s.da_phasic, 0.0)
        self.assertTrue(torch.equal(life.action_context, torch.ones(64) * 0.1))

    def test_present_fast_runs_one_complete_tick_with_plasticity_closed(self):
        core = tiny_core()
        core.enable_integrated_organism()
        life = core.life
        life.training_active = True
        calls = []

        def full_tick(_core, _x, **kwargs):
            calls.append((life.training_active, kwargs))
            return SimpleNamespace(dwell_telemetry=None)

        life.tick = full_tick
        out = life.present_fast(core, torch.ones(64) * 0.1)

        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][0], "present_fast must close plasticity during its one full tick")
        self.assertTrue(life.training_active, "the caller's training mode must be restored")
        self.assertEqual(out.dwell_telemetry["status"], "single_tick_full_path")
        self.assertEqual(out.dwell_telemetry["actual_ticks"], 1)

    def test_broadcast_and_relay_are_causal_signals(self):
        core = tiny_core()
        core.enable_integrated_organism()
        norms = []
        for _ in range(8):
            core.life.tick(core, torch.ones(64) * 0.3)
            norms.append((core.life.last_relay_norm, core.life.last_broadcast_norm))
        self.assertTrue(any(b > 0.0 for _, b in norms))
        self.assertTrue(all(r < float(torch.ones(64).norm()) for r, _ in norms))


if __name__ == "__main__":
    unittest.main()
