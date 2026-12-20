from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from test_v19_spiking_language import tiny_core
from ziwago.app.data import TokenizedDialogPair
from ziwago.cortex.moe_cortex import load_runtime_tree
from ziwago.organism.integrated import IntegrationConfig


def _assert_tree_equal(left, right, path="root"):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), f"tensor mismatch at {path}"
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), f"keys mismatch at {path}"
        for key in left:
            _assert_tree_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), f"length mismatch at {path}"
        for index, (a, b) in enumerate(zip(left, right)):
            _assert_tree_equal(a, b, f"{path}[{index}]")
    else:
        assert left == right, f"value mismatch at {path}: {left!r} != {right!r}"


def _encoded_object_attributes(value, class_name):
    if isinstance(value, dict):
        if value.get("__object__", "").endswith(f":{class_name}"):
            return value["attributes"]
        for nested in value.values():
            found = _encoded_object_attributes(nested, class_name)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _encoded_object_attributes(nested, class_name)
            if found is not None:
                return found
    return None


def _evaluate_candidate(core, parent_state, candidate):
    core.load_language_dynamic_state(parent_state)
    output = core.life.tick(core, candidate)
    return (
        output.combined_spikes.clone(),
        output.gating_weights.clone(),
        core.export_language_dynamic_state(),
    )


def test_two_candidate_branch_order_restores_column_state_and_next_step():
    torch.set_num_threads(1)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    core.learning_enabled = False
    core.life.learning_enabled = False
    parent_state = core.export_language_dynamic_state()
    candidates = {
        "first": torch.full((64,), 0.1),
        "second": torch.full((64,), 0.7),
    }

    forward_order = {
        name: _evaluate_candidate(core, parent_state, candidates[name])
        for name in ("first", "second")
    }
    reverse_order = {
        name: _evaluate_candidate(core, parent_state, candidates[name])
        for name in ("second", "first")
    }

    for name in ("first", "second"):
        _assert_tree_equal(forward_order[name], reverse_order[name])


def test_neural_beam_phrase_boundary_is_branch_local_and_consumed_once():
    torch.set_num_threads(1)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    core.learning_enabled = False
    core.life.learning_enabled = False
    core.eos_token_id = 31
    core.decode_token = lambda token_id: "." if int(token_id) == 7 else "x"
    core.spiking_language_loop.last_spike_nonzero = True

    from types import SimpleNamespace
    token_moe = SimpleNamespace(
        active_expert_names=("column-0",), gating_weights=torch.ones(1))
    core._son_firing_rates_from_output = lambda _out: torch.zeros(2)
    core._son_prediction_errors_from_output = lambda _out: torch.zeros(2)
    core.son_column.observe_and_reflect_step = lambda **_kwargs: SimpleNamespace(
        son_free_energy_F=0.0)

    def controlled_distribution(_q_vec, _role_state_ids, _position):
        # Model the physical tick which consumes any pending FO event before
        # returning the next synthetic decoder distribution.
        core.life.tick(core, torch.full((64,), 0.1))
        core.spiking_language_loop.last_spike_nonzero = True
        return ([7, 8], torch.tensor([2.0, 1.0]),
                token_moe, torch.zeros(64))

    core._language_token_distribution = controlled_distribution
    beams = core._synthesize_neural_beam_search(
        q_vec=torch.zeros(64), l5_vec=torch.zeros(64), max_tokens=1,
        beam_width=2, branch_factor=2)
    assert {beam["role_state_ids"][0] for beam in beams} == {7, 8}

    observed = {}
    for beam in beams:
        token_id = int(beam["role_state_ids"][0])
        core.load_language_branch_state(beam["dynamic_state"])
        assert core.life.fo._boundary_pending is (token_id == 7)
        core.life.tick(core, torch.full((64,), 0.1))
        observed[token_id] = (
            bool(core.life.fo.telemetry["boundary_burst"]),
            int(core.life.fo.telemetry["boundary_markers"]),
            bool(core.life.fo._boundary_pending),
        )

    assert observed[7] == (True, 1, False)
    assert observed[8] == (False, 0, False)


def test_language_snapshot_restores_recurrent_resource_without_integrated_clock():
    torch.set_num_threads(1)
    core = tiny_core()
    column = core.moe_cortex.columns[0]
    core.moe_cortex.integrated_clock_enabled = False
    column._vol_eject = torch.zeros(column.zcfg.n_neurons)
    before = column.w_rec.u_syn.clone()
    state = core.export_language_dynamic_state()

    column.w_rec.u_syn.add_(0.25)
    core.load_language_dynamic_state(state)

    assert torch.equal(column.w_rec.u_syn, before)


def test_light_beam_snapshot_restores_u_syn_and_eligibility():
    torch.set_num_threads(1)
    core = tiny_core()
    core.moe_cortex.integrated_clock_enabled = False
    synapse = core.moe_cortex.columns[0].w_rec
    before_u = synapse.u_syn.clone()
    before_eligibility = synapse.eligibility.clone()
    state = core.export_language_dynamic_state(include_synapse_matrices=False)

    synapse.u_syn.add_(0.25)
    synapse.eligibility.add_(0.5)
    core.load_language_dynamic_state(state)

    torch.testing.assert_close(synapse.u_syn, before_u)
    torch.testing.assert_close(synapse.eligibility, before_eligibility)


def test_runtime_restore_skips_noop_tensor_copy_but_restores_changed_values():
    current = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    equal_snapshot = current.clone()
    initial_version = current._version

    restored = load_runtime_tree(
        current, equal_snapshot, _reuse_current_tensors=True)

    assert restored is current
    assert current._version == initial_version

    changed_snapshot = equal_snapshot + 1.0
    restored = load_runtime_tree(
        current, changed_snapshot, _reuse_current_tensors=True)

    assert restored is current
    torch.testing.assert_close(current, changed_snapshot)
    assert current._version > initial_version


def test_light_beam_snapshot_restores_homeostatic_inhibitory_weights():
    torch.set_num_threads(1)
    core = tiny_core()
    core.moe_cortex.integrated_clock_enabled = False
    column = core.moe_cortex.columns[0]
    before_pv = column.w_pv_in.clone()
    before_sst = column.w_sst_in.clone()
    before_soma_current = column.pyr.last_i_inh_soma.clone()
    before_apical_current = column.pyr.last_i_inh_apical.clone()
    state = core.export_language_dynamic_state(include_synapse_matrices=False)

    column.w_pv_in.add_(0.125)
    column.w_sst_in.add_(0.25)
    column.pyr.last_i_inh_soma.add_(0.375)
    column.pyr.last_i_inh_apical.add_(0.625)
    core.load_language_dynamic_state(state)

    torch.testing.assert_close(column.w_pv_in, before_pv)
    torch.testing.assert_close(column.w_sst_in, before_sst)
    torch.testing.assert_close(column.pyr.last_i_inh_soma, before_soma_current)
    torch.testing.assert_close(column.pyr.last_i_inh_apical, before_apical_current)


def test_evaluation_context_rolls_back_after_exception_and_blocks_homeostatic_weights():
    torch.set_num_threads(1)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    synapse = core.moe_cortex.columns[0].w_rec
    before_runtime = core.export_runtime_state()
    before_slow = synapse.w_slow.clone()
    before_u = synapse.u_syn.clone()
    before_da = float(core.chemistry.s.da)
    before_v = core.moe_cortex.columns[0].pyr.v_s.clone()

    with pytest.raises(RuntimeError, match="injected evaluation failure"):
        with core.evaluation_context():
            report = synapse.homeostatic_scale(sigma_factor=1.2)
            assert report["status"] == "blocked_learning_disabled"
            synapse.u_syn.add_(0.2)
            core.chemistry.s.da = min(2.0, before_da + 0.1)
            core.moe_cortex.columns[0].pyr.v_s.add_(1.0)
            raise RuntimeError("injected evaluation failure")

    torch.testing.assert_close(synapse.w_slow, before_slow)
    torch.testing.assert_close(synapse.u_syn, before_u)
    torch.testing.assert_close(core.moe_cortex.columns[0].pyr.v_s, before_v)
    assert float(core.chemistry.s.da) == pytest.approx(before_da)
    _assert_tree_equal(before_runtime, core.export_runtime_state())


def test_evaluation_context_restores_transient_synaptic_eligibility_without_false_alarm():
    torch.set_num_threads(1)
    core = tiny_core()
    synapse = core.moe_cortex.columns[0].w_rec
    before = synapse.eligibility.clone()

    # Eligibility is a dynamic learning trace, not a durable weight. A cortical
    # tick may transiently advance it during read-only evaluation; that update
    # must be isolated and rolled back without aborting the evaluation.
    with core.evaluation_context():
        synapse.eligibility.add_(0.25)

    torch.testing.assert_close(synapse.eligibility, before)


def test_evaluation_context_allows_integrated_cortical_tick_and_restores_traces():
    torch.set_num_threads(1)
    core = tiny_core()
    synapse = core.moe_cortex.columns[0].w_fb
    before = synapse.eligibility.clone()

    with core.evaluation_context():
        core._cortical_step(torch.zeros(64))

    torch.testing.assert_close(synapse.eligibility, before)


def test_evaluation_context_reports_path_of_mutated_aliased_large_tensor():
    torch.set_num_threads(1)
    core = tiny_core()
    core.evaluation_diagnostic_weight = torch.zeros(512, 512)
    before = core.evaluation_diagnostic_weight.clone()

    with pytest.raises(
            RuntimeError,
            match=r"disk-backed rollback restored.*"
                  r"\$runtime\.core\.evaluation_diagnostic_weight.*shape=\(512, 512\)"):
        with core.evaluation_context():
            core.evaluation_diagnostic_weight.add_(1.0)
            raise RuntimeError("injected failure after large-tensor mutation")
    torch.testing.assert_close(core.evaluation_diagnostic_weight, before)


def test_legacy_runtime_restore_preserves_constructor_fields_missing_from_checkpoint():
    core = tiny_core()
    snapshot = core.export_runtime_state()
    core.scco_new_runtime_field = {"owner": "current architecture"}
    snapshot["core"].pop("scco_new_runtime_field", None)

    core.load_runtime_state(snapshot)

    assert core.scco_new_runtime_field == {"owner": "current architecture"}


def test_streamer_cursors_roundtrip_and_legacy_snapshot_preserves_live_cursor():
    class CursorStub:
        def __init__(self, value):
            self.value = value

        def export_cursor_state(self):
            return {"version": 1, "cursor": self.value}

        def load_cursor_state(self, state):
            self.value = dict(state)

    source = tiny_core()
    source.dialog_streamer = CursorStub({"oasst2": 14, "personamem": 7})
    snapshot = source.export_runtime_state()

    restored = tiny_core()
    restored.dialog_streamer = CursorStub({})
    restored.load_runtime_state(snapshot)
    assert restored.dialog_streamer.value == {
        "version": 1, "cursor": {"oasst2": 14, "personamem": 7}}

    legacy = dict(snapshot)
    legacy.pop("dialog_streamer_state")
    restored.dialog_streamer.value = {"live": "unchanged"}
    restored.load_runtime_state(legacy)
    assert restored.dialog_streamer.value == {"live": "unchanged"}


def test_serialized_runtime_checkpoint_preserves_weight_fingerprint(tmp_path):
    from test_organism_load import state_fingerprint

    source = tiny_core()
    with torch.no_grad():
        source.moe_cortex.columns[0].w_rec.w_slow.add_(0.03125)
        source.spiking_language_loop.w_projector.add_(0.0078125)
    snapshot = source.export_runtime_state()
    before = state_fingerprint(snapshot)
    checkpoint_path = tmp_path / "scco00-runtime.pt"
    torch.save(snapshot, checkpoint_path)
    serialized = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    restored = tiny_core()
    restored.load_runtime_state(serialized)

    assert state_fingerprint(restored.export_runtime_state()) == before


def test_continuation_beam_uses_absolute_response_positions():
    torch.set_num_threads(1)
    core = tiny_core()
    token_output = SimpleNamespace(
        active_expert_names=[], gating_weights=torch.ones(2),
        zone_spikes=torch.zeros(2, 1, 32),
        zone_prediction_error=torch.zeros(2),
    )
    positions = []

    def distribution(q_vec, prefix, position):
        positions.append(position)
        # The beam correctly stops on an eventless temporal decoder. This
        # positional probe stubs the distribution, so declare that it emitted
        # a mesh event instead of inheriting tiny_core()'s silent default.
        core.spiking_language_loop.last_spike_nonzero = True
        return [17], torch.tensor([1.0]), token_output, torch.ones(64)

    core._language_token_distribution = distribution
    core.decode_token = lambda token_id: "word"
    core.get_vec64 = lambda token_id: torch.ones(64)
    with patch.object(
        core.son_column, "observe_and_reflect_step",
        return_value=SimpleNamespace(son_motor_stop_triggered=False, son_free_energy_F=0.0),
    ):
        core._synthesize_neural_beam_search(
            q_vec=torch.ones(64), l5_vec=torch.ones(64), max_tokens=2,
            beam_width=1, branch_factor=1, initial_role_state_ids=[1, 2, 3])

    assert positions == [3, 4]


def test_vte_commit_restores_selected_beam_state_without_overwriting_vte_count():
    core = tiny_core()
    core.son_column.total_vte_simulations = 17
    restored = []
    core.load_language_branch_state = lambda state: restored.append(state)
    selected_state = {"branch": "chosen"}

    committed = core._restore_selected_beam_state(2, {1: {"branch": "other"},
                                                       2: selected_state})

    assert committed is True
    assert restored == [selected_state]
    assert core.son_column.total_vte_simulations == 17
    assert core._restore_selected_beam_state(3, {2: selected_state}) is False


def test_second_sentence_continuation_commits_its_dynamic_state():
    core = tiny_core()
    restored = []
    core.load_language_branch_state = lambda state: restored.append(state)
    state = {"beam": "continuation"}

    token_ids = core._commit_continuation_beam({
        "out_ids": [31, 32], "dynamic_state": state,
    })

    assert token_ids == [31, 32]
    assert restored == [state]
    assert core._commit_continuation_beam({"out_ids": []}) == []


def test_training_report_distinguishes_observed_partial_and_complete_pair_paths():
    core = tiny_core()
    core.last_chemistry_actuation = {}
    core._episodic_language_votes = lambda *_args, **_kwargs: ({}, "missing")
    core._language_token_components = lambda *_args, **_kwargs: (
        {"spiking": torch.zeros(64)},
        SimpleNamespace(combined_spikes=torch.zeros((1, 32)), active_expert_ids=[]),
        torch.zeros(64), [],
    )
    core.life.record_credit = lambda *_args, **_kwargs: False
    pair = TokenizedDialogPair("scco_fixture", [1, 3], [1, 2])

    full = core.train_wave_with_neuromodulator_reward(
        [pair], training_modules=["onset"])
    assert full["pair_training_statuses"][0]["training_status"] == "fully_trained"
    assert full["pair_training_status_counts"]["fully_trained"] == 1

    partial = core.train_wave_with_neuromodulator_reward(
        [pair], training_modules=["onset", "hippocampus"])
    status = partial["pair_training_statuses"][0]
    assert status["training_status"] == "partially_trained"
    assert status["completed_modules"] == ["onset"]
    assert core.language_memory_records[-1]["training_status"] == "partially_trained"

    observed = core.train_wave_with_neuromodulator_reward(
        [pair], training_modules=["hippocampus"])
    assert observed["pair_training_statuses"][0]["training_status"] == "observed"


def test_beam_factor_two_is_independent_of_candidate_iteration_order():
    torch.set_num_threads(1)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    core.learning_enabled = False
    core.life.learning_enabled = False
    core_state = core.export_language_dynamic_state()
    token_output = SimpleNamespace(
        active_expert_names=["Col0_SYNTAX_BA44", "Col1_LEXICAL_SEMANTICS"],
        gating_weights=torch.tensor([0.6, 0.4]),
        zone_spikes=torch.zeros(2, 1, 32),
        zone_prediction_error=torch.zeros(2),
    )
    core._language_token_distribution = lambda q, prefix, pos: (
        [0, 1], torch.tensor([1.0, 0.9]), token_output, torch.ones(64))
    barrier = core.moe_cortex.discrete_pc_barrier
    args = dict(
        q_vec=torch.ones(64),
        l5_vec=torch.ones(64),
        max_tokens=2,
        beam_width=2,
        branch_factor=2,
    )

    with patch.object(
        barrier, "evaluate_discrete_pin_and_stranger_check",
        return_value={"stranger_check_triggered": False},
    ):
        forward = core._synthesize_neural_beam_search(**args)
        _assert_tree_equal(core_state, core.export_language_dynamic_state())

        original_argsort = torch.argsort

        def reverse_candidate_iteration(values, *positional, **kwargs):
            ordered = original_argsort(values, *positional, **kwargs)
            return ordered.flip(0) if values.numel() == 2 else ordered

        with patch.object(torch, "argsort", side_effect=reverse_candidate_iteration):
            reverse = core._synthesize_neural_beam_search(**args)

    _assert_tree_equal(forward, reverse)
    _assert_tree_equal(core_state, core.export_language_dynamic_state())


def test_beam_snapshot_keeps_vsa_episode_index_shared_and_out_of_snapshot():
    torch.set_num_threads(1)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    dht = core.life.hippo.episodic.vsa_dht
    dht.episodes_vsa[7] = (((1,) * dht.n_blocks,) * dht.n_shards, 0.5)

    snapshot = core.export_language_dynamic_state()
    episodic_state = _encoded_object_attributes(
        snapshot["organism"]["values"][0], "Hippocampus")

    assert episodic_state is not None
    assert "vsa_dht" not in episodic_state

    indexed_episodes = dict(dht.episodes_vsa)
    core.life.tick(core, torch.ones(core.moe_cortex.n_in))
    assert dht.episodes_vsa == indexed_episodes

    dht.next_ep_id = 8
    core.load_language_dynamic_state(snapshot)

    assert core.life.hippo.episodic.vsa_dht is dht
    assert dht.next_ep_id == 8
    assert 7 in dht.episodes_vsa
