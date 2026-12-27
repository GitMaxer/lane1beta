"""CPU regressions: VTE comparison uses native score, not rounded telemetry."""
from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch

from test_v19_spiking_language import tiny_core
from test_v22_beam_state_isolation import _assert_tree_equal
from ziwago.cortex.son_reflection import SONReflectiveColumn


def _receipt(son):
    return (son.total_vte_simulations, son.last_vte_best_idx,
            copy.deepcopy(son.last_vte_logs), son.last_vte_d1_go_gate)


def _evaluate(son, conflicts=(0.00001, 0.0)):
    q = torch.eye(64)[0]
    return son.evaluate_vte_inner_speech_trajectories(q, [
        ("first", [1], q, 0.0, conflicts[0]),
        ("second", [2], q, 0.0, conflicts[1]),
    ])


def test_vte_argmin_uses_raw_energy_not_rounded_diagnostic():
    son = SONReflectiveColumn(n_son_neurons=16)
    idx, logs = _evaluate(son)
    assert idx == 1
    assert logs[0]["son_free_energy_F"] == logs[1]["son_free_energy_F"]
    assert logs[1]["son_free_energy_F_raw"] < logs[0]["son_free_energy_F_raw"]
    assert [row["d1_go_gate"] > 0 for row in logs] == [False, True]
    # True mathematical ties still choose the first candidate.
    idx, logs = _evaluate(son, (0.0, 0.0))
    assert idx == 0
    assert [row["d1_go_gate"] > 0 for row in logs] == [True, False]


@pytest.mark.parametrize("invalid_idx", [-1, 2, 0.9, True])
def test_invalid_explicit_vte_selection_cannot_corrupt_previous_receipt(invalid_idx):
    son = SONReflectiveColumn(n_son_neurons=16)
    _evaluate(son)
    before = _receipt(son)
    with pytest.raises((TypeError, ValueError)):
        son.note_vte_selection(invalid_idx)
    assert _receipt(son) == before


def test_vte_initial_minimum_has_no_artificial_finite_ceiling():
    son = SONReflectiveColumn(n_son_neurons=16)
    idx, logs = _evaluate(son, (1e11, 0.9e11))
    assert idx == 1
    assert logs[1]["son_free_energy_F_raw"] > 1e9


def test_vte_receipt_is_part_of_dynamic_and_branch_snapshots():
    core = tiny_core()
    _evaluate(core.son_column, (0.0, 0.1))
    before = _receipt(core.son_column)
    shared = core.export_language_dynamic_state(include_synapse_matrices=False)
    _evaluate(core.son_column, (0.1, 0.0))
    child_receipt = _receipt(core.son_column)
    child = core.fork_language_branch_state(shared)
    core.load_language_dynamic_state(shared)
    assert _receipt(core.son_column) == before
    core.load_language_branch_state(child)
    assert _receipt(core.son_column) == child_receipt


def test_selected_branch_commit_preserves_new_receipt_and_commits_branch_state():
    core = tiny_core()
    _evaluate(core.son_column, (0.0, 0.1))
    core.son_column.running_thought_vec.fill_(0.25)
    branch = core.export_language_dynamic_state(include_synapse_matrices=False)
    _evaluate(core.son_column, (0.1, 0.0))
    core.son_column.running_thought_vec.fill_(0.75)
    expected_receipt = _receipt(core.son_column)
    assert core._restore_selected_beam_state(1, {1: branch})
    assert _receipt(core.son_column) == expected_receipt
    assert torch.equal(core.son_column.running_thought_vec, torch.full((64,), 0.25))


def _initialized_core():
    core = tiny_core()
    core._neuromod_reference = dict(core._raw_neuromod_gains())
    for token_id in range(1, 17):
        core.dendritic_plateau_readout._ensure_token_col(token_id)
    core.spiking_language_loop.ensure_tokens(core.dendritic_plateau_readout.col_to_tok)
    return core


def _controlled_beams(core, supports, scores):
    """Use actual selective snapshots; isolate VTE comparison from token search."""
    def search(**kwargs):
        shared = core.export_language_dynamic_state(include_synapse_matrices=False)
        result = []
        for idx, (support, score) in enumerate(zip(supports, scores)):
            core.load_language_dynamic_state(shared)
            core.son_column.running_thought_vec.fill_(0.25 + 0.25 * idx)
            result.append({
                "out_ids": [idx + 1], "completion_success": False,
                "stopped_by_son": False, "mean_syn_support": support,
                "normalized_score": score, "finish_reason": "token_budget_exhausted",
                "dynamic_state": core.fork_language_branch_state(shared),
                "decision_count": 1,
            })
        core.load_language_dynamic_state(shared)
        return result
    return search


@pytest.mark.parametrize("supports,scores,expected", [
    ((1.0, 1.00001), (-1.0, -1.0), 1),
    ((1.0, 1.0), (-1.0, -0.9999999), 1),
    ((1.0, 1.0), (-1.0, -1.0), 0),  # exact native tie
])
def test_production_generation_commits_unrounded_combined_winner(supports, scores, expected):
    core = _initialized_core()
    with patch.object(core, "_language_vte_candidate_vector", side_effect=lambda q, ids: q), \
            patch.object(core, "_synthesize_neural_beam_search", side_effect=_controlled_beams(core, supports, scores)):
        report = core.pure_neural_generate_response("neurons integrate sensory signals",
                                                    max_tokens=1, beam_width=2, branch_factor=2)
    assert report["selected_beam_idx"] == expected
    assert report["selected_surface_token_ids"] == [expected + 1]
    logs = report["vte_beams_evaluated"]
    if expected == 1:
        assert logs[1]["combined_selection_score_raw"] < logs[0]["combined_selection_score_raw"]
    else:
        assert logs[1]["combined_selection_score_raw"] == logs[0]["combined_selection_score_raw"]
    assert [row["d1_go_gate"] > 0 for row in logs] == [idx == expected for idx in range(2)]
    assert core.son_column.last_vte_best_idx == expected
    assert core.son_column.last_vte_logs == logs
    assert core.son_column.last_vte_d1_go_gate == logs[expected]["d1_go_gate"]
    assert torch.equal(core.son_column.running_thought_vec, torch.full((64,), 0.25 + 0.25 * expected))


def test_generation_failure_after_vte_restores_complete_previous_receipt():
    core = _initialized_core()
    _evaluate(core.son_column, (0.0, 0.1))
    before = core.export_runtime_state()
    old_receipt = _receipt(core.son_column)
    with patch.object(core, "_build_response_passport", side_effect=RuntimeError("failure after actual VTE")):
        with pytest.raises(RuntimeError, match="failure after actual VTE"):
            core.pure_neural_generate_response("neurons integrate sensory signals", max_tokens=1)
    assert _receipt(core.son_column) == old_receipt
    _assert_tree_equal(before, core.export_runtime_state())
