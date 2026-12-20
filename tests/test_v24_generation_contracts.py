"""Focused regression contracts for v20 iteration 24 generation findings."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.evaluation.gates import _measure_surprise


def _fake_beam(core, values: torch.Tensor, prefix: list[int]):
    ordinary_token = 9001
    eos_token = int(core.eos_token_id)
    core.last_token_evidence_trace = []
    core.get_vec64 = lambda _token: torch.ones(64) / 8.0
    output = SimpleNamespace(
        active_expert_names=["tiny"],
        gating_weights=torch.zeros(len(core.moe_cortex.columns)),
    )

    def distribution(_q, actual_prefix, position):
        core.spiking_language_loop.last_spike_nonzero = True
        core.last_token_evidence_trace.append({
            "position": int(position), "prefix": list(actual_prefix),
            "mesh_event_available": True, "decision_status": "decoder_event_available",
            "argmax_token_id": ordinary_token, "decision": {
                "status": "unselected_distribution", "selected_token_id": None,
                "branch_token_ids": [], "surface_token_ids": [], "committed": False,
            },
        })
        return [ordinary_token, eos_token], values.clone(), output, torch.zeros(64)

    with patch.object(core, "_language_token_distribution", side_effect=distribution), \
            patch.object(core, "_son_firing_rates_from_output", return_value=torch.zeros(1)), \
            patch.object(core, "_son_prediction_errors_from_output", return_value=torch.zeros(1)), \
            patch.object(core, "_mark_fo_phrase_boundary", return_value=False), \
            patch.object(core.son_column, "observe_and_reflect_step",
                         return_value=SimpleNamespace(son_free_energy_F=0.0)):
        return core._synthesize_neural_beam_search(
            q_vec=torch.ones(64) / 8.0, l5_vec=torch.zeros(64),
            initial_role_state_ids=list(prefix), max_tokens=1,
            beam_width=1, branch_factor=2)


def test_branch_evidence_records_are_independent_of_sibling_decisions():
    core = tiny_core()
    shared_ledger = {
        "position": 0, "prefix": [], "decision": {
            "status": "unselected_distribution", "selected_token_id": None,
            "branch_token_ids": [], "surface_token_ids": [], "committed": False,
        },
    }
    branch_a = core._token_decision_record(
        shared_ledger, selected_token_id=10, branch_token_ids=[10],
        status="selected_by_search", surface_token_ids=[10])
    branch_b = core._token_decision_record(
        shared_ledger, selected_token_id=11, branch_token_ids=[11],
        status="selected_by_search", surface_token_ids=[11])

    assert branch_a["decision"]["selected_token_id"] == 10
    assert branch_b["decision"]["selected_token_id"] == 11
    assert shared_ledger["decision"]["selected_token_id"] is None
    assert branch_a is not branch_b
    assert branch_a["decision"] is not branch_b["decision"]


def test_active_path_can_outrank_completed_eos_and_score_ignores_old_prefix():
    core = tiny_core()
    logits = torch.tensor([-0.1, -2.0])
    no_prefix = _fake_beam(core, logits, [])[0]
    long_prefix = _fake_beam(core, logits, [1, 2, 3, 4])[0]

    assert no_prefix["finish_reason"] == "token_budget"
    assert no_prefix["completion_success"] is False
    assert no_prefix["out_ids"] == [9001]
    assert long_prefix["finish_reason"] == "token_budget"
    assert abs(no_prefix["normalized_score"] - long_prefix["normalized_score"]) < 1e-6
    assert long_prefix["decision_count"] == 1

    decision = long_prefix["evidence_trace"][-1]["decision"]
    assert decision["selected_token_id"] == 9001
    assert decision["surface_token_ids"] == [9001]
    assert not decision["committed"]
    core._commit_token_evidence_trace(long_prefix["evidence_trace"])
    assert core.last_token_evidence_trace[-1]["decision"]["committed"]


def test_finite_large_negative_logits_are_not_discarded_by_absolute_cutoff():
    core = tiny_core()
    result = _fake_beam(core, torch.tensor([-1_000_001.0, -1_000_002.0]), [])[0]
    assert result["decision_count"] == 1
    assert result["out_ids"] == [9001]
    assert result["finish_reason"] == "token_budget"


def test_mesh_logits_reject_nonfinite_and_width_mismatch():
    core = tiny_core()
    core.spiking_language_loop.ensure_tokens([10, 11])
    core.tdr_enabled = False
    core.ba44_syntax_enabled = False
    core.last_token_evidence_trace = []
    core.last_chemistry_actuation = {}
    out = SimpleNamespace(spike_count_window=torch.zeros(1), dwell_telemetry={})
    decoder_width = len(core.spiking_language_loop.token_ids)
    invalid_rows = [
        (torch.zeros(decoder_width + 1), "invalid_logits_shape"),
        (torch.full((decoder_width,), float("nan")), "non_finite_logits"),
    ]

    for bad_logits, expected_status in invalid_rows:
        with patch.object(core, "_episodic_language_votes", return_value=({}, "disabled")), \
                patch.object(core, "_language_token_components",
                             return_value=({"mesh_decoder": bad_logits}, out,
                                           torch.zeros(64), {})):
            token_ids, logits, _, _ = core._language_token_distribution(
                torch.ones(64) / 8.0, [], 0, use_tdr=False)
        assert token_ids == []
        assert logits.numel() == 0
        assert core.last_token_evidence_trace[-1]["decision_status"] == expected_status


def test_teacher_forced_reports_eventless_steps_without_fake_argmax():
    core = tiny_core()
    target_id = 9002
    core.spiking_language_loop.ensure_tokens([target_id])
    core.eos_token_id = 9900  # keep EOS outside this tiny decoder vocabulary
    prepare_calls = []

    def encode(text):
        return [target_id] if text == "reference" else [5]

    def prepare(*_args, **kwargs):
        prepare_calls.append(dict(kwargs))
        return torch.ones(64) / 8.0, [], SimpleNamespace()

    def eventless_distribution(*_args, **_kwargs):
        core.spiking_language_loop.last_spike_nonzero = False
        core.last_token_evidence_trace.append({
            "mesh_event_available": False, "decision_status": "no_mesh_event",
            "channels": {}, "tdr": {},
        })
        return [target_id], torch.tensor([2.0]), SimpleNamespace(
            combined_spikes=torch.zeros(1)), torch.zeros(64)

    with patch.object(core, "encode_text", side_effect=encode), \
            patch.object(core, "compute_stimulus_vec64", return_value=torch.ones(64) / 8.0), \
            patch.object(core, "_prepare_language_query", side_effect=prepare), \
            patch.object(core, "_language_token_distribution", side_effect=eventless_distribution):
        result = core.teacher_forced_likelihood("prompt", "reference")

    assert result["available"] is True
    assert result["scored_token_count"] == 0
    assert result["eventless_token_count"] == 1
    assert result["event_coverage"] == 0.0
    assert result["mean_nll"] is None
    assert result["top1_accuracy"] is None
    assert result["predicted_token_ids"] == [None]
    assert result["token_rank_trace"][0]["target_in_dendritic_bank"] is False
    assert prepare_calls[0]["fast"] is True
    assert prepare_calls[0]["use_ngrams"] is False


def test_empty_vte_candidate_is_silent_and_does_not_use_fallback_token():
    core = tiny_core()
    query = torch.ones(64) / 8.0
    with patch.object(core, "compute_stimulus_vec64", side_effect=AssertionError("must not encode empty candidate")):
        vector = core._language_vte_candidate_vector(query, [])
    assert torch.count_nonzero(vector) == 0


def test_empty_continuation_still_restores_eos_only_branch_state():
    core = tiny_core()
    core.last_token_evidence_trace = [{"decision": {
        "status": "selected_by_search", "selected_token_id": core.eos_token_id,
        "branch_token_ids": [core.eos_token_id], "surface_token_ids": [],
        "committed": False,
    }}]
    state = core.export_language_dynamic_state(include_synapse_matrices=False)
    core.last_token_evidence_trace = []

    assert core._commit_continuation_beam({"out_ids": [], "dynamic_state": state}) == []
    decision = core.last_token_evidence_trace[-1]["decision"]
    assert decision["selected_token_id"] == core.eos_token_id
    assert decision["committed"] is True


def test_surprise_gate_uses_scored_events_and_reports_target_coverage():
    organism = SimpleNamespace(teacher_forced_likelihood=lambda *_args: {
        "available": True, "nll_sum": 2.0, "token_errors": 1,
        "token_count": 4, "target_token_count": 4, "scored_token_count": 2,
    })
    score, detail = _measure_surprise(
        organism, [{"prompt": "q", "reference": "r"}], [])
    assert score == 1.0
    assert detail["scored_token_count"] == 2
    assert detail["event_coverage"] == 0.5

    eventless = SimpleNamespace(teacher_forced_likelihood=lambda *_args: {
        "available": True, "nll_sum": 0.0, "token_errors": 0,
        "token_count": 4, "target_token_count": 4, "scored_token_count": 0,
    })
    unavailable, eventless_detail = _measure_surprise(
        eventless, [{"prompt": "q", "reference": "r"}], [])
    assert unavailable is None
    assert eventless_detail["reason"].startswith("no mesh events")
