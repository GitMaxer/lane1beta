"""Mechanism and route tests, independent of the evaluation text and labels."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.successor_trace import (
    CONTEXT_GAIN, RIDGE, WINDOW, recall_successor, successor_query,
)
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


@pytest.mark.parametrize("shift", [False, True])
def test_online_update_matches_direct_ridge_without_writing_terminal_cue(shift):
    rng = torch.Generator().manual_seed(420)
    x = F.normalize(torch.randn(16, 64, dtype=torch.float64, generator=rng), dim=1)
    x[-1] = x[3]
    saved = x.clone()
    state = torch.get_rng_state().clone()
    out, info = recall_successor(x, shift_values=shift)
    keys, values = x[:-2], x[1:-1]
    if shift:
        values = values.roll(-1, 0)
    inv_cue = torch.linalg.solve(keys.T @ keys + RIDGE*torch.eye(64, dtype=x.dtype), x[-1])
    expected = values.T @ (keys @ inv_cue)
    torch.testing.assert_close(out, F.normalize(expected, dim=0), rtol=1e-10, atol=1e-10)
    assert info["familiarity"] == pytest.approx(1 - RIDGE * (x[-1] @ inv_cue).item())
    assert info["writes"] == len(x)-2
    assert torch.equal(x, saved) and torch.equal(state, torch.get_rng_state())


def test_independent_swap_question_and_intervention_have_different_effects():
    e = torch.eye(64)
    def read(scene, key, shift=False):
        result, info = recall_successor(e[scene + [key]], shift_values=shift)
        assert info["status"] == "recalled"
        return result
    scene = [0, 1, 2, 3, 4]
    torch.testing.assert_close(read(scene, 0), e[1])
    torch.testing.assert_close(read(scene, 2), e[3])
    torch.testing.assert_close(read([0,3,2,1,4], 0), e[3])
    torch.testing.assert_close(read(scene, 0, True), e[2])
    torch.testing.assert_close(read(scene, 0), e[1])


def test_no_self_link_no_confident_read_for_contradictory_successors():
    e = torch.eye(64)
    for indices, status in [([0,1,2], "unfamiliar"), ([0,1,1], "unfamiliar"),
                            ([0,1,0,2,0], "weak_read")]:
        result, report = recall_successor(e[indices])
        assert result is None and report["status"] == status


@pytest.mark.parametrize("bad", [
    torch.zeros(3,64), torch.ones(3,64, dtype=torch.int64), torch.ones(4,63),
    torch.ones(2,64), torch.ones(WINDOW+1,64), torch.full((3,64), float("nan")),
    torch.full((3,64), float("inf")),
])
def test_invalid_stream_fails_closed(bad):
    with pytest.raises(ValueError):
        recall_successor(bad)


def stub(ids, poles):
    e = torch.eye(64)
    return SimpleNamespace(
        QUERY_PREPARATION_MODES=Flat.QUERY_PREPARATION_MODES,
        compute_clause_attractor_poles=Mock(return_value=poles),
        encode_text=lambda _: ids, clause_content_ids=lambda seq: seq,
        _language_concept_labels=lambda _: ["source"],
        get_vec64=lambda i: e[i],
        _transmit_temporal_vector=Mock(side_effect=lambda v: v),
        _prepare_language_sequence=Mock(return_value="prepared"))


def test_preparation_motor_and_decoder_share_the_new_pole_only_when_enabled():
    e = torch.eye(64)
    core = stub([1, 2, 3, 1], [e[0]])
    base, _, _ = Flat._prepare_language_query(core, "unused", e[0])
    torch.testing.assert_close(base, e[0])
    core._transmit_temporal_vector.assert_not_called()
    report = {}
    q, poles, result = Flat._prepare_language_query(
        core, "unused", e[0], query_preparation_mode="successor", successor_report=report)
    expected = F.normalize(e[2] + CONTEXT_GAIN * e[0], dim=0)
    torch.testing.assert_close(q, expected)
    assert poles[0] is q and Flat._decoder_query(q, poles) is q
    assert result == "prepared" and report["status"] == "recalled"
    first, motor_source = core._prepare_language_sequence.call_args.args
    assert first is q and motor_source[0] is q
    core._transmit_temporal_vector.assert_called_once()


@pytest.mark.parametrize("ids, count, reason", [
    ([1, 2, 1], 2, "multiple_poles"), ([1, 2], 1, "short"), ([1, 2, 3], 1, "unfamiliar")])
def test_ineligible_queries_keep_native_route(ids, count, reason):
    e = torch.eye(64)
    poles = list(e[:count])
    core = stub(ids, poles)
    report = {}
    q, actual, _ = Flat._prepare_language_query(
        core, "unused", e[0], query_preparation_mode="successor", successor_report=report)
    assert report["status"] == reason and q is poles[0] and len(actual) == count
    core._transmit_temporal_vector.assert_not_called()


def test_bounded_stream_and_silent_transmission_preserve_input():
    native = torch.eye(64)[7]
    core = stub([], [native])
    core._transmit_temporal_vector.side_effect = torch.zeros_like
    chosen, info = successor_query(core, [0]*10 + [1]*60 + [4,5,4], native)
    assert chosen is native and info["status"] == "silent_transmission"
    assert info["writes"] == WINDOW-2 and info["truncated"] == 73-WINDOW
