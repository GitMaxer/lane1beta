"""Mechanism checks independent of the text, answer vocabulary and benchmark."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.multiscale import (
    MAX_LAG, fit_contrast_basis, multiscale_query, recall_multiscale,
)
from ziwago.cognition.language.successor_trace import (
    CONTEXT_GAIN, RIDGE, WINDOW, recall_successor,
)
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


@pytest.mark.parametrize("lag", range(1, MAX_LAG+1))
def test_lag_matches_direct_solve_for_correlated_keys(lag):
    rng = torch.Generator().manual_seed(971)
    vectors = F.normalize(torch.randn(23, 64, dtype=torch.float64, generator=rng), dim=1)
    vectors[-1] = vectors[2]
    result, info = recall_successor(vectors, lag=lag)
    keys = vectors[:-(lag+1)]
    values = vectors[lag:-1]
    # Direct dual least-squares solution, independent of the online recursion.
    alpha = torch.linalg.solve(keys @ keys.T + RIDGE*torch.eye(len(keys), dtype=keys.dtype),
                               keys @ vectors[-1])
    target = values.T @ alpha
    torch.testing.assert_close(result, F.normalize(target, dim=0), rtol=1e-10, atol=1e-10)
    assert info["writes"] == len(keys)
    assert info["familiarity"] == pytest.approx((alpha @ keys @ vectors[-1]).item())
    assert info["coherence"] == pytest.approx(target.norm().item())


@pytest.mark.parametrize("lag", [0, -1, True, 1.5, 3])
def test_invalid_delays_do_not_write_the_terminal_cue(lag):
    with pytest.raises(ValueError):
        recall_successor(torch.eye(64)[:4], lag=lag)


@pytest.mark.parametrize("lag", range(1, MAX_LAG+1))
def test_first_resonant_delay_wins_for_each_gap(lag):
    e = torch.eye(64, dtype=torch.float64)
    x = e[[0, *range(3, 3+lag-1), 1, 2, 0]]
    saved = x.clone()
    state = torch.get_rng_state().clone()
    out, info = recall_multiscale(x, e[1:3])
    torch.testing.assert_close(out, e[1])
    assert info["selection"] == "contrast" and info["selected_lag"] == lag
    assert len(info["scales"]) == min(MAX_LAG, lag+1)
    assert torch.equal(saved, x) and torch.equal(state, torch.get_rng_state())


def test_independent_lags_under_swaps_and_rotation():
    e = torch.eye(64, dtype=torch.float64)
    for left, right in [(1, 2), (2, 1)]:
        stream = [10, 4, left, 11, 5, 6, 7, right, 12]
        for cue, target, delay in [(10, left, 2), (11, right, 4)]:
            x = e[stream+[cue]]
            result, info = recall_multiscale(x, e[1:3])
            assert info["selected_lag"] == delay
            torch.testing.assert_close(result, e[target])
    # Isolate coordinate rotation from which keys and values were written.
    x = e[[0, 3, 2, 0]]
    out, info = recall_multiscale(x, e[2:3], rotate=True)
    torch.testing.assert_close(out, e[3])
    assert info["selected_lag"] == 1 and info["rotated"]


def test_outside_bank_reverts_to_one_step_and_novel_cue_stays_unread():
    e = torch.eye(64, dtype=torch.float64)
    x = e[[0, *range(2, 2+MAX_LAG), 1, 0]]
    result, info = recall_multiscale(x, e[1:2])
    assert info["selection"] == "fallback" and info["selected_lag"] == 1
    torch.testing.assert_close(result, recall_successor(x)[0])
    x[-1] = e[40]
    result, info = recall_multiscale(x, e[1:2])
    assert result is None and info["selected_lag"] is None and info["status"] == "unfamiliar"


def test_fit_uses_only_varying_components_and_is_order_invariant():
    e = torch.eye(64)
    core = SimpleNamespace(encode_text=lambda x: x, get_vec64=lambda i: e[i])
    pairs = [([9, 0, 8], [9, 1, 8]), ([12, 3], [12, 4])]
    axes = fit_contrast_basis(core, pairs)
    reversed_axes = fit_contrast_basis(core, [(b, a) for a, b in reversed(pairs)])
    assert axes.shape == (2, 64)
    torch.testing.assert_close(axes.T @ axes, reversed_axes.T @ reversed_axes)
    assert torch.count_nonzero(axes[:, [8, 9, 12]]) == 0
    for invalid in [[], [([0], [0])], [([1], [1, 2])]]:
        with pytest.raises(ValueError):
            fit_contrast_basis(core, invalid)


@pytest.mark.parametrize("invalid", [None, torch.eye(64), torch.zeros(1, 64, dtype=torch.float64),
                                     torch.full((1, 64), torch.nan, dtype=torch.float64)])
def test_bad_calibration_refused(invalid):
    with pytest.raises(ValueError, match="multiscale_basis"):
        recall_multiscale(torch.eye(64)[[1, 2, 1]], invalid)


def test_one_transmission_before_motor_and_decoding_no_change_to_multi_pole():
    e = torch.eye(64)
    core = SimpleNamespace(
        QUERY_PREPARATION_MODES=Flat.QUERY_PREPARATION_MODES,
        compute_clause_attractor_poles=Mock(return_value=[e[6]]),
        encode_text=lambda _: [0, 3, 1, 0], clause_content_ids=lambda seq: seq,
        _language_concept_labels=lambda _: [], get_vec64=lambda i: e[i],
        multiscale_basis=e[1:2].double(),
        _transmit_temporal_vector=Mock(side_effect=lambda x: x),
        _prepare_language_sequence=Mock())
    stats = {}
    q, poles, _ = Flat._prepare_language_query(
        core, "", e[6], query_preparation_mode="multiscale", successor_report=stats)
    torch.testing.assert_close(q, F.normalize(e[1] + CONTEXT_GAIN * e[6], dim=0))
    assert stats["selected_lag"] == 2 and poles[0] is q
    assert Flat._decoder_query(q, poles) is q
    assert core._prepare_language_sequence.call_args.args[0] is q
    core.compute_clause_attractor_poles.return_value = [e[6], e[7]]
    _, poles, _ = Flat._prepare_language_query(
        core, "", e[6], query_preparation_mode="multiscale", successor_report=stats)
    assert stats["status"] == "multiple_poles" and len(poles) == 2
    core._transmit_temporal_vector.assert_called_once()
    native = e[4]
    result, info = multiscale_query(core, [0,1], native)
    assert result is native and info["status"] == "short"
    result, info = multiscale_query(core, [0, 1] + [4]*(WINDOW-1) + [0], native)
    assert result is native and info["truncated"] == 2
