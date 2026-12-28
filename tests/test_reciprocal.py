"""Reciprocal role selection on anonymous orthogonal sensory streams."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ziwago.cognition.language.multiscale import recall_multiscale
from ziwago.cognition.language.reciprocal import (
    fit_head_context, recall_reciprocal, reciprocal_query,
)
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


@pytest.fixture
def axes():
    return torch.eye(64, dtype=torch.float64)


def scene(e, cue=0, left=1, right=2):
    # Both values occur twice. The following directly attached owner is 4.
    ids = [0,5,right,4,6,left,7,5,left,4,6,right,8,cue]
    return (e[ids], e[1:3], [float(i in (0,6)) for i in range(len(ids)-1)],
            [i in (2,4,8,10) for i in range(len(ids)-1)])


@pytest.mark.parametrize("cue", [0, 7])
@pytest.mark.parametrize("left,right", [(1,2), (2,1)])
def test_roles_and_permutations(axes, cue, left, right):
    x, basis, heads, joined = scene(axes, cue, left, right)
    saved = x.clone()
    state = torch.get_rng_state().clone()
    a, fwd = recall_multiscale(x, basis)
    b, report = recall_reciprocal(x, basis, heads, joined)
    torch.testing.assert_close(a, axes[right if cue == 0 else left])
    torch.testing.assert_close(b, axes[left if cue == 0 else right])
    assert fwd["scales"] == report["scales"]
    reverse = report["reverse"]
    assert reverse["reason"] == "reassigned"
    assert (reverse["before"], report["selected_lag"]) == (2,5)
    assert reverse["votes"][0]["owner"] == (3 if cue == 0 else 9)
    assert reverse["votes"][1]["owner"] == (0 if cue == 0 else 6)
    assert torch.equal(x, saved) and torch.equal(state, torch.get_rng_state())


def test_independent_controls(axes):
    args = scene(axes)
    _, b = recall_reciprocal(*args)
    result, c = recall_reciprocal(*args, intervention="shift")
    torch.testing.assert_close(result, axes[2])
    assert c["reverse"]["reason"] == "no_cycle"
    for u,v in zip(b["reverse"]["votes"], c["reverse"]["votes"], strict=True):
        assert u["mass"] == v["mass"] and u["owner"] == v["owner"]
    result, d = recall_reciprocal(*args, intervention="past_only")
    torch.testing.assert_close(result, axes[2])
    assert d["reverse"]["votes"][0]["owner"] == 0
    assert b["scales"] == c["scales"] == d["scales"]


def test_repeated_values_at_different_occurrences(axes):
    x,basis,heads,joined = scene(axes, left=1, right=1)
    result, trace = recall_reciprocal(x,basis,heads,joined)
    assert trace["selected_lag"] == 5
    torch.testing.assert_close(result, axes[1])


@pytest.mark.parametrize("terminal, reason", [(12, "missing_key"), (5, "ambiguous_key")])
def test_unresolved_cue_preserves_forward_read(axes, terminal, reason):
    args = scene(axes, terminal)
    expected, old = recall_multiscale(*args[:2])
    actual, trace = recall_reciprocal(*args)
    torch.testing.assert_close(actual, expected)
    assert trace["selected_lag"] == old["selected_lag"]
    assert trace["reverse"]["reason"] == reason and not trace["reverse"]["votes"]


def test_orthogonal_change_of_coordinates(axes):
    x,basis,heads,joined = scene(axes)
    rng = torch.Generator().manual_seed(938)
    matrix = torch.linalg.qr(torch.randn(64,64, generator=rng, dtype=axes.dtype)).Q
    result, report = recall_reciprocal(x @ matrix, basis @ matrix, heads, joined)
    torch.testing.assert_close(result, axes[1] @ matrix)
    assert report["selected_lag"] == 5


def test_direct_association_has_priority_over_subsequent_contact(axes):
    x = axes[[0,1,3,2,4,0]]
    out, info = recall_reciprocal(x, axes[1:3], [1,0,0,0,0], [False,True,False,True,False])
    torch.testing.assert_close(out, axes[1])
    assert info["reverse"]["reason"] == "confirmed"


def test_invalid_context_or_contact_rejected(axes):
    x,basis,heads,joined = scene(axes)
    with pytest.raises(ValueError):
        recall_reciprocal(x,basis,heads,joined, intervention="other")
    with pytest.raises(ValueError):
        recall_reciprocal(x,basis,heads[:-1],joined)
    with pytest.raises(ValueError):
        recall_reciprocal(x,basis,heads,joined[:-1]+[True])
    with pytest.raises(ValueError):
        recall_reciprocal(x,basis,[float("nan")]+heads[1:],joined)


def test_train_context_and_native_transmission(axes):
    ids = [0,10,5,11,2,4,11,6,1,11,8,0]
    core = SimpleNamespace(
        QUERY_PREPARATION_MODES=Flat.QUERY_PREPARATION_MODES,
        compute_clause_attractor_poles=Mock(return_value=[axes[9]]),
        encode_text=lambda values: values,
        clause_content_ids=lambda seq: [t for t in seq if t not in (10,11)],
        _language_concept_labels=lambda _: [], get_vec64=lambda i: axes[i],
        multiscale_basis=axes[1:3], _transmit_temporal_vector=Mock(side_effect=lambda x: x),
        _prepare_language_sequence=Mock())
    for bad in [[], [[]], [[5,10,4]], [[5,10,5,10,5]]]:
        with pytest.raises(ValueError):
            fit_head_context(core, bad)
    with pytest.raises(ValueError, match="reciprocal_context"):
        reciprocal_query(core, ids, axes[9])
    core.reciprocal_context = fit_head_context(core, [[7,10,1,7], [8,10,2,8]])
    torch.testing.assert_close(core.reciprocal_context, axes[10])
    stats = {}
    q, poles, _ = Flat._prepare_language_query(
        core, ids, axes[9], query_preparation_mode="reciprocal", successor_report=stats)
    assert poles[0] is q and core._prepare_language_sequence.call_args.args[0] is q
    assert stats["selected_lag"] == 5
    torch.testing.assert_close(core._transmit_temporal_vector.call_args.args[0], axes[1])
    assert stats["reverse"]["heads"][-1] == 0 and not stats["reverse"]["joined"][-1]
    core.compute_clause_attractor_poles.return_value = [axes[8], axes[9]]
    _, poles, _ = Flat._prepare_language_query(
        core, ids, axes[9], query_preparation_mode="reciprocal", successor_report=stats)
    assert len(poles) == 2 and stats["status"] == "multiple_poles"
    short, info = reciprocal_query(core, [0,10,1], axes[9])
    assert info["status"] == "short" and torch.equal(short, axes[9])
    core._transmit_temporal_vector.assert_called_once()
