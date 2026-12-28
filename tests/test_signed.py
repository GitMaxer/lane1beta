"""Signed role writes use sensory directions, never a vocabulary or role ID."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ziwago.cognition.language.signed import revise_read, scope_trace, signed_drive
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


@pytest.mark.parametrize("word", ["not", "never", "NOT"])
def test_negative_spans_modifiers_and_expires_at_coordination(word):
    pieces = ["head","is",word,"very","p","but","q","and","r"]
    events = scope_trace(pieces, [0,3,4,6,8])
    assert [s for s,_,_ in events] == [1,-1,-1,1,1]


def test_nested_frame_preserves_sign_and_unwinds():
    tokens = "x , which is near y that is not p but q , is r . s".split()
    events = scope_trace(tokens, [0,2,4,5,9,11,14,16])
    assert events[4:] == [(-1,3,2), (1,3,2), (1,0,1), (1,None,0)]
    with pytest.raises(ValueError):
        scope_trace(tokens, [4,2])


def test_kernel_matches_explicit_fourth_order_association():
    # Build small tensor products explicitly, padding only for the real operator.
    rng = torch.Generator().manual_seed(887)
    x = torch.nn.functional.normalize(torch.randn(5,3,generator=rng,dtype=torch.float64), dim=1)
    w = x.new_tensor([1.,-.9,.2,0.,.3])
    phi = torch.einsum("ni,nj,nk,nl->nijkl", x,x,x,x).flatten(1)
    expected = (phi @ (phi.T @ w)) / (phi @ (phi.T @ w.abs()))
    torch.testing.assert_close(signed_drive(torch.nn.functional.pad(x,(0,61)), w), expected)


def test_cancellation_differs_from_erasure_and_is_order_independent():
    e = torch.eye(64, dtype=torch.float64)
    x = e[[1,2,1]]
    w = e.new_tensor([1.,1.,-1.])
    torch.testing.assert_close(signed_drive(x,w), e.new_tensor([0.,1.,0.]))
    torch.testing.assert_close(signed_drive(x,w.clamp_min(0)), e.new_ones(3))
    perm = [2,0,1]
    torch.testing.assert_close(signed_drive(x[perm], w[perm]), signed_drive(x,w)[perm])
    torch.testing.assert_close(signed_drive(x,w*0), w*0)
    with pytest.raises(ValueError):
        signed_drive(x, w[:2])


@pytest.mark.parametrize("intervention, lag", [("none",2), ("flat",2), ("erase",1), ("unsigned",1)])
def test_late_exclusion(intervention, lag):
    e = torch.eye(64, dtype=torch.float64)
    x = e[[0,1,2,1,0]]
    saved = x.clone()
    state = torch.get_rng_state().clone()
    report = dict(selected_lag=1, reverse=dict(addresses=[0], votes=[
        dict(lag=i, cycle=.999, alignment=1.) for i in (1,2,3)]))
    result = revise_read(x, e[1], report, [(1,None,0)]*3+[(-1,None,0)], intervention)
    torch.testing.assert_close(result,e[lag])
    assert report["selected_lag"] == lag
    assert torch.equal(saved, x) and torch.equal(state, torch.get_rng_state())


def test_no_positive_support_does_not_restore_denied_direction():
    e = torch.eye(64)
    report = dict(selected_lag=1, reverse=dict(addresses=[0], votes=[
        dict(lag=1,cycle=1.,alignment=1.)]))
    assert revise_read(e[[0,1,0]], e[1], report, [(1,None,0),(-1,None,0)]) is None
    assert report["signed"]["reason"] == "no_support" and report["selected_lag"] is None


def test_native_route_uses_one_transmission_and_excludes_terminal():
    e = torch.eye(64, dtype=torch.float64)
    raw = [0,10,11,1,12,2,13,5,0]
    words = {10:" is",11:" not",12:" but",13:"."}
    core = SimpleNamespace(
        QUERY_PREPARATION_MODES=Flat.QUERY_PREPARATION_MODES,
        compute_clause_attractor_poles=Mock(return_value=[e[6]]),
        encode_text=lambda p: p, decode_token=lambda i: words.get(i, " x"),
        clause_content_ids=lambda seq: [t for t in seq if t not in words],
        _language_concept_labels=lambda _: [], get_vec64=lambda i: e[i],
        multiscale_basis=e[1:3], reciprocal_context=e[10],
        _transmit_temporal_vector=Mock(side_effect=lambda x: x),
        _prepare_language_sequence=Mock())
    stats = {}
    q, poles, _ = Flat._prepare_language_query(
        core, raw, e[6], query_preparation_mode="signed", successor_report=stats)
    assert poles[0] is q and core._prepare_language_sequence.call_args.args[0] is q
    assert stats["selected_lag"] == 2 and stats["signed"]["before"] == 1
    torch.testing.assert_close(core._transmit_temporal_vector.call_args.args[0], e[2])
    core.compute_clause_attractor_poles.return_value = [e[6], e[7]]
    Flat._prepare_language_query(core, raw, e[6], query_preparation_mode="signed",
                                 successor_report=stats)
    assert stats["status"] == "multiple_poles"
    core._transmit_temporal_vector.assert_called_once()
