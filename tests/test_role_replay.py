"""Readout-only role replay controls and role reversal validation."""

from dataclasses import dataclass

import pytest
import torch

from tools.probe_voice_roles import validate, view


@dataclass(frozen=True)
class FrozenFrame:
    tick_id: int
    mesh_activity: torch.Tensor
    mesh_final_source: torch.Tensor
    spikes_by_zone: torch.Tensor
    zone_afferents: torch.Tensor


def _frames():
    return (
        FrozenFrame(
            tick_id=10,
            mesh_activity=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
            mesh_final_source=torch.tensor([[0, 0, 1, -2]]),
            spikes_by_zone=torch.tensor([[[1.0, 1.0, 0.0, 0.0]],
                                         [[0.0, 0.0, 1.0, 0.0]]]),
            zone_afferents=torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]]),
        ),
        FrozenFrame(
            tick_id=11,
            mesh_activity=torch.tensor([[5.0, 6.0, 7.0, 8.0]]),
            mesh_final_source=torch.tensor([[1, -1, 1, 0]]),
            spikes_by_zone=torch.tensor([[[0.0, 0.0, 0.0, 1.0]],
                                         [[1.0, 0.0, 1.0, 0.0]]]),
            zone_afferents=torch.tensor([[[5.0, 6.0]], [[7.0, 8.0]]]),
        ),
    )


def _encode(text):
    return text.split()


def _valid_rows():
    return [
        {"pair": "train-ab", "split": "train", "prompt": "A chose B",
         "answer": "A", "foil": "B"},
        {"pair": "train-ab", "split": "train", "prompt": "B chose A",
         "answer": "B", "foil": "A"},
        {"pair": "train-cd", "split": "train", "prompt": "C chose D",
         "answer": "C", "foil": "D"},
        {"pair": "train-cd", "split": "train", "prompt": "D chose C",
         "answer": "D", "foil": "C"},
        {"pair": "heldout-ac", "split": "heldout", "prompt": "A chose C",
         "answer": "A", "foil": "C"},
        {"pair": "heldout-ac", "split": "heldout", "prompt": "C chose A",
         "answer": "C", "foil": "A"},
    ]


def test_validate_accepts_balanced_reversals_with_train_supported_heldout_names():
    assert validate(_valid_rows(), _encode) is None


@pytest.mark.parametrize("mutation", ["duplicate_prompt", "foil", "split", "order",
                                       "bpe_multiset", "first_token", "leakage", "unsupported"])
def test_validate_rejects_invalid_role_pairs(mutation):
    rows = _valid_rows()
    encode = _encode
    if mutation == "duplicate_prompt":
        rows[-1]["prompt"] = rows[0]["prompt"]
    elif mutation == "foil":
        rows[1]["foil"] = "C"
    elif mutation == "split":
        rows[1]["split"] = "heldout"
    elif mutation == "order":
        rows[1]["prompt"] = "A chose B"
    elif mutation == "bpe_multiset":
        rows[1]["prompt"] = "B selected A"
    elif mutation == "first_token":
        rows[1]["answer"] = "A alias"
        rows[0]["foil"] = "A alias"
        rows[1]["foil"] = "A"
        encode = lambda text: ["A", "alias"] if text == "A alias" else _encode(text)
    elif mutation == "leakage":
        rows[-2]["pair"] = "train-ab"
    elif mutation == "unsupported":
        rows[-2]["answer"] = "E"
        rows[-2]["foil"] = "C"
        rows[-1]["answer"] = "C"
        rows[-1]["foil"] = "E"

    with pytest.raises(ValueError):
        validate(rows, encode)


def test_self_view_is_identity_and_preserves_frozen_frames():
    frames = _frames()

    result = view(frames, "self")

    assert result is frames
    assert all(actual is original for actual, original in zip(result, frames, strict=True))


def test_address_view_shifts_mesh_address_but_preserves_event_mass_sources_and_afferents():
    frames = _frames()
    result = view(frames, "addresses")

    for before, after in zip(frames, result, strict=True):
        torch.testing.assert_close(after.mesh_activity, before.mesh_activity.roll(1, -1))
        torch.testing.assert_close(after.mesh_final_source,
                                   before.mesh_final_source.roll(1, -1))
        # A cyclic address shift changes locations but preserves activity mass
        # per physical tick and the multiset/count of source labels.
        torch.testing.assert_close(after.mesh_activity.sum(-1), before.mesh_activity.sum(-1))
        assert torch.equal(after.mesh_final_source.sort(-1).values,
                           before.mesh_final_source.sort(-1).values)
        assert torch.equal(after.spikes_by_zone, before.spikes_by_zone)
        assert torch.equal(after.zone_afferents, before.zone_afferents)
        assert after.tick_id == before.tick_id
        assert after is not before


def test_time_view_reverses_complete_packets_while_retaining_physical_tick_labels():
    frames = _frames()

    result = view(frames, "time")

    assert tuple(frame.tick_id for frame in result) == tuple(frame.tick_id for frame in frames)
    for index, frame in enumerate(result):
        source = frames[-1 - index]
        assert frame.tick_id == frames[index].tick_id
        torch.testing.assert_close(frame.mesh_activity, source.mesh_activity)
        assert torch.equal(frame.mesh_final_source, source.mesh_final_source)
        assert torch.equal(frame.spikes_by_zone, source.spikes_by_zone)
        assert torch.equal(frame.zone_afferents, source.zone_afferents)
        assert frame is not source


def test_view_rejects_unknown_intervention():
    with pytest.raises(ValueError, match="unknown"):
        view(_frames(), "unknown")
