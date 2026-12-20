"""Numerical contracts for calibrating and reading sensory detail traces."""

from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.detail_trace import (
    calibrate,
    commit,
    fit_timing,
    read,
    stage,
)


def _calibration():
    width = 4
    rows = torch.zeros(2, 2, width + 2, 64, dtype=torch.float32)
    rows[:, :, :width, 12] = 1.0
    # Crossed interventions: condition A changes site 0; condition B changes
    # site 1. The final two vectors are the same request suffix in every row.
    rows[1, :, 0, 0] = 1.0
    rows[:, 1, 1, 1] = 1.0
    request = torch.zeros(2, 64)
    request[0, 3] = 1.0
    request[1, 4] = 1.0
    rows[:, :, width:] = request
    phase = {"rms": torch.tensor([0.0, 0.0, 1.0, 1.0])}
    return rows, phase


def _basis():
    rows, phase = _calibration()
    return calibrate(rows, phase)


def test_calibrate_finds_two_independent_silent_sites_and_request():
    rows, phase = _calibration()
    basis = calibrate(rows, phase)

    assert torch.equal(basis["sites"], torch.tensor([[1., 0, 0, 0], [0, 1., 0, 0]]))
    assert basis["request"].shape == (64,)
    assert basis["request"].dtype == torch.float32
    torch.testing.assert_close(basis["request"].norm(), torch.tensor(1.0))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_calibrate_rejects_nonfinite_observations(bad):
    rows, phase = _calibration()
    rows[0, 0, 0, 0] = bad
    with pytest.raises(ValueError):
        calibrate(rows, phase)


def test_calibrate_rejects_inconsistent_request_suffix_and_unsilent_site():
    rows, phase = _calibration()
    rows[1, 1, -1, 6] = 1.0
    with pytest.raises(ValueError, match="request"):
        calibrate(rows, phase)

    rows, phase = _calibration()
    phase["rms"][0] = 1.0
    with pytest.raises(ValueError):
        calibrate(rows, phase)


def test_stage_requires_extension_and_matches_request_suffix():
    basis = _basis()
    vectors = torch.zeros(7, 64)
    vectors[1, 0] = 1.0
    vectors[2, 1] = 1.0
    vectors[5, 3] = 1.0
    vectors[6, 4] = 1.0

    staged = stage(vectors, 1, basis)
    assert staged.shape == (3, 64)
    assert staged[0].count_nonzero() > 0
    assert staged[1].count_nonzero() > 0
    assert staged[2].count_nonzero() > 0
    assert stage(vectors[:5], 1, basis).count_nonzero() == 0
    assert stage(vectors, -1, basis).count_nonzero() == 0


def test_stage_changes_only_the_intervened_site_field():
    basis = _basis()
    vectors = torch.zeros(7, 64)
    vectors[1, 0] = 1.0
    vectors[2, 1] = 1.0
    vectors[5, 3] = 1.0
    vectors[6, 4] = 1.0
    original = stage(vectors, 1, basis)

    changed = vectors.clone()
    changed[1, 0] = 0.0
    changed[1, 5] = 1.0
    changed_stage = stage(changed, 1, basis)

    assert not torch.equal(original[1], changed_stage[1])
    torch.testing.assert_close(original[2], changed_stage[2])
    torch.testing.assert_close(original[0], changed_stage[0])


def test_learned_interference_floor_preserves_match_and_rejects_background():
    rows,phase=_calibration()
    basis=calibrate(rows,phase)
    sample=rows[1,1]
    request=basis["request"]
    noise=torch.zeros_like(request)
    noise[30]=1
    noise=torch.nn.functional.normalize(noise-request*(request@noise),dim=0)
    wrong=dict(basis,request=0.25*request+(1-0.25**2)**0.5*noise)
    assert stage(sample,0,wrong).any()
    assert not stage(sample,0,dict(wrong,floor=torch.tensor(0.3))).any()
    torch.testing.assert_close(stage(sample,0,dict(basis,floor=torch.tensor(0.3))),stage(sample,0,basis))


def test_sum_pool_preserves_relative_winner_addresses_and_ignores_recurrence():
    pending=torch.randn(3,64,generator=torch.Generator().manual_seed(7))
    mass=torch.arange(1,129,dtype=torch.float32)
    source=torch.zeros(128,dtype=torch.long)
    source[64:]=-2
    observed=commit(pending,[_frame(mass,source)],pooling="sum")
    expected=pending.norm(dim=1,keepdim=True)*torch.nn.functional.normalize(
        pending*(1+mass[:64]/mass[:64].sum()),dim=1)
    torch.testing.assert_close(observed,expected)
    assert not torch.equal(observed,commit(pending,[_frame(mass.flip(0),source)],pooling="sum"))
    assert not commit(pending,[_frame(mass,torch.full_like(source,-2))],pooling="sum").any()


def _frame(activity, source):
    return SimpleNamespace(mesh_activity=activity.reshape(1, -1),
                           mesh_final_source=source.reshape(1, -1))


def test_commit_ignores_silent_and_recurrent_sources_and_tracks_postactivity():
    pending = torch.zeros(3, 64)
    pending[0, 0] = 1.0
    pending[1, 1] = 1.0
    pending[2, 2] = 1.0
    # A single active coordinate would lose its scale upon normalization.
    pending[:, 12] = 1.0
    activity = torch.arange(1, 129, dtype=torch.float32)
    source = torch.full((128,), -1, dtype=torch.long)
    source[:64] = -2  # recurrent activity is not a zonal event winner

    assert commit(pending, [_frame(activity, source)]).count_nonzero() == 0
    assert commit(torch.zeros_like(pending), [_frame(activity, source)]).count_nonzero() == 0

    source[:64] = 0
    first = commit(pending, [_frame(activity, source)])
    permuted = commit(pending, [_frame(activity.roll(1), source)])
    assert first.count_nonzero() > 0
    assert not torch.equal(first, permuted)


def test_fit_timing_and_read_separate_the_three_temporal_fields():
    generator = torch.Generator().manual_seed(31)
    features = torch.randn(12, 516, generator=generator)
    features[:, :128] += torch.arange(12, dtype=torch.float32)[:, None] / 8
    labels = torch.zeros(12, 3, dtype=torch.bool)
    labels[:4, 0] = True
    labels[4:8, 1] = True
    labels[8:, 2] = True
    gate = fit_timing(features, labels, ridge=0.1)

    assert gate.shape == (129, 3)
    assert gate.dtype == torch.float32
    assert torch.isfinite(gate).all()
    trace = torch.zeros(3, 64)
    trace[0, 0] = 1.0
    trace[1, 1] = 2.0
    trace[2, 2] = 3.0
    read_gate = torch.zeros(129, 3)
    read_gate[-1] = torch.tensor([1.0, 0.0, 0.0])
    retrieved = read(features[0], trace, read_gate)
    assert retrieved.shape == (192,)
    assert retrieved[:64].count_nonzero() > 0
    assert retrieved[64:].count_nonzero() == 0


def test_fit_timing_rejects_ambiguous_evidence_and_read_checks_shapes():
    features = torch.randn(6, 516)
    labels = torch.zeros(6, 3, dtype=torch.bool)
    labels[:3, 0] = True
    labels[3:, 1] = True
    labels[0, 2] = True
    with pytest.raises(ValueError):
        fit_timing(features, labels, ridge=0.1)
    with pytest.raises(ValueError):
        read(features[0], torch.zeros(2, 64), torch.zeros(129, 3))

