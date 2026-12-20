"""Finite-difference checks for the scalable event local adjoint."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.scalable_events import local_credit
from ziwago.cognition.language.role_product import fit_product


def _loop(bins):
    loop = CoincidenceLanguageLoop(
        SimpleNamespace(n_columns=2, neurons_per_column=128, n_in=64), seed=31)
    loop.temporal_bins = bins
    # Keep normalization away from zero and finite-difference kinks.
    g = torch.Generator().manual_seed(807 + bins)
    loop.mesh_vector_encoder.copy_(torch.randn(loop.mesh_vector_encoder.shape, generator=g) * .03)
    loop.temporal_encoder.copy_(torch.randn(loop.temporal_encoder.shape, generator=g) * .04)
    return loop


def _frames(ticks=7):
    g = torch.Generator().manual_seed(117)
    out = []
    for t in range(ticks):
        activity = torch.rand(1, 128, generator=g) + .2
        source = torch.full((1, 128), -1, dtype=torch.long)
        source[0, :48] = 0
        source[0, 48:96] = 1
        source[0, 96:112] = -2
        aff = torch.randn(2, 1, 64, generator=g)
        spikes = torch.zeros(2, 1, 128)
        spikes[0, 0, :8] = 1
        spikes[1, 0, 64:72] = 1
        out.append(SimpleNamespace(tick_id=t + 1, mesh_activity=activity,
                                   mesh_final_source=source,
                                   zone_afferents=aff, spikes_by_zone=spikes))
    return out


@pytest.mark.parametrize("ticks", [3, 7])
@pytest.mark.parametrize("onset", [False, True])
@pytest.mark.parametrize("code", [None, "role-product", "scene-continuity"])
def test_local_credit_matches_fixed_history_source_finite_difference(ticks, onset, code):
    loop = _loop(4)
    if code:
        loop.select_onset_code(code)
        x = torch.randn(8, 2, 64, generator=torch.Generator().manual_seed(606))
        loop.role_basis = fit_product(x)
    if code=="scene-continuity":
        loop.partner_trace.copy_(F.normalize(torch.linspace(-.4,.9,128),dim=0))
        loop.partner_gate=torch.linspace(-.03,.03,129,dtype=torch.float64)
        loop.partner_gate[-1]=.5
    gen = torch.Generator().manual_seed(91)
    frames = _frames(ticks)
    previous = torch.linspace(-.8, 1.1, 64)
    out = SimpleNamespace(zone_event_frames=frames, language_onset=onset)
    credit = torch.randn(loop.d_features, generator=gen) * .03
    def objective():
        loop.last_features[64:128].copy_(previous)
        return loop.cortical_features(out).dot(credit)

    loop.last_features[64:128].copy_(previous)
    loop.predict(out, [])
    latent, rate, direct, binding = local_credit(loop, frames, previous, onset, credit)
    if code and onset:
        assert torch.count_nonzero(latent) == 0
        assert torch.count_nonzero(direct) > 0
    E, T = loop.mesh_vector_encoder, loop.temporal_encoder
    dv = loop._temporal_bin_credit_to_ticks(latent @ T.T, ticks)
    rate_ticks = loop._temporal_bin_credit_to_ticks(
        rate[:, None] * loop.last_mesh_population_bins.sign() * loop.rate_feature_scale / 128, ticks)
    dE = binding + loop.last_mesh_population_ticks.T @ dv
    dT = loop.last_mesh_vector_bins.T @ latent
    dA = direct + dv @ E.T + rate_ticks
    # Differentiate the real production feature map, keeping winners and history fixed.
    for params, grad in (([E],dE), ([T],dT), ([f.mesh_activity for f in frames],dA)):
        direction = torch.randn(grad.shape,generator=gen)
        direction = F.normalize(direction.flatten(),dim=0).view_as(grad)
        expected = (grad*direction).sum()
        original = [p.clone() for p in params]
        eps = .004
        def at(scale):
            for p, base, part in zip(params, original, direction.chunk(len(params)), strict=True):
                p.copy_(base + scale*part)
            return objective()
        actual = (at(eps)-at(-eps))/(2*eps)
        at(0.)
        torch.testing.assert_close(actual,expected,rtol=.01,atol=2e-6)


def test_role_product_onset_direct_credit_matches_A_derivative_without_population_path():
    loop = _loop(4)
    loop.select_onset_code("role-product")
    x = torch.randn(8, 2, 64, generator=torch.Generator().manual_seed(606))
    loop.role_basis = fit_product(x)
    frames = _frames(5)
    previous = torch.zeros(64)
    out = SimpleNamespace(zone_event_frames=frames, language_onset=True)
    credit = torch.zeros(516)
    credit[384:512] = torch.linspace(-.7, .9, 128)

    loop.predict(out, [])
    latent, rate, direct, binding = local_credit(loop, frames, previous, True, credit)
    assert torch.count_nonzero(latent) == 0
    assert torch.count_nonzero(direct) > 0
    assert torch.count_nonzero(rate) == 0
    assert torch.count_nonzero(binding) == 0

    E = loop.mesh_vector_encoder
    dA = direct
    direction = F.normalize(torch.randn(dA.shape, generator=torch.Generator().manual_seed(23)), dim=0)
    expected = (dA * direction).sum()
    original = [f.mesh_activity.clone() for f in frames]

    def objective(scale):
        for frame, base, part in zip(frames, original, direction.chunk(len(frames)), strict=True):
            frame.mesh_activity.copy_(base + scale * part)
        loop.last_features[64:128].zero_()
        return loop.cortical_features(out).dot(credit)

    eps = .004
    actual = (objective(eps) - objective(-eps)) / (2 * eps)
    objective(0.)
    torch.testing.assert_close(actual, expected, rtol=.01, atol=2e-6)
