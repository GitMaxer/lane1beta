"""Focused contracts for the real-event coincidence language decoder."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.speech_trace import grounded_zone_trace


def _loop(seed=19, neurons=128):
    # Prediction only needs the public cortical dimensions; no cortical step
    # or large network construction is part of these feature-map contracts.
    moe = SimpleNamespace(n_columns=2, neurons_per_column=neurons, n_in=64)
    return CoincidenceLanguageLoop(moe, seed=seed)


def _out(tick=1, *, onset=True, sources=None, afferent_seed=91, spikes=True,
         neurons=128):
    generator = torch.Generator().manual_seed(afferent_seed)
    activity = torch.linspace(0.1, 1.0, neurons).unsqueeze(0)
    if sources is None:
        sources = torch.full((1, neurons), -1, dtype=torch.long)
        sources[0, :neurons // 2] = 0
        sources[0, neurons // 2:neurons * 7 // 8] = 1
        sources[0, neurons * 7 // 8:neurons * 15 // 16] = -2
    afferents = torch.randn(2, 1, 64, generator=generator)
    zone_spikes = torch.zeros(2, 1, neurons)
    if spikes:
        zone_spikes[0, 0, :8] = 1.0
        zone_spikes[1, 0, neurons // 2:neurons // 2 + 8] = 1.0
    frame = SimpleNamespace(
        tick_id=tick, mesh_activity=activity,
        mesh_final_source=sources.clone(),
        zone_afferents=afferents,
        spikes_by_zone=zone_spikes,
    )
    return SimpleNamespace(zone_event_frames=(frame,), language_onset=onset)


def test_utterance_onset_discards_any_previous_trace():
    first, second = _loop(), _loop()
    first.last_features[64:128] = 0.0
    second.last_features[64:128] = torch.linspace(-3.0, 4.0, 64)
    out = _out(onset=True)

    first.predict(out, [101, 102])
    second.predict(out, [101, 102])

    torch.testing.assert_close(first.last_features, second.last_features)
    assert torch.count_nonzero(first.last_features[:64]) > 0
    assert torch.count_nonzero(first.last_features[64:128]) > 0


def test_previous_trace_influences_continuation_and_round_trips_dynamic_state():
    source = _loop()
    first_out = _out(tick=1, onset=True)
    source.predict(first_out, [101, 102])
    resumed = _loop()
    resumed.load_dynamic_state_dict(source.export_dynamic_state_dict())
    fresh_history = _loop()

    continuation = _out(tick=2, onset=False, afferent_seed=92)
    source.predict(continuation, [101, 102])
    resumed.predict(continuation, [101, 102])
    fresh_history.predict(continuation, [101, 102])

    torch.testing.assert_close(source.last_features, resumed.last_features)
    torch.testing.assert_close(source.last_features[:64],
                               fresh_history.last_features[:64])
    assert not torch.allclose(source.last_features[64:128],
                              fresh_history.last_features[64:128])


def test_recurrent_and_silent_sources_produce_no_event_signal():
    sources = torch.full((1, 128), -1, dtype=torch.long)
    sources[0, :64] = -2
    loop = _loop()

    loop.predict(_out(sources=sources, spikes=False), [101, 102])

    assert loop.last_spike_nonzero is False
    assert torch.count_nonzero(loop.last_features[:128]) == 0


def test_disabled_mode_zeroes_features_but_keeps_physical_event_state():
    loop = _loop()
    loop.ensure_tokens([101, 102])
    loop.w_projector.fill_(1.0)
    loop.set_mode("disabled")

    logits = loop.predict(_out(), [101, 102])

    assert loop.last_spike_nonzero is True
    assert torch.count_nonzero(loop.last_features) == 0
    assert torch.count_nonzero(logits) == 0


def test_unrelated_zone_cannot_authorize_silent_zone():
    out = _out()
    out.zone_event_frames[0].spikes_by_zone[1].zero_()
    with pytest.raises(ValueError, match="same-tick"):
        _loop().predict(out, [100])


def test_native_learning_is_rejected_and_missing_onset_is_an_error():
    loop = _loop()
    with pytest.raises(RuntimeError, match="LocalProjector"):
        loop.learn(_out(), 101, [101, 102])

    missing_onset = _out()
    del missing_onset.language_onset
    with pytest.raises(ValueError, match="language_onset"):
        loop.predict(missing_onset, [101, 102])


def test_predict_logits_are_exactly_feature_projection_by_w():
    loop = _loop()
    token_ids = [101, 102, 103]
    loop.ensure_tokens(token_ids)
    weights = torch.arange(loop.d_features * len(token_ids), dtype=torch.float32)
    loop.w_projector.copy_(weights.reshape(loop.d_features, len(token_ids)) / 1000.0)

    logits = loop.predict(_out(), token_ids)

    torch.testing.assert_close(logits, loop.last_features @ loop.w_projector)
    assert tuple(loop.last_features.shape) == (516,)


def test_256_cell_features_and_binding_match_independent_grouped_basis():
    loop = _loop(neurons=256)
    out = _out(neurons=256)

    loop.predict(out, [101, 102])

    assert tuple(loop.last_features.shape) == (516,)
    field = grounded_zone_trace(out.zone_event_frames, n_zones=2, width=64,
                                bins=loop.temporal_bins)
    u = F.normalize(field.sum(dim=(0, 1)), dim=0)
    prior = torch.zeros_like(u)  # onset resets history
    grouped_basis = loop.mesh_vector_encoder[:128] + loop.mesh_vector_encoder[128:]
    expected_binding = F.normalize((torch.cat((u, prior)) @ grouped_basis).square(), dim=0)
    torch.testing.assert_close(loop.last_features[128:384], expected_binding)


def test_96_cell_mesh_width_is_rejected():
    with pytest.raises(ValueError, match="128"):
        _loop(neurons=96)


def test_no_post_and_rotate_ff_controls_keep_fixed_physical_raster():
    out = _out(neurons=128)
    native = _loop()
    native.predict(out, [101, 102])
    native_features = native.last_features.clone()
    native_event = native.last_spike_nonzero

    no_post = _loop()
    no_post.trace_control = "no-post"
    no_post.predict(out, [101, 102])

    assert no_post.last_spike_nonzero is native_event
    torch.testing.assert_close(no_post.last_features[:384], native_features[:384])
    assert torch.count_nonzero(no_post.last_features[384:]) == 0

    rotated = _loop()
    rotated.trace_control = "rotate-ff"
    rotated.predict(out, [101, 102])

    assert rotated.last_spike_nonzero is native_event
    torch.testing.assert_close(rotated.last_features[:64], native_features[:64].roll(1))
