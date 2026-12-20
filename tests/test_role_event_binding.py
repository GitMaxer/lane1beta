"""Physical source, address, and clock invariants for speech event binding."""

from types import SimpleNamespace

import torch

from ziwago.cognition.language.speech_trace import source_clock_binding


def _frame(tick, *, activity=None, source=None, afferents=None):
    if activity is None:
        activity = [0.0] * 128
    if source is None:
        source = [-1] * 128
    if afferents is None:
        afferents = [[0.0] * 4 for _ in range(2)]
    return SimpleNamespace(
        tick_id=tick,
        mesh_activity=torch.tensor([activity], dtype=torch.float32),
        mesh_final_source=torch.tensor([source], dtype=torch.int64),
        spikes_by_zone=torch.zeros(2, 1, 128),
        zone_afferents=torch.tensor(afferents, dtype=torch.float32).reshape(2, 1, 4),
    )


def _projectors():
    generator = torch.Generator().manual_seed(93821)
    encoder = torch.randn(128, 256, generator=generator)
    temporal = torch.randn(256, 128, generator=generator)
    return encoder, temporal


def _event(tick=40, winner=7, source_zone=0, ff0=None, ff1=None):
    activity = [0.0] * 128
    source = [-1] * 128
    activity[winner] = 2.0
    source[winner] = source_zone
    return _frame(tick, activity=activity, source=source,
                  afferents=[ff0 or [1.0, 0.0, 0.5, 0.0],
                             ff1 or [0.0, 1.0, 0.0, 0.5]])


def test_source_clock_binding_is_unit_length_for_nonzero_grounded_event():
    encoder, temporal = _projectors()

    result = source_clock_binding([_event()], encoder, temporal)

    assert tuple(result.shape) == (128,)
    torch.testing.assert_close(result.norm(), torch.tensor(1.0), atol=1e-6, rtol=1e-6)


def test_recurrent_and_silent_sources_are_excluded_despite_mesh_activity():
    encoder, temporal = _projectors()
    frames = [
        _frame(1, activity=[1.0] * 128, source=[-2] * 128,
               afferents=[[1.0] * 4, [1.0] * 4]),
        _frame(2, activity=[1.0] * 128, source=[-1] * 128,
               afferents=[[2.0] * 4, [3.0] * 4]),
    ]

    result = source_clock_binding(frames, encoder, temporal)

    assert torch.count_nonzero(result) == 0


def test_binding_responds_to_winner_address_shift():
    encoder, temporal = _projectors()
    original = source_clock_binding([_event(winner=7)], encoder, temporal)
    shifted = source_clock_binding([_event(winner=8)], encoder, temporal)

    assert not torch.allclose(original, shifted, atol=1e-6, rtol=1e-6)


def test_binding_tracks_event_latency_and_is_invariant_to_absolute_tick_offset():
    encoder, temporal = _projectors()
    event = _event(tick=40)
    direct = source_clock_binding([event], encoder, temporal)
    delayed = source_clock_binding([_frame(39), _event(tick=40)], encoder, temporal)
    offset = source_clock_binding([_event(tick=4000)], encoder, temporal)

    assert not torch.allclose(direct, delayed, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(direct, offset, atol=1e-6, rtol=1e-6)


def test_binding_uses_same_tick_winner_zone_afferents_only():
    encoder, temporal = _projectors()
    baseline = source_clock_binding([_event(source_zone=0)], encoder, temporal)
    other_zone_changed = source_clock_binding(
        [_event(source_zone=0, ff1=[100.0, -50.0, 20.0, 7.0])], encoder, temporal)
    winning_zone_changed = source_clock_binding(
        [_event(source_zone=0, ff0=[-2.0, 3.0, 0.25, 4.0])], encoder, temporal)

    torch.testing.assert_close(baseline, other_zone_changed, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(baseline, winning_zone_changed, atol=1e-6, rtol=1e-6)


def test_binding_ignores_earlier_afferents_when_winner_event_is_later():
    encoder, temporal = _projectors()
    earlier_afferents = _frame(
        10, afferents=[[9.0, 8.0, 7.0, 6.0], [5.0, 4.0, 3.0, 2.0]])
    changed_earlier_afferents = _frame(
        10, afferents=[[-90.0, 80.0, -70.0, 60.0], [50.0, -40.0, 30.0, -20.0]])
    baseline = source_clock_binding([earlier_afferents, _event(tick=11)], encoder, temporal)
    changed = source_clock_binding(
        [changed_earlier_afferents, _event(tick=11)], encoder, temporal)

    torch.testing.assert_close(baseline, changed, atol=1e-6, rtol=1e-6)
