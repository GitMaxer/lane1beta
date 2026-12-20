"""Contracts for independent detail traces on live coincidence events."""

from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop


def _out(tick, *, onset, spikes=True, afferent_seed=91):
    generator = torch.Generator().manual_seed(afferent_seed)
    activity = torch.linspace(0.1, 1.0, 128).unsqueeze(0)
    sources = torch.full((1, 128), -1, dtype=torch.long)
    sources[0, :64] = 0
    sources[0, 64:112] = 1
    sources[0, 112:120] = -2
    afferents = torch.randn(2, 1, 64, generator=generator)
    zone_spikes = torch.zeros(2, 1, 128)
    if spikes:
        zone_spikes[0, 0, :8] = 1.0
        zone_spikes[1, 0, 64:72] = 1.0
    else:
        sources.fill_(-1)
    frame = SimpleNamespace(tick_id=tick, mesh_activity=activity,
                            mesh_final_source=sources, zone_afferents=afferents,
                            spikes_by_zone=zone_spikes)
    return SimpleNamespace(zone_event_frames=(frame,), language_onset=onset)


def _loop(seed=19):
    moe = SimpleNamespace(n_columns=2, neurons_per_column=128, n_in=64)
    loop = CoincidenceLanguageLoop(moe, seed=seed)
    loop.select_onset_code("detail-trace")
    loop.event_correction = torch.zeros(64, 64, dtype=torch.double)
    loop.role_basis = dict(center=torch.zeros(64, dtype=torch.double),
                           axis=torch.nn.functional.one_hot(torch.tensor(0), 64).double(),
                           scale=torch.tensor(1.0, dtype=torch.double))
    loop.partner_gate = torch.zeros(129, dtype=torch.float64)
    loop.partner_gate[-1] = 1.0
    loop.detail_gate = torch.zeros(129, 3, dtype=torch.float32)
    loop.detail_gate[-1, :] = 1.0
    assert not loop.detail_pending.any() and not loop.detail_trace.any()
    loop.detail_pending.fill_(1)
    return loop


def _predict(loop, *, tick, onset, spikes=True, afferent_seed=91):
    return loop.predict(_out(tick=tick, onset=onset, spikes=spikes,
                             afferent_seed=afferent_seed), [101, 102])


def test_live_onset_commits_three_details_and_clears_pending():
    loop = _loop()
    loop.detail_pending.fill_(1.0)
    gate_before = loop.detail_gate.clone()

    _predict(loop, tick=1, onset=True)

    assert loop.last_spike_nonzero
    assert loop.last_features.shape == (708,)
    assert loop.last_features[516:].count_nonzero() == 0
    assert loop.detail_trace.shape == (3, 64)
    assert torch.isfinite(loop.detail_trace).all()
    assert loop.detail_trace.count_nonzero() > 0
    assert loop.detail_pending.count_nonzero() == 0
    torch.testing.assert_close(loop.detail_gate, gate_before)


def test_continuation_reads_detail_trace_only_for_live_events():
    source = _loop()
    _predict(source, tick=1, onset=True)
    stored = source.detail_trace.clone()
    assert stored.count_nonzero() > 0

    _predict(source, tick=2, onset=False, spikes=True, afferent_seed=92)
    assert source.last_spike_nonzero
    assert source.last_features[516:].count_nonzero() > 0
    torch.testing.assert_close(source.detail_trace, stored)

    silent = _loop()
    silent.load_dynamic_state_dict(source.export_dynamic_state_dict())
    _predict(silent, tick=3, onset=False, spikes=False, afferent_seed=93)
    assert not silent.last_spike_nonzero
    assert silent.last_features[516:].count_nonzero() == 0
    torch.testing.assert_close(silent.detail_trace, stored)


def test_silent_onset_clears_detail_trace():
    loop = _loop()
    _predict(loop, tick=1, onset=True)
    assert loop.detail_trace.count_nonzero() > 0

    loop.detail_pending.fill_(1.0)
    _predict(loop, tick=2, onset=True, spikes=False, afferent_seed=92)

    assert loop.detail_trace.count_nonzero() == 0
    assert loop.detail_pending.count_nonzero() == 0
    assert loop.last_features[516:].count_nonzero() == 0


def test_dynamic_state_round_trip_isolated_and_layout_checked():
    source = _loop()
    _predict(source, tick=1, onset=True)
    state = source.export_dynamic_state_dict()
    restored = _loop()
    restored.load_dynamic_state_dict(state)
    torch.testing.assert_close(restored.detail_trace, source.detail_trace)
    torch.testing.assert_close(restored.detail_pending, source.detail_pending)

    restored.detail_trace.zero_()
    assert source.detail_trace.count_nonzero() > 0

    partner = CoincidenceLanguageLoop(
        SimpleNamespace(n_columns=2, neurons_per_column=128, n_in=64))
    partner.select_onset_code("partner-trace")
    with pytest.raises(ValueError):
        partner.load_dynamic_state_dict(state)
    with pytest.raises(ValueError):
        restored.load_dynamic_state_dict(partner.export_dynamic_state_dict())


def test_state_dict_round_trip_and_rejects_invalid_detail_shape():
    loop = _loop()
    _predict(loop, tick=1, onset=True)
    checkpoint = loop.export_state_dict()
    fresh = _loop()
    fresh.load_state_dict(checkpoint)
    torch.testing.assert_close(fresh.detail_trace, loop.detail_trace)
    torch.testing.assert_close(fresh.detail_pending, loop.detail_pending)

    bad = dict(checkpoint)
    bad["detail_trace"] = torch.zeros(2, 64, dtype=torch.float32)
    with pytest.raises(ValueError):
        fresh.load_state_dict(bad)


def test_reject_incompatible_contact_reference_and_malformed_history_before_restore():
    source=_loop()
    _predict(source, tick=1, onset=True)
    state=source.export_dynamic_state_dict()
    dest=_loop()
    dest.detail_pooling="sum"
    with pytest.raises(ValueError):
        dest.load_dynamic_state_dict(state)
    assert not dest.detail_trace.any()
    dest.detail_pooling="mean"
    index=state["paths"].index(("last_features",))
    state["values"][index]=torch.zeros(516)
    with pytest.raises(ValueError):
        dest.load_dynamic_state_dict(state)
    assert not dest.detail_trace.any()


def test_rate_telemetry_excludes_new_memory_dimensions():
    loop=_loop()
    _predict(loop,tick=1,onset=True)
    _predict(loop,tick=2,onset=False)
    stats=loop.feature_component_telemetry()
    assert len(stats["temporal_rate_profile"])==loop.rate_feature_dim
    assert all(v>0 for v in stats["detail_read_norms"])
    torch.testing.assert_close(torch.tensor(stats["temporal_rate_profile"]),loop.last_features[512:516])


def test_no_post_control_keeps_physical_event_but_suppresses_detail_tail():
    loop = _loop()
    _predict(loop, tick=1, onset=True)
    assert loop.detail_trace.count_nonzero() > 0
    previous = loop.detail_trace.clone()
    loop.trace_control = "no-post"

    _predict(loop, tick=2, onset=False, spikes=True, afferent_seed=92)

    assert loop.last_spike_nonzero
    assert loop.last_features[516:].count_nonzero() == 0
    torch.testing.assert_close(loop.detail_trace, previous)
