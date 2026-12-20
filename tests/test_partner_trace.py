"""Synthetic contracts for the partner trace onset code."""

from types import SimpleNamespace

import torch
import pytest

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
    loop.select_onset_code("partner-trace")
    loop.event_correction = torch.zeros(64, 64, dtype=torch.double)
    loop.role_basis = dict(center=torch.zeros(64, dtype=torch.double),
                           axis=torch.nn.functional.one_hot(torch.tensor(0), 64).double(),
                           scale=torch.tensor(1.0, dtype=torch.double))
    loop.partner_gate = torch.zeros(129, dtype=torch.float64)
    loop.partner_gate[-1] = 1.0
    return loop


def _predict(loop, *, tick, onset, spikes=True, afferent_seed=91):
    return loop.predict(_out(tick=tick, onset=onset, spikes=spikes,
                             afferent_seed=afferent_seed), [101, 102])


def test_partner_trace_onset_is_ordered_population_pair():
    loop = _loop()
    _predict(loop, tick=1, onset=True)

    expected = torch.cat((loop.last_features[384:448],
                          -loop.last_features[448:512]))
    torch.testing.assert_close(loop.partner_trace, expected)
    assert loop.partner_trace.shape == (128,)
    assert torch.count_nonzero(loop.partner_trace) > 0


def test_partner_trace_persists_and_gate_controls_continuation_block():
    source = _loop()
    _predict(source, tick=1, onset=True)
    saved_trace = source.partner_trace.clone()
    _predict(source, tick=2, onset=False, afferent_seed=92)
    torch.testing.assert_close(source.partner_trace, saved_trace)
    expected_insert = source.partner_trace.clone()

    gated = _loop()
    gated.load_dynamic_state_dict(source.export_dynamic_state_dict())
    gated.partner_gate.zero_()
    gated.partner_gate[-1] = 1.0
    _predict(gated, tick=3, onset=False, afferent_seed=93)
    torch.testing.assert_close(gated.last_features[384:512], expected_insert)

    closed = _loop()
    closed.load_dynamic_state_dict(source.export_dynamic_state_dict())
    closed.partner_gate.zero_()
    _predict(closed, tick=3, onset=False, afferent_seed=93)
    expected=closed.last_mesh_vector_bins.mean(0) @ closed.temporal_encoder
    torch.testing.assert_close(closed.last_features[384:512],expected)
    assert not torch.equal(closed.last_features[384:512],gated.last_features[384:512])
    assert torch.equal(closed.last_features[:384],gated.last_features[:384])
    assert torch.equal(closed.last_features[512:],gated.last_features[512:])


def test_partner_trace_survives_silent_continuation_but_silent_onset_clears():
    loop = _loop()
    _predict(loop, tick=1, onset=True)
    prior = loop.partner_trace.clone()
    _predict(loop, tick=2, onset=False, spikes=False, afferent_seed=92)
    torch.testing.assert_close(loop.partner_trace, prior)
    _predict(loop, tick=3, onset=True, spikes=False, afferent_seed=93)
    assert torch.count_nonzero(loop.partner_trace) == 0


def test_partner_trace_dynamic_restore_isolated_and_prompt_onset_resets():
    source = _loop()
    _predict(source, tick=1, onset=True)
    state = source.export_dynamic_state_dict()
    restored = _loop()
    restored.load_dynamic_state_dict(state)
    torch.testing.assert_close(restored.partner_trace, source.partner_trace)

    restored.partner_trace.zero_()
    assert torch.count_nonzero(source.partner_trace) > 0
    _predict(source, tick=2, onset=True, afferent_seed=94)
    torch.testing.assert_close(source.partner_trace,
                               torch.cat((source.last_features[384:448],
                                          -source.last_features[448:512])))


def test_snapshot_rejects_mismatched_architecture_and_validates_stored_memory():
    loop=_loop()
    _predict(loop,tick=1,onset=True)
    checkpoint=loop.export_state_dict()
    fresh=_loop()
    fresh.load_state_dict(checkpoint)
    assert torch.equal(fresh.partner_gate,loop.partner_gate)
    assert torch.equal(fresh.partner_trace,loop.partner_trace)
    old=CoincidenceLanguageLoop(SimpleNamespace(n_columns=2,neurons_per_column=128,n_in=64))
    with pytest.raises(ValueError):
        old.load_dynamic_state_dict(loop.export_dynamic_state_dict())
    with pytest.raises(ValueError):
        loop.load_dynamic_state_dict(old.export_dynamic_state_dict())
    with pytest.raises(ValueError):
        fresh.load_state_dict(dict(checkpoint,partner_gate=torch.full((129,),torch.nan,dtype=torch.double)))
    assert torch.equal(fresh.partner_trace,loop.partner_trace)


def test_only_predict_commits_a_new_trace():
    loop=_loop()
    _predict(loop,tick=1,onset=True)
    prior=loop.partner_trace.clone()
    loop.cortical_features(_out(2,onset=True,afferent_seed=301))
    torch.testing.assert_close(loop.partner_trace,prior)


def test_delayed_read_can_follow_any_number_of_intervening_events():
    loop=_loop()
    _predict(loop,tick=1,onset=True)
    stored=loop.partner_trace.clone()
    loop.partner_gate.zero_()
    for tick in range(2,19):
        _predict(loop,tick=tick,onset=False,afferent_seed=100+tick)
        assert torch.equal(loop.partner_trace,stored)
        assert not torch.equal(loop.last_features[384:512],stored)
    left=loop.export_dynamic_state_dict()
    loop.partner_gate[-1]=1.
    _predict(loop,tick=19,onset=False,afferent_seed=119)
    assert torch.equal(loop.last_features[384:512],stored)
    loop.partner_trace.zero_()
    loop.load_dynamic_state_dict(left)
    assert torch.equal(loop.partner_trace,stored)
    loop.partner_trace.zero_()
    loop.load_dynamic_state_dict(left)
    assert torch.equal(loop.partner_trace,stored)


def test_event_focus_live_binding_and_dynamic_isolation():
    from ziwago.cognition.language.event_focus import fit_focus, focus_product
    g = torch.Generator().manual_seed(7)
    pairs = torch.nn.functional.normalize(torch.randn(16, 2, 64, generator=g), dim=-1)
    legacy = _loop()
    def make_loop():
        loop = CoincidenceLanguageLoop(legacy.moe_cortex)
        loop.select_onset_code("event-focus")
        loop.role_basis = fit_focus(pairs, .001)
        loop.event_correction = legacy.event_correction.clone()
        loop.partner_gate = legacy.partner_gate.clone()
        return loop
    loop = make_loop()
    _predict(loop, tick=1, onset=True)
    feature = loop.last_features.clone()
    code = focus_product(feature[:64], loop.role_basis)
    assert torch.equal(feature[384:512], code)
    memory = loop.partner_trace.clone()
    assert torch.equal(memory, focus_product(feature[:64], loop.role_basis, control="reverse"))
    state = loop.export_dynamic_state_dict()
    fresh = make_loop()
    fresh.load_state_dict(loop.export_state_dict())
    assert torch.equal(fresh.partner_trace, memory)
    with pytest.raises(ValueError):
        legacy.load_dynamic_state_dict(state)
    with pytest.raises(ValueError):
        fresh.load_dynamic_state_dict(legacy.export_dynamic_state_dict())
    _predict(loop, tick=2, onset=False, spikes=False)
    assert not loop.last_features.any() and torch.equal(loop.partner_trace, memory)
    _predict(loop, tick=3, onset=False)
    assert torch.equal(loop.last_features[384:512], memory)
    _predict(loop, tick=4, onset=True, spikes=False)
    assert not loop.partner_trace.any()
    loop.load_dynamic_state_dict(state)
    assert torch.equal(loop.partner_trace, memory)
    assert torch.equal(loop.last_features, feature)
