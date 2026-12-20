"""Contracts for scene identity across onset and continuation events."""

from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.partner_trace import counterpart
from ziwago.cognition.language.role_product import fit_product
from ziwago.cognition.language.scalable_events import encode
from test_coincidence_sll import _out


def _loop(seed=19):
    loop = CoincidenceLanguageLoop(
        SimpleNamespace(n_columns=2, neurons_per_column=128, n_in=64), seed=seed)
    loop.select_onset_code("scene-continuity")
    loop.role_basis = fit_product(torch.randn(
        6, 2, 64, generator=torch.Generator().manual_seed(seed)))
    loop.partner_gate = torch.zeros(129, dtype=torch.float64)
    loop.partner_gate[-1] = 1.0
    loop.ensure_tokens([101, 102])
    return loop


def _silent_out(tick, *, onset, seed):
    out = _out(tick=tick, onset=onset, spikes=False, afferent_seed=seed)
    out.zone_event_frames[0].mesh_final_source.fill_(-1)
    return out


def test_scene_continuity_feature_layout_and_onset_trace():
    loop = _loop()
    loop.predict(_out(tick=1, onset=True), [101, 102])

    assert loop.last_features.shape == (772,)
    assert torch.count_nonzero(loop.last_features[-256:]) == 0
    torch.testing.assert_close(
        loop.partner_trace, counterpart(loop.last_features[384:512]))


def test_delayed_read_and_snapshot_restore_preserve_scene_identity():
    source = _loop()
    source.predict(_out(tick=1, onset=True), [101, 102])
    stored = source.partner_trace.clone()
    source.partner_gate.zero_()
    for tick in range(2, 9):
        source.predict(_out(tick=tick, onset=False, afferent_seed=91 + tick),
                       [101, 102])
        torch.testing.assert_close(source.partner_trace, stored)
        torch.testing.assert_close(source.last_features[516:644],
                                   torch.zeros_like(stored))

    restored = _loop()
    restored.load_dynamic_state_dict(source.export_dynamic_state_dict())
    restored.partner_gate[-1] = 1.0
    restored.predict(_out(tick=9, onset=False, afferent_seed=100), [101, 102])
    torch.testing.assert_close(restored.last_features[516:644], stored)
    trace = restored.partner_trace
    scalar = (-2 * torch.dot(trace[:64], trace[64:])) / trace.square().sum()
    torch.testing.assert_close(restored.last_features[644:772],
                               scalar * restored.last_features[:128])


def test_silent_new_onset_clears_trace_and_silent_continuation_does_not():
    loop = _loop()
    loop.predict(_out(tick=1, onset=True), [101, 102])
    stored = loop.partner_trace.clone()
    loop.predict(_silent_out(2, onset=False, seed=92), [101, 102])
    torch.testing.assert_close(loop.partner_trace, stored)
    loop.predict(_silent_out(3, onset=True, seed=93), [101, 102])
    assert torch.count_nonzero(loop.partner_trace) == 0


def test_words_without_fresh_event_do_not_get_scene_identity():
    loop = _loop()
    loop.predict(_out(tick=1, onset=True), [101, 102])
    loop.partner_gate[-1] = 1.0
    loop.predict(_silent_out(2, onset=False, seed=92),
                 [101, 102])
    assert torch.count_nonzero(loop.last_features[:516]) == 0
    assert torch.count_nonzero(loop.last_features[516:644]) == 0
    assert torch.count_nonzero(loop.last_features[644:772]) == 0


def test_branch_replay_preserves_the_original_scene_and_rejects_foreign_layout():
    loop = _loop()
    loop.predict(_out(tick=1,onset=True,afferent_seed=301),[101,102])
    branch = loop.export_dynamic_state_dict()
    original = loop.partner_trace.clone()
    event = _out(tick=2,onset=False,afferent_seed=302)
    expected = loop.predict(event,[101,102]).clone()
    loop.predict(_out(tick=3,onset=True,afferent_seed=303),[101,102])
    other = loop.partner_trace.clone()
    assert not torch.equal(other,original)
    with pytest.raises(ValueError):
        loop.load_dynamic_state_dict(dict(branch,scene_layout="legacy"))
    assert torch.equal(loop.partner_trace,other)
    loop.load_dynamic_state_dict(branch)
    assert torch.equal(loop.partner_trace,original)
    assert torch.equal(loop.predict(event,[101,102]),expected)


def test_learning_rejects_trace_replaced_after_prediction():
    loop = _loop()
    out = _out(tick=1, onset=True)
    loop.predict(out, [101, 102])
    continuation = _out(tick=2, onset=False, afferent_seed=92)
    loop.predict(continuation, [101, 102])
    loop.partner_trace.zero_()
    with pytest.raises((RuntimeError, ValueError), match="trace|state|predict|feature"):
        loop.learn(continuation, 101, [101, 102])


def test_scene_partner_batch_encoding_matches_scalar_physical_frames():
    loop = _loop(seed=41)
    onset_out = _out(tick=1, onset=True, afferent_seed=201)
    loop.predict(onset_out, [101, 102])
    trace = counterpart(loop.last_features[384:512]).unsqueeze(0)
    previous = loop.last_features[:64].clone().unsqueeze(0)
    activity = torch.cat([f.mesh_activity for f in onset_out.zone_event_frames]).unsqueeze(0)
    sources = torch.cat([f.mesh_final_source for f in onset_out.zone_event_frames]).unsqueeze(0)
    afferents = torch.stack([f.zone_afferents[:, 0, :] for f in onset_out.zone_event_frames]).unsqueeze(0)
    spikes = torch.stack([f.spikes_by_zone[:, 0, :] for f in onset_out.zone_event_frames]).unsqueeze(0)
    batched, fresh = encode(loop, activity, sources, afferents, spikes,
                            torch.zeros(1, 64), torch.tensor([True]), partner=trace)
    torch.testing.assert_close(batched[0, :516], loop.last_features[:516])
    assert fresh.tolist() == [True]

    continuation = _out(tick=2, onset=False, afferent_seed=202)
    loop.partner_trace.copy_(trace[0])
    loop.predict(continuation, [101, 102])
    activity = torch.cat([f.mesh_activity for f in continuation.zone_event_frames]).unsqueeze(0)
    sources = torch.cat([f.mesh_final_source for f in continuation.zone_event_frames]).unsqueeze(0)
    afferents = torch.stack([f.zone_afferents[:, 0, :] for f in continuation.zone_event_frames]).unsqueeze(0)
    spikes = torch.stack([f.spikes_by_zone[:, 0, :] for f in continuation.zone_event_frames]).unsqueeze(0)
    batched, fresh = encode(loop, activity, sources, afferents, spikes,
                            previous, torch.tensor([False]), partner=trace)
    torch.testing.assert_close(batched[0], loop.last_features)
    assert fresh.tolist() == [True]


@pytest.mark.parametrize("bias", [-1., .7, 2.])
def test_scene_credit_matches_local_transpose(bias):
    from ziwago.cognition.language.partner_trace import scene_credit, scene_read

    loop = _loop(seed=53)
    loop.predict(_out(tick=1, onset=True, afferent_seed=301), [101, 102])
    trace = loop.partner_trace.clone()
    loop.partner_gate[:-1] = torch.linspace(-.01,.01,128)
    loop.partner_gate[-1] = bias
    x = loop.last_features[:516].detach().double()
    x.requires_grad_(True)
    trace = trace.double()
    credit = torch.linspace(-0.4, 0.6, 772, dtype=torch.float64)
    observed = torch.cat((x, scene_read(x, trace, loop.partner_gate)))
    objective = (observed * credit).sum()
    gradient, = torch.autograd.grad(objective, x)
    local = scene_credit(observed.detach(), trace, loop.partner_gate, credit)
    torch.testing.assert_close(local, gradient, atol=1e-8, rtol=1e-7)
