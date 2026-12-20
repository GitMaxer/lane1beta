from __future__ import annotations

import torch
import pytest

from ziwago.config import USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.cortex.column import CorticalColumn


def _column(batch: int = 1) -> CorticalColumn:
    column = CorticalColumn(
        zcfg=ZoneCfg(name="SENS", g=0.5, n_neurons=8, n_pv=2, n_sst=2, n_vip=2),
        n_in=4,
        n_fb=8,
        ncfg=USNeuronCfg(stochastic=False),
        scfg=USSynapseCfg(density=1.0),
        seed=29,
    )
    column.reset_state(batch)
    column._mod_ctx = {"ach": 0.5, "ne": 0.3}
    return column


def test_recurrent_learning_uses_previous_spikes_in_legacy_clock_mode():
    column = _column()
    previous_spikes = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    column._last_s = previous_spikes.clone()
    captured = []
    original_learn = column.w_rec.learn

    def capture(error, s_pre, s_post, *args, **kwargs):
        captured.append(s_pre.detach().clone())
        return original_learn(error, s_pre, s_post, *args, **kwargs)

    column.w_rec.learn = capture
    column.step(torch.zeros(1, 4), torch.zeros(1, 8), f_mod=1.0, vip_mod=0.0, learn=True)

    torch.testing.assert_close(captured[0], previous_spikes)
    assert not torch.equal(captured[0], column._last_s)


def test_batched_apical_hint_is_preserved_and_none_ahp_is_valid():
    column = _column(batch=2)
    column.pyr.v_a[0].fill_(-70.0)
    column.pyr.v_a[1].fill_(-60.0)
    column._mod_ctx["ahp_block"] = None
    captured = {}

    for name, synapse in (("ff", column.w_ff), ("fb", column.w_fb)):
        original_drive = synapse.drive

        def capture_drive(x, apical_subspace_hint=None, *, return_transmission_gate=False,
                          _name=name, _drive=original_drive):
            captured[_name] = apical_subspace_hint
            return _drive(x, apical_subspace_hint=apical_subspace_hint,
                          return_transmission_gate=return_transmission_gate)

        synapse.drive = capture_drive

    column.step(torch.zeros(2, 4), torch.zeros(2, 8), f_mod=1.0, vip_mod=0.0, learn=False)

    assert captured["ff"] is not None
    assert captured["fb"] is not None
    assert tuple(captured["ff"].shape) == (2, 8)
    torch.testing.assert_close(captured["ff"][0], torch.zeros(8))
    torch.testing.assert_close(captured["ff"][1], torch.full((8,), 0.5))


def test_apical_error_noop_returns_the_current_batch_shape():
    column = _column(batch=2)

    result = column.inject_apical_error(torch.zeros(2, 8), f_mod=0.0)

    assert tuple(result.shape) == (2, 8)


def test_column_outputs_keep_legacy_deep_drive_and_expose_formal_l5():
    column = _column()
    result = column.step(torch.zeros(1, 4), torch.zeros(1, 8),
                         f_mod=1.0, vip_mod=0.0, learn=False)
    formal_l5 = column.layer_slices["L5"]

    torch.testing.assert_close(result.l5_drive, result.s[:, column.l5_idx])
    torch.testing.assert_close(result.formal_l5_drive, result.s[:, formal_l5])
    assert result.l5_drive.shape[-1] == column.l5_idx.numel()
    assert result.formal_l5_drive.shape[-1] == formal_l5.stop - formal_l5.start
    assert result.formal_l5_drive.shape[-1] < result.l5_drive.shape[-1]


def test_hippocampal_drive_targets_formal_l5_only():
    formal_l5 = _column().layer_slices["L5"]
    width = formal_l5.stop - formal_l5.start

    def captured_nmda(hipp_drive=None):
        column = _column()
        captured = {}
        original_step = column.pyr.step

        def capture_step(*args, **kwargs):
            captured["g_nmda"] = args[1].detach().clone()
            return original_step(*args, **kwargs)

        column.pyr.step = capture_step
        column.step(torch.zeros(1, 4), torch.zeros(1, 8),
                    f_mod=1.0, vip_mod=0.0, hipp_drive=hipp_drive,
                    learn=False)
        return captured["g_nmda"]

    baseline = captured_nmda()
    with_hippocampal_drive = captured_nmda(torch.ones(1, width))
    delta = with_hippocampal_drive - baseline
    l5_mask = torch.zeros(8, dtype=torch.bool)
    l5_mask[formal_l5] = True

    assert bool((delta[:, l5_mask] > 0.0).all())
    assert torch.count_nonzero(delta[:, ~l5_mask]) == 0

    legacy_deep_width = _column().l5_idx.numel()
    with pytest.raises(ValueError, match="formal L5 width"):
        captured_nmda(torch.ones(1, legacy_deep_width))


def test_reset_clears_previous_events_and_reinitializes_batch_caches():
    column = _column()
    column._last_s.fill_(1.0)
    column._last_x_ff.fill_(1.0)
    column._last_x_fb.fill_(1.0)
    column._last_x_rec.fill_(1.0)
    column.pv.fill_(1.0)
    column.sst.fill_(1.0)
    column.vip.fill_(1.0)
    column.vip_drive = 1.0
    column._last_sst_gate = 0.25
    column._bcm_post_activity = 0.75
    for synapse in (column.w_ff, column.w_fb, column.w_rec):
        synapse.z_pre.fill_(1.0)
        synapse.z_post.fill_(1.0)
        synapse.pre_silence_ticks.fill_(1.0)
        if isinstance(getattr(synapse, "het_trace", None), torch.Tensor):
            synapse.het_trace.fill_(1.0)

    column.reset_state(batch=2)

    for name in ("_last_s", "_last_x_ff", "_last_x_fb", "_last_x_rec"):
        value = getattr(column, name)
        assert value.shape[0] == 2
        assert torch.count_nonzero(value) == 0
    assert column.pv.count_nonzero() == 0
    assert column.sst.count_nonzero() == 0
    assert column.vip.count_nonzero() == 0
    assert column.vip_drive == 0.0
    assert column._last_sst_gate == 1.0
    assert column._bcm_post_activity == 0.0
    assert column._last_transition_available is False
    for synapse in (column.w_ff, column.w_fb, column.w_rec):
        assert synapse.z_pre.count_nonzero() == 0
        assert synapse.z_post.count_nonzero() == 0
        assert synapse.pre_silence_ticks.count_nonzero() == 0
        if isinstance(getattr(synapse, "het_trace", None), torch.Tensor):
            assert synapse.het_trace.count_nonzero() == 0
