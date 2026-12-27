from __future__ import annotations

import pytest
import torch

from ziwago.config import HomeostasisCfg, USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.column import CorticalColumn
from ziwago.homeostasis.controller import HomeostaticController


def _synapse(n_pre: int = 4, n_post: int = 4) -> GenesisSynapse:
    syn = GenesisSynapse(
        n_pre, n_post, USSynapseCfg(density=1.0), name="audit", seed=3)
    syn.mask.fill_(True)
    syn.w_slow.fill_(1.0)
    syn.w_fast.zero_()
    syn.u_syn.fill_(1.0)
    syn.enable_block_sparse = True
    syn.block_size = 2
    return syn


def _column(batch: int = 1) -> CorticalColumn:
    col = CorticalColumn(
        zcfg=ZoneCfg(name="AUDIT", g=0.5, n_neurons=8, n_pv=2, n_sst=2, n_vip=2),
        n_in=4, n_fb=8,
        ncfg=USNeuronCfg(stochastic=False, background_poisson_hz=0.0),
        scfg=USSynapseCfg(density=1.0), seed=11)
    col.reset_state(batch)
    col._mod_ctx = {"ach": 0.5, "ne": 0.3}
    return col


def test_pdsr_all_closed_is_silent_and_gate_is_monotone():
    syn = _synapse(n_post=8)
    # This test checks a telemetry counter as well as transmission physics.
    syn.collect_telemetry = True
    x = torch.ones(1, 4)

    open_out = syn.drive(x, torch.zeros(8))
    partial_out = syn.drive(x, torch.tensor([0.0] * 4 + [-1.0] * 4))
    closed_out = syn.drive(x, torch.full((8,), -1.0))

    assert open_out.sum().item() == pytest.approx(32.0)
    assert partial_out.sum().item() == pytest.approx(16.0)
    assert torch.count_nonzero(closed_out) == 0
    assert syn.last_pdsr_all_closed_samples == 1


def test_pdsr_all_closed_returns_transmission_gate_when_requested():
    syn = _synapse(n_post=8)
    x = torch.ones(1, 4)

    result, gate = syn.drive(x, torch.full((8,), -1.0),
                             return_transmission_gate=True)

    pre_gate, post_gate = gate
    assert torch.count_nonzero(result) == 0
    assert torch.all(pre_gate)
    assert not torch.any(post_gate)


def test_pdsr_batch_masks_match_independent_trajectories():
    syn = _synapse(n_post=8)
    x = torch.ones(2, 4)
    hints = torch.tensor([
        [0.0] * 4 + [-1.0] * 4,
        [-1.0] * 4 + [0.0] * 4,
    ])

    batched = syn.drive(x, hints)
    separate = torch.cat([
        syn.drive(x[i], hints[i]).unsqueeze(0) for i in range(2)
    ], dim=0)

    torch.testing.assert_close(batched, separate)
    assert torch.equal(batched[0, 4:], torch.zeros(4))
    assert torch.equal(batched[1, :4], torch.zeros(4))


def test_pdsr_subthreshold_input_in_one_sample_is_not_enabled_by_its_batchmate():
    syn = _synapse()
    x = torch.tensor([[5e-7, 0.0, 0.0, 0.0],
                      [1.0, 0.0, 0.0, 0.0]])
    hints = torch.zeros(2, 4)

    batched = syn.drive(x, hints)
    separate_first = syn.drive(x[0], hints[0])

    torch.testing.assert_close(batched[0], separate_first)
    assert torch.count_nonzero(batched[0]) == 0


def test_pdsr_transmission_gate_blocks_homosynaptic_credit_to_closed_post_rows():
    syn = _synapse(n_pre=2, n_post=2)
    syn.enable_block_sparse = False
    syn.w_slow.zero_()
    pre = torch.ones(1, 2)
    post = torch.ones(1, 2)
    error = torch.ones(1, 2)
    gate = (torch.ones(1, 2, dtype=torch.bool),
            torch.tensor([[True, False]]))

    syn.learn(error, pre, post, f_mod=1.0, da_phasic=0.0,
              transmission_gate=gate)

    assert torch.all(syn.eligibility[0] != 0.0)
    assert torch.count_nonzero(syn.eligibility[1]) == 0
    assert torch.count_nonzero(syn.w_slow[1]) == 0
    assert torch.count_nonzero(syn.w_fast[1]) == 0


def test_column_passes_forward_pdsr_gate_to_learning():
    col = _column()
    for syn in (col.w_ff, col.w_fb, col.w_rec):
        syn.enable_block_sparse = True
        syn.block_size = 4
    col.pyr.v_a[0, :4] = -80.0
    col.pyr.v_a[0, 4:] = col.pyr.cfg.e_l
    captured = {}
    original = col.w_ff.learn

    def observe(error, s_pre, s_post, *args, **kwargs):
        captured["gate"] = kwargs.get("transmission_gate")
        return original(error, s_pre, s_post, *args, **kwargs)

    col.w_ff.learn = observe
    col.step(torch.ones(1, 4), torch.zeros(1, 8), f_mod=1.0,
             vip_mod=0.0, learn=True)

    assert captured["gate"] is not None
    pre_gate, post_gate = captured["gate"]
    assert torch.all(pre_gate)
    assert torch.equal(post_gate[0], torch.tensor([False] * 4 + [True] * 4))


@pytest.mark.parametrize("bad", [
    torch.ones(3),
    torch.ones(0, 4),
    torch.tensor([[1.0, 0.0, float("nan"), 0.0]]),
    torch.tensor([[1.0, 0.0, float("inf"), 0.0]]),
    torch.ones(1, 4, dtype=torch.int64),
])
def test_synaptic_drive_rejects_invalid_shape_or_numeric_input(bad):
    syn = _synapse()
    with pytest.raises((TypeError, ValueError)):
        syn.drive(bad)


def test_effective_weight_cache_rebuilds_after_dtype_change():
    syn = _synapse()
    syn.enable_block_sparse = False
    first = syn._effective_weight()
    assert first.dtype == torch.float32

    syn.w_slow = syn.w_slow.double()
    syn.w_fast = syn.w_fast.double()
    syn.u_syn = syn.u_syn.double()
    syn.mask = syn.mask.clone()
    second = syn._effective_weight()

    assert second.dtype == torch.float64
    assert second is not first
    torch.testing.assert_close(second, syn.w_slow + syn.w_fast)


def test_het_decay_cache_rebuilds_after_dtype_change():
    syn = _synapse()
    syn.enable_het_syn = True
    syn._ensure_het_syn_state()
    syn._het_decay_matrix(1.0)
    syn.tau_syn_het = syn.tau_syn_het.double()
    syn.het_trace = syn.het_trace.double()

    decay = syn._het_decay_matrix(1.0)

    assert decay.dtype == torch.float64
    assert decay.device == syn.het_trace.device


def test_read_only_hetsyn_spike_resets_silence_counter_without_adapting_tau():
    syn = _synapse(n_pre=2, n_post=2)
    syn.enable_het_syn = True
    syn._ensure_het_syn_state()
    syn.pre_silence_ticks.fill_(10.0)
    before_ema = syn.pre_isi_ema.clone()
    before_tau = syn.tau_syn_het.clone()

    syn.step_het_syn_traces(torch.tensor([[1.0, 0.0]]), dt=2.0, adapt_tau=False)

    assert syn.pre_silence_ticks[0].item() == 0.0
    assert syn.pre_silence_ticks[1].item() == 12.0
    torch.testing.assert_close(syn.pre_isi_ema, before_ema)
    torch.testing.assert_close(syn.tau_syn_het, before_tau)


def test_legacy_stp_uses_presynaptic_release_and_within_batch_mean():
    syn = _synapse(n_pre=1, n_post=1)
    syn.enable_block_sparse = False
    syn.u_syn.fill_(1.0)
    pre = torch.tensor([[1.0], [0.0]])
    # Post activity in the opposite sample must not synthesize a coactive edge.
    post = torch.tensor([[0.0], [1.0]])

    syn.learn(torch.zeros_like(post), pre, post, f_mod=1.0, da_phasic=0.0)

    expected_after_spend = 1.0 - 0.15 * 0.5
    expected = expected_after_spend + (1.0 - expected_after_spend) * (
        1.0 - torch.exp(torch.tensor(-1.0 / 500.0)).item())
    assert syn.u_syn.item() == pytest.approx(expected)


def test_legacy_column_advances_synaptic_time_with_learning_closed():
    col = _column()
    col.w_ff.u_syn.fill_(0.5)
    before_slow = col.w_ff.w_slow.clone()
    col.step(torch.zeros(1, 4), torch.zeros(1, 8), f_mod=0.0,
             vip_mod=0.0, learn=False)

    expected = 0.5 + 0.5 * (1.0 - torch.exp(torch.tensor(-1.0 / 500.0)).item())
    assert col.w_ff.u_syn.mean().item() == pytest.approx(expected)
    torch.testing.assert_close(col.w_ff.w_slow, before_slow)


def test_legacy_zero_modulator_still_advances_one_physiological_tick():
    syn = _synapse(n_pre=1, n_post=1)
    syn.enable_block_sparse = False
    syn.u_syn.fill_(1.0)
    syn.learn(torch.zeros(1, 1), torch.ones(1, 1), torch.zeros(1, 1),
              f_mod=0.0)

    # Standalone legacy ticks retain their historical spend→recovery order
    # regardless of teaching gate. The externally clocked owner separately
    # retains recovery→spend (see test_external_learning_keeps_activity_driven_resource_spend).
    expected = 0.85 + 0.15 * (1.0 - torch.exp(torch.tensor(-1.0 / 500.0)).item())
    assert syn.u_syn.item() == pytest.approx(expected)
    assert syn.z_pre.item() == pytest.approx(1.0)


def test_column_rejects_dt_that_neuron_does_not_integrate():
    col = _column()
    with pytest.raises(ValueError, match="configured neuron integration dt"):
        col.step(torch.zeros(1, 4), torch.zeros(1, 8), 0.0, 0.0,
                 learn=False, dt=2.0)


def test_apical_recurrent_credit_uses_presynaptic_state_captured_before_step():
    col = _column()
    previous = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    col._last_s = previous.clone()
    col.step(torch.zeros(1, 4), torch.zeros(1, 8), f_mod=0.0,
             vip_mod=0.0, learn=False)
    torch.testing.assert_close(col._last_x_rec, previous)

    captured = {}
    original = col.w_rec.learn

    def observe(error, s_pre, s_post, *args, **kwargs):
        captured["pre"] = s_pre.detach().clone()
        captured["post"] = s_post.detach().clone()
        return original(error, s_pre, s_post, *args, **kwargs)

    col.w_rec.learn = observe
    col.inject_apical_error(torch.ones(1, 8))

    torch.testing.assert_close(captured["pre"], previous)
    torch.testing.assert_close(captured["post"], col._last_s)


def test_reset_clears_old_events_and_short_traces_but_can_preserve_resource():
    col = _column()
    col._last_s.fill_(1.0)
    col._last_x_ff.fill_(1.0)
    col._last_x_fb.fill_(1.0)
    col.w_rec.u_syn.fill_(0.4)
    col.w_rec.stp_gain = 1.4
    col.w_rec.z_pre.fill_(0.8)
    col.w_rec.z_post.fill_(0.7)
    col.w_rec.enable_het_syn = True
    col.w_rec._ensure_het_syn_state()
    col.w_rec.het_trace.fill_(0.6)

    col.reset_state(2)

    assert col._last_s.shape == (2, 8)
    assert col._last_x_ff.shape == (2, 4)
    assert col._last_x_fb.shape == (2, 8)
    assert col._last_transition_available is False
    assert torch.count_nonzero(col._last_s) == 0
    assert torch.count_nonzero(col.w_rec.z_pre) == 0
    assert torch.count_nonzero(col.w_rec.z_post) == 0
    assert torch.count_nonzero(col.w_rec.het_trace) == 0
    assert torch.all(col.w_rec.u_syn == 0.4)
    assert col.w_rec.stp_gain == pytest.approx(1.0)

    col.reset_state(1, reset_synaptic_physiology=True)
    assert torch.all(col.w_rec.u_syn == 1.0)
    assert col.w_rec.stp_gain == 1.0


def test_homeostatic_stp_depression_respects_the_shared_resource_floor():
    col = _column()
    col.w_ff.u_syn.fill_(0.01)

    HomeostaticController(HomeostasisCfg(wnorm_every=0)).regulate(
        [col], sigma=1.5, dt_ms=32.0)

    assert torch.all(col.w_ff.u_syn >= 0.05)
    assert torch.all(col.w_ff.u_syn <= 1.0)
