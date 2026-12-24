from __future__ import annotations

import torch

from ziwago.config import USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.cortex.column import CorticalColumn


def _column() -> CorticalColumn:
    column = CorticalColumn(
        zcfg=ZoneCfg(name="SENS", g=0.5, n_neurons=8, n_pv=2, n_sst=2, n_vip=2),
        n_in=4,
        n_fb=8,
        ncfg=USNeuronCfg(stochastic=False, background_poisson_hz=0.0),
        scfg=USSynapseCfg(density=1.0),
        seed=59,
        collect_telemetry=True,
    )
    column.reset_state(1)
    return column


def test_reset_restores_open_sst_gate_and_clears_interneuron_activity():
    column = _column()
    column.vip.fill_(0.8)
    column.sst.fill_(0.6)
    column.pv.fill_(0.4)
    column.v_vip.fill_(0.7)
    column._last_sst_gate = 0.2

    column.reset_state(1)

    assert column.vip_drive == 0.0
    assert column._last_sst_gate == 1.0
    for state in (column.vip, column.sst, column.pv,
                  column.v_vip, column.v_sst, column.v_pv):
        assert torch.count_nonzero(state) == 0


def test_silent_sst_does_not_learn_from_apical_error():
    column = _column()
    column._last_transition_available = True
    column._last_x_ff = torch.zeros(1, 4)
    column._last_x_rec = torch.zeros(1, 8)
    column._last_s = torch.zeros(1, 8)
    column.sst.zero_()
    column.w_sst_in.fill_(0.5)
    before = column.w_sst_in.clone()

    column.inject_apical_error(torch.ones(1, 8), f_mod=1.0)

    torch.testing.assert_close(column.w_sst_in, before)


def test_zero_chemical_gain_blocks_pv_updates_including_weight_floor_clamp():
    column = _column()
    column.w_pv.fill_(0.1)
    column.w_pv_in.fill_(0.02)  # below the learning-time lower clamp
    column.w_sst_in.fill_(0.5)
    column._last_s = torch.ones(1, 8)
    before = column.w_pv_in.clone()

    column.step(torch.zeros(1, 4), torch.zeros(1, 8),
                f_mod=0.0, vip_mod=0.0, learn=True)

    torch.testing.assert_close(column.w_pv_in, before)


def _run_controlled_interneuron_learning(f_mod: float):
    column = _column()
    column._last_s = torch.ones(1, 8)
    column.w_pv.fill_(0.1)
    column.w_pv_in.fill_(0.5)
    column.w_sst_in.fill_(0.5)
    before_pv = column.w_pv_in.clone()
    before_sst = column.w_sst_in.clone()

    neuron_step = column.pyr.step

    def force_observed_sst_activity(*args, **kwargs):
        out = neuron_step(*args, **kwargs)
        # A controlled nonzero post-step SST event and apical error isolate
        # weight attribution/counters from the sensory dynamics under review.
        column.sst.fill_(0.5)
        column.pyr.v_a.fill_(column.pyr.cfg.e_l + 10.0)
        return out

    column.pyr.step = force_observed_sst_activity
    column.step(torch.zeros(1, 4), torch.zeros(1, 8),
                f_mod=f_mod, vip_mod=0.0, learn=True)
    return (column.w_pv_in - before_pv,
            column.w_sst_in - before_sst,
            column.last_phase1_stats)


def test_inhibitory_plasticity_scales_with_chemical_gain_and_counts_sst():
    pv_half, sst_half, stats_half = _run_controlled_interneuron_learning(0.5)
    pv_full, sst_full, stats_full = _run_controlled_interneuron_learning(1.0)

    assert torch.count_nonzero(pv_full) > 0
    assert torch.count_nonzero(sst_full) > 0
    torch.testing.assert_close(pv_half * 2.0, pv_full)
    torch.testing.assert_close(sst_half * 2.0, sst_full)

    expected_sst_updates = int(torch.count_nonzero(sst_full).item())
    assert stats_full["measured_sst_weight_updates"] == expected_sst_updates
    assert stats_full["measured_interneuron_weight_updates"] == (
        stats_full["measured_pv_weight_updates"] + expected_sst_updates)
    assert stats_full["measured_interneuron_rows_updated"] == (
        stats_full["measured_pv_rows_updated"]
        + stats_full["measured_sst_rows_updated"])
