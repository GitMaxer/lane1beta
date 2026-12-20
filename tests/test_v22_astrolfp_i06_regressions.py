from __future__ import annotations

import copy

import pytest
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.cortex.column import CorticalColumn
from ziwago.cortex.lfp import EphapticLFP


def _column() -> CorticalColumn:
    column = CorticalColumn(
        zcfg=ZoneCfg(name="SENS", g=0.5, n_neurons=8, n_pv=2, n_sst=2, n_vip=2),
        n_in=4,
        n_fb=8,
        ncfg=USNeuronCfg(stochastic=False, background_poisson_hz=0.0),
        scfg=USSynapseCfg(density=1.0),
        seed=67,
    )
    column.reset_state(1)
    return column


def _lfp() -> EphapticLFP:
    return EphapticLFP(6, {
        "L23": slice(0, 2),
        "L5": slice(2, 4),
        "L6": slice(4, 6),
    })


def _snapshot(lfp: EphapticLFP):
    return (dict(lfp.layer_lfp), copy.deepcopy(lfp.history), lfp.ephaptic_mv.clone())


def _assert_snapshot(lfp: EphapticLFP, state) -> None:
    layer, history, field = state
    assert lfp.layer_lfp == layer
    assert lfp.history == history
    torch.testing.assert_close(lfp.ephaptic_mv, field)


def test_column_reset_reconciles_astrocytic_ca_stp_and_dendritic_threshold():
    column = _column()
    column.astrocyte.ca.fill_(0.5)
    column.astrocyte.apply_to_synapses(
        (column.w_ff, column.w_fb, column.w_rec), column.astrocyte.current_gate())
    column.astrocyte.apply_theta_ca_shift(column.dendrite)
    assert column.w_ff.stp_gain > 1.0
    assert column.dendrite.theta_ca < column.dendrite.theta_ca_base

    column.reset_state(1)

    assert torch.count_nonzero(column.astrocyte.ca) == 0
    assert column.dendrite.theta_ca == pytest.approx(column.dendrite.theta_ca_base)
    assert column.w_ff.stp_gain == pytest.approx(1.0)
    assert column.w_fb.stp_gain == pytest.approx(1.0)
    assert column.w_rec.stp_gain == pytest.approx(1.0)


def test_dormant_column_reconciles_derived_gates_before_next_forward():
    column = _column()
    column.astrocyte.ca.fill_(0.5)
    column.astrocyte.apply_to_synapses(
        (column.w_ff, column.w_fb, column.w_rec), column.astrocyte.current_gate())
    column.astrocyte.apply_theta_ca_shift(column.dendrite)

    column.advance_idle(5000.0)

    expected_gain = float(column.astrocyte.current_gate().mean().item())
    for synapse in (column.w_ff, column.w_fb, column.w_rec):
        assert synapse.stp_gain == pytest.approx(expected_gain)
    assert column.dendrite.theta_ca == pytest.approx(
        column.dendrite.theta_ca_base + column.astrocyte.theta_ca_shift())


def test_restore_migration_reconciles_and_reports_astrocytic_stp_gain():
    from test_v19_spiking_language import tiny_core

    core = tiny_core()
    column = core.moe_cortex.columns[0]
    column.astrocyte.ca.zero_()
    before_weights = [syn.w_slow.clone() for syn in
                      (column.w_ff, column.w_fb, column.w_rec)]
    for synapse in (column.w_ff, column.w_fb, column.w_rec):
        synapse.set_stp_gain(1.5)

    report = core.apply_restore_migrations()

    for synapse in (column.w_ff, column.w_fb, column.w_rec):
        assert synapse.stp_gain == pytest.approx(1.0)
    for before, synapse in zip(before_weights,
                               (column.w_ff, column.w_fb, column.w_rec)):
        torch.testing.assert_close(synapse.w_slow, before)
    reconciliation = report["astrocytic_stp_gain_reconciled"]
    assert len(reconciliation["synapses"]) == 3
    assert reconciliation["weights_changed"] is False
    assert reconciliation["transient_state_changed"] is True


def test_lfp_rejects_bad_inputs_without_partial_state_mutation():
    lfp = _lfp()
    currents = torch.ones(1, 6)
    lfp.step(currents, currents * 0.5, currents * 0.25)
    before = _snapshot(lfp)

    with pytest.raises(ValueError, match="finite and nonnegative"):
        lfp.step(currents, currents, currents, dt=-1.0)
    _assert_snapshot(lfp, before)

    nonfinite = currents.clone()
    nonfinite[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        lfp.step(nonfinite, currents, currents)
    _assert_snapshot(lfp, before)

    with pytest.raises(ValueError, match="same shape"):
        lfp.step(currents, torch.ones(1, 5), currents)
    _assert_snapshot(lfp, before)

    with pytest.raises(ValueError, match="share device and dtype"):
        lfp.step(currents, currents.double(), currents)
    _assert_snapshot(lfp, before)


def test_lfp_zero_dt_is_a_noop_and_reset_preserves_device_dtype():
    lfp = _lfp()
    currents = torch.ones(1, 6)
    lfp.step(currents, currents * 0.5, currents * 0.25)
    before = _snapshot(lfp)

    result = lfp.step(currents, currents, currents, dt=0.0)

    _assert_snapshot(lfp, before)
    torch.testing.assert_close(result, before[2])
    lfp.reset_state(batch=2, dtype=torch.float64)
    assert lfp.ephaptic_mv.shape == (2, 6)
    assert lfp.ephaptic_mv.dtype == torch.float64
    assert all(not entries for entries in lfp.history.values())


def test_lfp_rejects_invalid_tau_and_layer_ranges():
    with pytest.raises(ValueError, match="tau_ms"):
        EphapticLFP(6, {"L23": slice(0, 6)}, tau_ms=float("nan"))
    with pytest.raises(ValueError, match="layer slice"):
        EphapticLFP(6, {"L23": slice(-1, 3)})
