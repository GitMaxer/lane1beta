from __future__ import annotations

from types import SimpleNamespace

import torch
import pytest

from ziwago.config import USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.column import CorticalColumn
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14


def _small_moe() -> SparselyGatedCorticalMoE:
    cortex = SparselyGatedCorticalMoE(
        n_columns=2, neurons_per_column=32, n_in=32, seed=91,
    )
    for column in cortex.columns:
        column.pyr.cfg.stochastic = False
        column.pyr.cfg.background_poisson_hz = 0.0
    return cortex


def test_metabolic_gate_survives_reset_and_is_enabled_on_fresh_moe():
    cortex = _small_moe()
    for column in cortex.columns:
        neuron = column.pyr
        assert neuron.enable_elif_metabolic_gate is True
        neuron.reset_state(1)
        assert neuron.enable_elif_metabolic_gate is True
        neuron.external_energy = True
        neuron.energy.fill_(0.1)
        zeros = torch.zeros(1, neuron.n)
        neuron.step(zeros, zeros, zeros, zeros)
        assert neuron.last_down_phase_fraction == 1.0


def test_legacy_moe_gate_configuration_is_migrated_explicitly():
    cortex = _small_moe()
    cortex.columns[0].pyr.enable_elif_metabolic_gate = False
    legacy_snapshot = cortex.export_state_dict()
    legacy_snapshot["runtime_version"] = 1
    cortex.load_state_dict(legacy_snapshot)
    assert all(column.pyr.enable_elif_metabolic_gate for column in cortex.columns)


def test_ip_gain_changes_prediction_not_first_step_membrane_spikes():
    cfg = USNeuronCfg(stochastic=False, background_poisson_hz=0.0)
    low_gain = USNeuronPool(4, cfg, "low")
    high_gain = USNeuronPool(4, cfg, "high")
    low_gain.reset_state(1)
    high_gain.reset_state(1)
    low_gain.ip_gain.fill_(0.5)
    high_gain.ip_gain.fill_(2.0)
    low_gain.v_d.fill_(-48.0)
    high_gain.v_d.fill_(-48.0)
    zeros = torch.zeros(1, 4)

    low = low_gain.step(zeros, zeros, zeros, zeros)
    high = high_gain.step(zeros, zeros, zeros, zeros)

    torch.testing.assert_close(low.v_s, high.v_s)
    torch.testing.assert_close(low.s, high.s)
    assert not torch.allclose(low.rate_d, high.rate_d)


def _near_plateau_tree() -> DendriticTree:
    tree = DendriticTree(
        n_neurons=1, n_in=1, n_branch=1, theta_ca=-25.0,
        bac_window=5.0, theta_drop=10.0, plateau_ms=60.0,
        enable_deep_7level=False, seed=7,
    )
    tree.w_syn.fill_(-0.5)
    tree.branch_v.fill_(-28.0)
    return tree


def test_previous_tick_soma_spike_reaches_bac_threshold_this_dendrite_tick():
    x = torch.ones(1, 1)
    no_bap = _near_plateau_tree()
    no_bap.step(x, torch.zeros(1, 1), dt=1.0)
    assert no_bap.plateau.item() == 0.0

    with_bap = _near_plateau_tree()
    with_bap.step(x, torch.ones(1, 1), dt=1.0)
    assert with_bap.plateau.item() == 60.0
    assert with_bap.bap_time.item() == 1.0


def test_column_local_activity_uses_normalized_predictive_rate():
    column = CorticalColumn(
        zcfg=ZoneCfg(name="SENS", g=0.5, n_neurons=8, n_pv=2, n_sst=2, n_vip=2),
        n_in=4, n_fb=8,
        ncfg=USNeuronCfg(stochastic=False, background_poisson_hz=0.0, phi_max=100.0),
        scfg=USSynapseCfg(density=1.0), seed=13,
    )
    column.reset_state(1)
    column._mod_ctx = {"ach": 0.5, "ne": 0.3}
    captured = {}
    original_step = column.pyr.step
    original_activity_update = column._update_local_activity_statistics

    def capture_neuron_step(*args, **kwargs):
        out = original_step(*args, **kwargs)
        captured["out"] = out
        return out

    def capture_activity(value):
        captured["activity"] = value
        return original_activity_update(value)

    column.pyr.step = capture_neuron_step
    column._update_local_activity_statistics = capture_activity
    column.step(torch.zeros(1, 4), torch.zeros(1, 8), f_mod=0.0, vip_mod=0.0, learn=False)

    out = captured["out"]
    expected = 0.5 * out.s.float().mean() + 0.5 * (out.rate_d.float() / 100.0).clamp(0, 1).mean()
    assert captured["activity"] == pytest.approx(float(expected))


def test_batch_dendritic_learning_preserves_within_example_pairing():
    tree = DendriticTree(n_neurons=1, n_in=1, n_branch=1,
                         enable_deep_7level=False, seed=2)
    x = torch.tensor([[1.0], [0.0]])
    tree.step(x, torch.zeros(2, 1))
    tree._last_branch_act.fill_(1.0)
    tree._last_on.zero_()
    tree._last_on[0, 0, 0] = 1.0
    before_w = tree.w_syn.clone()
    before_alpha = tree.alpha.clone()

    # Input and error occur in opposite samples. E[x*e] is zero, while
    # E[x]E[e] is nonzero and would create a spurious update.
    error = torch.tensor([[0.0], [1.0]])
    before_apical = tree.w_apical_gate.clone()
    tree.learn(error=error, apical_error=error, x_in=x)

    torch.testing.assert_close(tree.w_syn, before_w, rtol=0.0, atol=0.0)
    torch.testing.assert_close(tree.w_apical_gate, before_apical, rtol=0.0, atol=0.0)
    assert torch.all(tree.alpha > before_alpha)


def test_somatic_training_error_is_invalidated_during_inference():
    cortex = _small_moe()
    for column in cortex.columns:
        column.dendrite.last_somatic_fep_error = 0.9
        column.dendrite.last_somatic_fep_error_available = True

    out = cortex.step(torch.ones(32), learn=False)

    assert out.mean_somatic_fep_error == 0.0
    assert all(column.dendrite.last_somatic_fep_error == 0.0
               and not column.dendrite.last_somatic_fep_error_available
               for column in cortex.columns)
    assert out.zone_prediction_error is not None
    assert out.zone_event_frames[0].prediction_error_by_zone is not None
    torch.testing.assert_close(
        out.zone_prediction_error,
        out.zone_event_frames[0].prediction_error_by_zone,
    )


def test_son_helper_reads_current_zone_error_not_dendrite_diagnostic():
    organism = object.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    organism.moe_cortex = SimpleNamespace(n_columns=2)
    out = SimpleNamespace(zone_prediction_error=torch.tensor([0.2, 0.7]))
    errors = organism._son_prediction_errors_from_output(out)
    torch.testing.assert_close(errors, torch.tensor([0.2, 0.7]))

