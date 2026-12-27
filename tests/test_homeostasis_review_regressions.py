from __future__ import annotations

from collections import deque

import pytest
import torch

from ziwago.config import HomeostasisCfg, USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.core.criticality import CriticalityMonitor
from ziwago.cortex.column import CorticalColumn
from ziwago.homeostasis.controller import HomeostaticController
from ziwago.organism.integrated import IntegrationConfig, IntegratedOrganism
from test_v19_spiking_language import tiny_core


def _column(name: str) -> CorticalColumn:
    column = CorticalColumn(
        zcfg=ZoneCfg(name=name, g=0.5, n_neurons=8, n_pv=2, n_sst=2, n_vip=2),
        n_in=4,
        n_fb=8,
        ncfg=USNeuronCfg(stochastic=False),
        scfg=USSynapseCfg(density=1.0),
        seed=19,
    )
    column.reset_state(1)
    return column


def test_regulator_updates_scale_with_elapsed_time_not_call_count():
    cfg = HomeostasisCfg(wnorm_every=0)
    one_step = _column("SENS")
    two_steps = _column("SENS")
    one_step.pyr.met_gain = two_steps.pyr.met_gain = 1.5

    HomeostaticController(cfg).regulate([one_step], sigma=1.5, dt_ms=32.0)
    controller = HomeostaticController(cfg)
    controller.regulate([two_steps], sigma=1.5, dt_ms=16.0)
    controller.regulate([two_steps], sigma=1.5, dt_ms=16.0)

    torch.testing.assert_close(one_step.w_ff.u_syn, two_steps.w_ff.u_syn)
    torch.testing.assert_close(one_step.w_pv_in, two_steps.w_pv_in)
    assert one_step.pyr.met_gain == pytest.approx(two_steps.pyr.met_gain)


def test_read_only_regulation_changes_transient_resources_but_not_inhibitory_weights():
    column = _column("SENS")
    controller = HomeostaticController(HomeostasisCfg(wnorm_every=1))
    before_u = column.w_ff.u_syn.clone()
    before_pv = column.w_pv_in.clone()
    before_slow = column.w_ff.w_slow.clone()

    report = controller.regulate(
        [column], sigma=1.5, dt_ms=32.0, allow_weight_updates=False)

    assert not torch.equal(column.w_ff.u_syn, before_u)
    torch.testing.assert_close(column.w_pv_in, before_pv)
    torch.testing.assert_close(column.w_ff.w_slow, before_slow)
    assert report["allow_weight_updates"] is False
    assert report["synaptic_scaling"]["status"] == "blocked_weight_updates_disabled"


def test_slow_weight_scaling_period_tracks_elapsed_time_across_controller_cadence():
    cfg = HomeostasisCfg(wnorm_every=2, regulation_reference_dt_ms=32.0)
    coarse, fine = _column("SENS"), _column("SENS")
    coarse_controller = HomeostaticController(cfg)
    fine_controller = HomeostaticController(cfg)
    coarse_events = fine_events = 0

    for _ in range(2):
        report = coarse_controller.regulate([coarse], sigma=1.5, dt_ms=64.0)
        coarse_events += report["synaptic_scaling"]["status"] == "applied"
    for _ in range(4):
        report = fine_controller.regulate([fine], sigma=1.5, dt_ms=32.0)
        fine_events += report["synaptic_scaling"]["status"] == "applied"

    assert coarse_events == fine_events == 2
    torch.testing.assert_close(coarse.w_ff.w_slow, fine.w_ff.w_slow)
    assert coarse_controller._wnorm_elapsed_ms == pytest.approx(0.0)
    assert fine_controller._wnorm_elapsed_ms == pytest.approx(0.0)


def test_slow_weight_scaling_applies_every_elapsed_period():
    cfg = HomeostasisCfg(wnorm_every=2, regulation_reference_dt_ms=32.0)
    coarse, fine = _column("SENS"), _column("SENS")
    coarse_controller = HomeostaticController(cfg)
    fine_controller = HomeostaticController(cfg)

    coarse_report = coarse_controller.regulate([coarse], sigma=1.5, dt_ms=144.0)
    fine_reports = [
        fine_controller.regulate([fine], sigma=1.5, dt_ms=dt)
        for dt in (64.0, 64.0, 16.0)
    ]

    assert coarse_report["synaptic_scaling"]["status"] == "applied"
    assert sum(report["synaptic_scaling"]["status"] == "applied"
               for report in fine_reports) == 2
    torch.testing.assert_close(coarse.w_ff.w_slow, fine.w_ff.w_slow)
    assert coarse_controller._wnorm_elapsed_ms == pytest.approx(16.0)
    assert fine_controller._wnorm_elapsed_ms == pytest.approx(16.0)


def test_integrated_inference_passes_read_only_gate_to_homeostatic_controller():
    from unittest.mock import patch

    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(homeostasis_interval_ms=1))
    life = core.life
    life.training_active = False
    life.criticality = {
        "available": True, "estimate": 1.5, "reason": "test_measurement",
        "sigma_target": life.cfg.criticality_target,
        "sigma_error": 1.5 - life.cfg.criticality_target,
    }
    with patch.object(life, "_measure_criticality", return_value=life.criticality), \
            patch.object(life.homeostatic, "regulate", wraps=life.homeostatic.regulate) as regulate:
        life.tick(core, torch.ones(core.moe_cortex.n_in))

    assert regulate.call_count == 1
    assert regulate.call_args.kwargs["allow_weight_updates"] is False


def test_integration_keeps_reference_dt_fixed_when_regulation_cadence_changes():
    organism = IntegratedOrganism(
        n_zones=1, n_input=4, n_neurons=8,
        cfg=IntegrationConfig(homeostasis_interval_ms=64))
    assert organism.cfg.homeostasis_interval_ms == 64
    assert organism.homeostatic.cfg.regulation_reference_dt_ms == 32.0


def test_restore_migration_materializes_homeostasis_timing_defaults():
    core = tiny_core()
    controller_cfg = core.life.homeostatic.cfg
    integration_cfg = core.life.cfg
    controller_fields = (
        "regulation_reference_dt_ms", "sigma_control_smoothing",
        "u_syn_depression_factor", "u_syn_potentiation_rate",
        "pv_in_depression_factor", "pv_in_potentiation_factor", "pv_in_min",
        "pv_in_max", "sigma_scaling_depression_factor",
        "sigma_scaling_potentiation_factor", "met_gain_depression_factor",
        "met_gain_potentiation_factor", "met_gain_min", "met_gain_max",
        "healthy_rate_band", "target_match_abs_tol",
    )
    for field_name in controller_fields:
        vars(controller_cfg).pop(field_name, None)
    vars(integration_cfg).pop("homeostasis_interval_ms", None)

    report = core.apply_restore_migrations()

    migrated = report["homeostasis_timing_config"]
    assert set(migrated["controller_fields"]) == set(controller_fields)
    assert migrated["integration_fields"] == {"homeostasis_interval_ms": 32}
    assert migrated["weights_changed"] is False
    assert controller_cfg.regulation_reference_dt_ms == 32.0
    assert integration_cfg.homeostasis_interval_ms == 32


def test_zone_control_transitions_to_new_local_measurement_and_prunes_removed_columns():
    monitor = CriticalityMonitor(target_sigma=0.98)
    controller = HomeostaticController(
        HomeostasisCfg(sigma_control_smoothing=0.5, wnorm_every=0), monitor=monitor)
    sens, pfc = _column("SENS"), _column("PFC")
    controller.regulate([sens, pfc], sigma=0.5, dt_ms=32.0)
    assert controller.zone_effective_sigma["SENS"] == pytest.approx(0.5)

    monitor.push_local_columns({"SENS": 1.4})
    controller.regulate([sens], sigma=0.5, dt_ms=32.0)
    assert monitor.zone_measurement("SENS") == pytest.approx(1.4)
    assert controller.zone_effective_sigma["SENS"] == pytest.approx(0.95)
    assert set(controller.zone_report) == {"SENS"}
    assert "PFC" not in controller.zone_effective_sigma
    assert controller.zone_report["SENS"]["sigma_measured"] == pytest.approx(1.4)

    monitor.push_local_columns({"SENS": 0.6})
    controller.regulate([sens], sigma=0.5, dt_ms=32.0)
    assert controller.zone_effective_sigma["SENS"] == pytest.approx(0.775)


def test_duplicate_expert_labels_migrate_to_independent_zone_state_keys():
    label = "Col0_SYNTAX_BA44"
    first, second = _column(label), _column(label)
    monitor = CriticalityMonitor(target_sigma=0.98)
    controller = HomeostaticController(HomeostasisCfg(
        sigma_control_smoothing=0.5, wnorm_every=0), monitor=monitor)
    # Simulate the single name-keyed value stored by an older runtime.
    controller.zone_effective_sigma[label] = 1.0
    monitor.zone_sigmas[label] = 1.0
    monitor.zone_sigma_ready[label] = True
    monitor.zone_activity_mean[label] = 1.5
    monitor.zone_activity[label] = deque([1.0, 2.0], maxlen=8)

    report = controller.regulate([first, second], sigma=1.0, dt_ms=32.0)
    key0, key1 = "zone:0:" + label, "zone:1:" + label

    assert set(controller.zone_effective_sigma) == {key0, key1}
    assert set(controller.zone_report) == {key0, key1}
    assert set(report["intrinsic_plasticity"]["by_column"]) == {key0, key1}
    assert report["zone_identity_migrations"]["controller_values_copied"] == 2
    assert report["zone_identity_migrations"]["monitor_values_copied"] == 8
    assert monitor.zone_measurement(key0) == pytest.approx(1.0)
    assert monitor.zone_measurement(key1) == pytest.approx(1.0)
    monitor.zone_activity[key0].append(3.0)
    assert list(monitor.zone_activity[key1]) == [1.0, 2.0]

    # After migration, each zone can receive and retain a distinct measurement.
    monitor.push_local_columns({key0: 1.4, key1: 0.6})
    controller.regulate([first, second], sigma=1.0, dt_ms=32.0)
    assert controller.zone_effective_sigma[key0] == pytest.approx(1.2)
    assert controller.zone_effective_sigma[key1] == pytest.approx(0.8)


def test_missing_rate_data_is_none_and_met_gain_is_aggregated():
    first, second = _column("SENS"), _column("PFC")
    first.pyr.r_ip = torch.empty(0)
    second.pyr.r_ip = torch.empty(0)
    first.pyr.met_gain = 0.5
    second.pyr.met_gain = 1.5

    report = HomeostaticController(HomeostasisCfg(wnorm_every=0)).regulate(
        [first, second], sigma=0.98)

    assert report["intrinsic_plasticity"]["by_column"]["SENS"]["rate_ema_mean"] is None
    assert report["intrinsic_plasticity"]["rate_ema_mean"] is None
    assert report["met_gain"] == pytest.approx(1.0)
    assert report["met_gain_by_column"] == {"SENS": 0.5, "PFC": 1.5}
    assert "istdp" not in report
    assert "istdp_rate_error_proxy" in report


def test_pathology_status_does_not_claim_measurement_without_eligible_rows():
    column = _column("SENS")
    for synapse in (column.w_ff, column.w_fb, column.w_rec):
        synapse.mask.fill_(False)
        synapse.w_slow.zero_()

    report = HomeostaticController(HomeostasisCfg(wnorm_every=1)).regulate(
        [column], sigma=0.98, dt_ms=32.0)

    assert report["synaptic_scaling"]["status"] == "no_valid_rows"
    assert report["synaptic_weight_pathology"]["status"] == "no_valid_rows"
    assert report["synaptic_weight_pathology"]["events"] == 0


def test_pathology_events_split_explosion_from_collapse():
    column = _column("SENS")
    with torch.no_grad():
        active_rows = torch.nonzero(column.w_ff.mask.any(dim=1), as_tuple=False).flatten()
        row = int(active_rows[0])
        column.w_ff.w_slow[row].zero_()
        row2 = int(active_rows[1])
        col2 = int(torch.nonzero(column.w_ff.mask[row2], as_tuple=False)[0])
        column.w_ff.w_slow[row2, col2] = 1_500.0

    report = HomeostaticController(HomeostasisCfg(wnorm_every=1)).regulate(
        [column], sigma=0.98, dt_ms=32.0)
    pathology = report["synaptic_weight_pathology"]

    assert pathology["explosion_events"] >= 1
    assert pathology["collapse_events"] >= 1
    assert pathology["events"] == pathology["explosion_events"] + pathology["collapse_events"]


def test_invalid_regulation_source_and_reversed_factor_polarity_fail_loudly():
    with pytest.raises(TypeError, match="source cannot be None"):
        HomeostaticController.resolve_columns(None)
    with pytest.raises(ValueError, match="direction inconsistent"):
        HomeostasisCfg(u_syn_depression_factor=1.01)
