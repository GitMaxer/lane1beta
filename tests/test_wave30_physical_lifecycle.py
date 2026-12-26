"""CPU evidence for exact tick rollback, sleep-clock receipts and MR lifecycle."""
from collections import deque
import random

import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from test_v20_organism_composition import build_flat
from ziwago.core.criticality import CriticalityMonitor
from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256


def test_first_tick_late_failure_restores_full_snapshot_and_all_cpu_rng(monkeypatch):
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    life = core.life
    before = data_sha256(life.export_tick_snapshot(core))

    def fail():
        # Late in the real first tick, after cortical/hippocampal/SON mutation.
        random.random()
        np.random.random()
        torch.rand(3)
        raise RuntimeError("cold late fault")

    with monkeypatch.context() as m:
        m.setattr(life, "_measure_criticality", fail)
        with pytest.raises(RuntimeError, match="cold late fault"):
            life.atomic_tick(core, torch.ones(64))
    assert life.torn_tick_report is None
    assert data_sha256(life.export_tick_snapshot(core)) == before
    assert int(core.chemistry.tick) == 0
    assert int(core.moe_cortex.global_clock_tick) == 0
    life.tick(core, torch.ones(64))
    assert int(core.chemistry.tick) == 1
    assert int(core.moe_cortex.global_clock_tick) == 1


def test_callback_installed_atomic_tick_fails_closed_before_mutation():
    # Real external wrapper installs the production SWS/REM callback, which
    # writes readout weights and outer dreamer state beyond the local roots.
    wrapper = build_flat()
    core, life, chem = wrapper.core_organism, wrapper.core_organism.life, wrapper.core_organism.chemistry
    readout = core.dendritic_plateau_readout
    readout._ensure_token_col(1)
    readout.w_dend_out[:,0].fill_(1)
    chem.request_sleep()
    wrapper._on_sleep_phase('awake','nrem')
    chem.phase_elapsed_ms = chem.physiology_cfg.nrem_min_ms
    chem.process_s = 0.
    chem.zone_atp.fill_(1.)
    chem.s.ox = .6
    chem.vlpo = 0.
    before = data_sha256(core.export_runtime_state())
    with pytest.raises(RuntimeError, match="nontransactional external sleep callback"):
        life.atomic_tick(core, torch.ones(64))
    with pytest.raises(RuntimeError, match="nontransactional external sleep callback"):
        life.export_tick_snapshot(core)
    assert data_sha256(core.export_runtime_state()) == before
    assert life.torn_tick_report is None
    assert chem.phase == 'nrem'
    # Ordinary fail-stop tick still runs the normal callback; no sleep policy
    # was removed or turned into a no-op to make the atomic guard convenient.
    before_weights = readout.w_dend_out[:,0].clone()
    life.tick(core, torch.ones(64))
    assert chem.phase == 'rem'
    assert torch.allclose(readout.w_dend_out[:,0], before_weights * .992)


def test_requested_sleep_counts_one_physical_tick_and_keeps_boundary_admission():
    wrapper = build_flat()
    core = wrapper.core_organism
    core.chemistry.zone_ado.fill_(.9)
    core.chemistry.s.ach = .2
    before = core.chemistry.tick
    report = wrapper.sleep_cycle(max_ticks=1)
    gate = report['hippocampus_swr_gate']
    assert core.chemistry.tick - before == gate['nrem_ticks'] == 1
    assert gate['request_boundary_sample']['elapsed_nrem_ms'] == 0.
    assert gate['request_boundary_sample']['sample_source'] == 'request_boundary'
    assert gate['first_tick_sample']['elapsed_nrem_ms'] == 1.
    assert gate['joint_gate_ticks'] <= gate['nrem_ticks']
    assert gate['swr_attempted']
    assert gate['swr_attempt_sample_source'] == 'request_boundary'


def test_direct_request_recovers_actual_bout_onset_and_discards_stale_report():
    wrapper = build_flat()
    core, life, chem = wrapper.core_organism, wrapper.core_organism.life, wrapper.core_organism.chemistry
    life.tick(core, torch.zeros(64))
    previous_tick, previous_ms = chem.tick, chem.time_ms
    life.sleep_report = {'started_ms': -100., 'started_tick': -10,
                         'hippocampus_swr_gate': {'swr_attempted': True}, 'stale': True}
    chem.request_sleep()  # No wrapper callback was invoked at the boundary.
    report = wrapper.sleep_cycle(max_ticks=2)
    gate = report['hippocampus_swr_gate']
    assert 'stale' not in report
    assert report['started_ms'] == previous_ms
    assert report['started_tick'] == previous_tick
    assert report['onset_provenance'] == 'physiology_transition'
    assert gate['nrem_ticks'] == 2
    assert gate['last_sample']['elapsed_nrem_ms'] == 2.
    assert 'request_boundary_sample' not in gate  # No synthetic boundary observation.


def test_monitor_replacement_rebinds_controller_and_retains_existing_history():
    life = IntegratedOrganism(2, 64, 32, cfg=IntegrationConfig(criticality_window=64))
    original = life.homeostatic.monitor
    original.push(torch.tensor([2.]), torch.tensor([1.]))
    life._criticality_monitor = None
    life._measure_criticality()
    assert life._criticality_monitor is life.homeostatic.monitor is original
    assert list(original.activity) == [2.,0.]
    replacement = CriticalityMonitor(window_size=64)
    life._criticality_monitor = replacement
    life.cfg.criticality_target = .8
    life._measure_criticality()
    assert life.homeostatic.monitor is replacement
    assert life.criticality['sigma_target'] == life.homeostatic.target_sigma == replacement.target_sigma == .8
    assert replacement.sigma_hat_ready is False


def test_warm_window_cache_cannot_ignore_changed_zone_geometry():
    life = IntegratedOrganism(2,64,32,cfg=IntegrationConfig(criticality_window=64))
    monitor = life._criticality_monitor
    life._measure_criticality()  # Cache marker established for global window.
    monitor.zone_activity['zone'] = deque(range(80), maxlen=2000)
    life._measure_criticality()
    assert monitor.zone_activity['zone'].maxlen == 64
    assert list(monitor.zone_activity['zone']) == list(range(16, 80))
    assert monitor.zone_activity_mean['zone'] == pytest.approx((16+79)/2)


def test_window_truncation_invalidates_unobservable_measured_sigma():
    monitor = CriticalityMonitor(window_size=100)
    for i in range(100):
        x = torch.tensor([float(1+i//10 if i<68 else 0)])
        monitor.push(x,x)
        monitor.push_zones({'zone':x})
    assert monitor.sigma_hat_ready and monitor.zone_sigma_ready['zone']
    retained_estimate = monitor.sigma_hat
    monitor.configure_window(32)
    assert list(monitor.activity) == [0.] * 32
    assert list(monitor.zone_activity['zone']) == [0.] * 32
    assert not monitor.sigma_hat_ready
    assert monitor.zone_measurement('zone') is None
    assert monitor.zone_activity_mean['zone'] == 0.
    assert monitor.sigma_hat == retained_estimate  # Last value is not a new estimate.


def test_finite_elements_overflowed_sum_cannot_advance_monitor():
    monitor = CriticalityMonitor(window_size=32)
    huge = torch.full((2,), torch.finfo(torch.float32).max)
    assert torch.isfinite(huge).all() and not torch.isfinite(huge.sum())
    with pytest.raises(ValueError,match='total must be finite'):
        monitor.push(huge,torch.zeros(2))
    with pytest.raises(ValueError,match='total must be finite'):
        monitor.push_zones({'first':torch.ones(2),'bad':huge})
    assert not monitor.activity and not monitor.zone_activity


def test_local_tick_snapshot_refuses_pending_live_prediction_credit():
    from ziwago.cortex.spiking_language import _PREDICTIONS
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    life, loop = core.life, core.spiking_language_loop
    loop.ensure_tokens([1,2])
    out = life.tick(core, torch.ones(64))
    snapshot = life.export_tick_snapshot(core)
    loop.predict(out, loop.token_ids)
    assert loop in _PREDICTIONS
    before = data_sha256(core.export_runtime_state())
    for operation in (lambda: life.atomic_tick(core, torch.ones(64)),
                      lambda: life.export_tick_snapshot(core),
                      lambda: life.restore_tick_snapshot(core, snapshot)):
        with pytest.raises(RuntimeError, match='outstanding SLL prediction credit'):
            operation()
        assert loop in _PREDICTIONS
        assert data_sha256(core.export_runtime_state()) == before
        assert life.torn_tick_report is None


def test_resuming_same_nrem_bout_does_not_restart_observation():
    wrapper = build_flat()
    first = wrapper.sleep_cycle(max_ticks=1)
    gate = first['hippocampus_swr_gate']
    assert gate['nrem_ticks'] == 1
    second = wrapper.sleep_cycle(max_ticks=1)
    assert second['started_tick'] == first['started_tick']
    assert second['started_ms'] == first['started_ms']
    assert second['hippocampus_swr_gate'] is gate
    assert gate['nrem_ticks'] == 2
    assert gate['last_sample']['elapsed_nrem_ms'] == 2.
