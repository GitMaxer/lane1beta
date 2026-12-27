from __future__ import annotations

import math
from collections import deque

import pytest
import torch

from ziwago.config import HomeostasisCfg
from ziwago.core.criticality import CriticalityMonitor
from ziwago.homeostasis.controller import HomeostaticController
from ziwago.organism.integrated import IntegrationConfig, IntegratedOrganism
from test_homeostasis_review_regressions import _column


def test_integration_criticality_window_sizes_global_and_zonal_histories():
    organism = IntegratedOrganism(
        n_zones=1, n_input=4, n_neurons=8,
        cfg=IntegrationConfig(criticality_window=64))

    assert organism._criticality_monitor.activity.maxlen == 64
    organism._criticality_monitor.push_zones({"SENS": torch.tensor([1.0, 0.0])})
    assert organism._criticality_monitor.zone_activity["SENS"].maxlen == 64


def test_measurement_reconciles_legacy_snapshot_windows_and_keeps_recent_samples():
    organism = IntegratedOrganism(
        n_zones=1, n_input=4, n_neurons=8,
        cfg=IntegrationConfig(criticality_window=64))
    monitor = organism._criticality_monitor
    monitor.activity = deque(range(80), maxlen=2000)
    monitor.zone_activity["SENS"] = deque(range(80), maxlen=600)

    organism._measure_criticality()

    assert monitor.activity.maxlen == 64
    assert list(monitor.activity) == list(range(17, 80)) + [0.0]
    assert monitor.zone_activity["SENS"].maxlen == 64
    assert list(monitor.zone_activity["SENS"]) == list(range(16, 80))


@pytest.mark.parametrize("kwargs", [
    {"k_max": 0},
    {"k_max": True},
    {"window_size": 22},
    {"window_size": 32.0},
    {"novel_quantile": float("nan")},
    {"novel_quantile": 1.01},
    {"target_sigma": float("inf")},
])
def test_monitor_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        CriticalityMonitor(**kwargs)


def test_invalid_spike_activity_is_rejected_before_history_or_avalanche_mutation():
    monitor = CriticalityMonitor(k_max=4, window_size=32)
    monitor.push(torch.tensor([1.0]), torch.tensor([0.0]))
    before_activity = list(monitor.activity)
    before_avalanche = (monitor._cur_size, monitor._cur_dur, monitor._in_avalanche,
                        list(monitor.aval_sizes), list(monitor.aval_durs))

    for bad in (torch.tensor([float("nan")]), torch.tensor([float("inf")]),
                torch.tensor([-1.0]),
                torch.tensor([2e38, 2e38], dtype=torch.float32)):
        with pytest.raises(ValueError):
            monitor.push(bad, torch.tensor([0.0]))
        assert list(monitor.activity) == before_activity
        assert (monitor._cur_size, monitor._cur_dur, monitor._in_avalanche,
                list(monitor.aval_sizes), list(monitor.aval_durs)) == before_avalanche


def test_overflowing_zonal_activity_does_not_partially_advance_histories():
    monitor = CriticalityMonitor(k_max=4, window_size=32)

    with pytest.raises(ValueError, match="total"):
        monitor.push_zones({
            "SENS": torch.tensor([1.0]),
            "PFC": torch.tensor([2e38, 2e38], dtype=torch.float32),
        })

    assert monitor.zone_activity == {}
    assert monitor.zone_sigma_ready == {}


def test_invalid_zonal_batch_does_not_partially_advance_histories():
    monitor = CriticalityMonitor(k_max=4, window_size=32)

    with pytest.raises(ValueError, match="finite"):
        monitor.push_zones({
            "SENS": torch.tensor([1.0]),
            "PFC": torch.tensor([float("nan")]),
        })

    assert monitor.zone_activity == {}
    assert monitor.zone_sigma_ready == {}


def test_invalid_local_sigma_batch_does_not_partially_mark_measurements_ready():
    monitor = CriticalityMonitor(k_max=4, window_size=32)
    before_sigma = monitor.sigma_hat

    with pytest.raises(ValueError, match=r"\[0, 3\]"):
        monitor.push_local_columns({"SENS": 1.1, "PFC": float("nan")})

    assert monitor.zone_sigmas == {}
    assert monitor.zone_sigma_ready == {}
    assert monitor.sigma_hat == before_sigma
    assert monitor.sigma_hat_ready is False


@pytest.mark.parametrize("kwargs", [
    {"target_sigma": float("nan")},
    {"sigma_tol": -0.01},
    {"sigma_tol": float("inf")},
    {"sigma_lo": 1.1, "sigma_hi": 1.0},
    {"mr_kmax": 0},
    {"mr_kmax": True},
    {"target_spike_rate": float("nan")},
])
def test_homeostasis_config_rejects_invalid_criticality_contract(kwargs):
    with pytest.raises(ValueError):
        HomeostasisCfg(**kwargs)


def test_controller_does_not_act_on_stale_monitor_value_or_mutate_state():
    monitor = CriticalityMonitor(k_max=4, window_size=32)
    monitor.sigma_hat = 1.5  # retained for telemetry, but explicitly not ready
    monitor.sigma_hat_ready = False
    controller = HomeostaticController(HomeostasisCfg(wnorm_every=1), monitor=monitor)
    column = _column("SENS")
    before = {
        "tick": controller._tick,
        "u_syn": column.w_ff.u_syn.clone(),
        "w_slow": column.w_ff.w_slow.clone(),
        "pv": column.w_pv_in.clone(),
        "met_gain": column.pyr.met_gain,
        "elapsed": getattr(controller, "_wnorm_elapsed_ms", None),
    }

    with pytest.raises(ValueError, match="not ready"):
        controller.regulate([column], sigma=None, dt_ms=32.0)

    assert controller._tick == before["tick"]
    torch.testing.assert_close(column.w_ff.u_syn, before["u_syn"])
    torch.testing.assert_close(column.w_ff.w_slow, before["w_slow"])
    torch.testing.assert_close(column.w_pv_in, before["pv"])
    assert column.pyr.met_gain == before["met_gain"]
    assert getattr(controller, "_wnorm_elapsed_ms", None) == before["elapsed"]


def test_invalid_explicit_sigma_is_rejected_before_controller_tick():
    controller = HomeostaticController(HomeostasisCfg())
    column = _column("SENS")
    before_tick = controller._tick

    for sigma in (float("nan"), float("inf"), -0.1, 3.01):
        with pytest.raises(ValueError, match=r"\[0, 3\]"):
            controller.regulate([column], sigma=sigma)
        assert controller._tick == before_tick


@pytest.mark.parametrize(
    "inputs, expected_db",
    [
        ([0, 1, 5, 9, 10], 10.0 * math.log10(9.0)),
        ([0, 1, 10, 100, 1000], 20.0),
    ],
)
def test_dynamic_range_uses_inputs_at_ten_and_ninety_percent_response(
        inputs, expected_db):
    monitor = CriticalityMonitor()
    response = [0.0, 0.1, 0.5, 0.9, 1.0]
    assert monitor.dynamic_range(response, inputs) == pytest.approx(expected_db)


@pytest.mark.parametrize("responses, inputs", [
    ([0.0, 0.1, 0.5], [0.0, 1.0]),
    ([0.0, float("nan"), 1.0, 2.0], [1.0, 2.0, 3.0, 4.0]),
    ([0.0, 0.2, 0.1, 1.0], [1.0, 2.0, 3.0, 4.0]),
    ([0.0, 0.1, 0.5, 1.0], [0.0, 0.0, 2.0, 3.0]),
])
def test_dynamic_range_rejects_invalid_input_response_curves(responses, inputs):
    with pytest.raises(ValueError):
        CriticalityMonitor().dynamic_range(responses, inputs)

