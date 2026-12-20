import math

import torch

from test_v19_spiking_language import small_moe
from ziwago.config import PathologyCfg
from ziwago.cortex.column import _advance_pathology_state, _new_pathology_state


def _step_monitor(state, cfg, *, rate, sigma=1.0, energy_fraction=0.0,
                  exc=1.0, inh=1.0, dt_ms=1.0):
    neurons = 100
    return _advance_pathology_state(
        state, cfg,
        spike_count=round(rate * neurons), neuron_count=neurons,
        local_sigma=sigma, low_energy_fraction=energy_fraction,
        excitatory_drive=exc, inhibitory_drive=inh, dt_ms=dt_ms)


def test_detector_flags_sustained_silence_and_clears_on_recovery():
    state = _new_pathology_state()
    cfg = PathologyCfg(sigma_coma_ms=4, sigma_epilepsy_ms=3)

    for _ in range(4):
        report = _step_monitor(state, cfg, rate=0.0)
    assert report["status"] == "alarm"
    assert "firing_silence" in report["active_flags"]
    assert report["episode_counts"]["firing_silence"] == 1

    for _ in range(8):
        report = _step_monitor(state, cfg, rate=0.03)
    assert report["status"] == "stable"
    assert report["active_flags"] == []
    assert report["episode_counts"]["firing_silence"] == 1
    assert not report["million_step_gate_passed"]


def test_detector_flags_sustained_high_rate_and_criticality():
    state = _new_pathology_state()
    cfg = PathologyCfg(sigma_epilepsy_ms=3, sigma_coma_ms=5)

    for _ in range(3):
        report = _step_monitor(state, cfg, rate=0.25, sigma=1.3)
    assert report["status"] == "alarm"
    assert {"firing_hyperactivity", "criticality_epilepsy"}.issubset(
        set(report["active_flags"]))

    for _ in range(4):
        report = _step_monitor(state, cfg, rate=0.03, sigma=1.0)
    assert report["active_flags"] == []
    assert report["episode_counts"]["firing_hyperactivity"] == 1
    assert report["episode_counts"]["criticality_epilepsy"] == 1


def test_detector_uses_conductance_balance_and_ignores_charge_near_ecl():
    state = _new_pathology_state()
    cfg = PathologyCfg(sigma_epilepsy_ms=2)

    report = _step_monitor(state, cfg, rate=0.03, exc=40.0, inh=1.0)
    assert report["status"] == "stable"
    assert report["last_ei_conductance_ratio"] == 40.0
    assert report["ei_conductance_ratio_alarm_range"] == [0.01, 100.0]

    for _ in range(2):
        report = _step_monitor(state, cfg, rate=0.03, exc=200.0, inh=1.0)
    assert "ei_imbalance" in report["active_flags"]


def test_detector_checks_finite_values_clamps_and_reports_sigma_reachability():
    state = _new_pathology_state()
    cfg = PathologyCfg()
    report = _advance_pathology_state(
        state, cfg, spike_count=1, neuron_count=100, local_sigma=math.nan,
        low_energy_fraction=0.0, excitatory_drive=1.0,
        inhibitory_drive=1.0, dt_ms=1.0)
    assert report["status"] == "invalid"
    assert report["invalid_samples"] == 1
    assert report["total_steps"] == 0

    report = _advance_pathology_state(
        state, cfg, spike_count=200, neuron_count=100, local_sigma=1.0,
        low_energy_fraction=2.0, excitatory_drive=-1.0,
        inhibitory_drive=0.0, dt_ms=20.0)
    assert report["clamp_events"] >= 4
    assert report["mean_firing_rate"] == 1.0
    assert report["sigma_alarm_reachability"] == "reachable"


def test_million_step_gate_requires_rate_band_and_no_collapse_episode():
    state = _new_pathology_state()
    state["total_steps"] = 999_999
    state["total_spikes"] = 2_999_997
    state["total_neuron_steps"] = 99_999_900
    state["elapsed_ms"] = 999_999.0
    state["window_elapsed_ms"] = 999.0
    state["window_spikes"] = 2_997
    state["window_neuron_steps"] = 99_900
    state["completed_rate_windows"] = 999
    state["target_rate_windows"] = 999
    cfg = PathologyCfg()

    report = _step_monitor(state, cfg, rate=0.03)
    assert report["total_steps"] == 1_000_000
    assert report["mean_firing_rate"] == 0.03
    assert report["million_step_gate_passed"]

    state["episode_counts"]["firing_silence"] = 1
    report = _step_monitor(state, cfg, rate=0.03)
    assert not report["million_step_gate_passed"]


def test_million_step_gate_requires_every_rate_window_and_no_invalid_sample():
    state = _new_pathology_state()
    state["total_steps"] = 999_999
    state["total_spikes"] = 2_999_997
    state["total_neuron_steps"] = 99_999_900
    state["elapsed_ms"] = 999_999.0
    state["window_elapsed_ms"] = 999.0
    state["window_spikes"] = 2_997
    state["window_neuron_steps"] = 99_900
    state["completed_rate_windows"] = 999
    state["target_rate_windows"] = 998

    report = _step_monitor(state, PathologyCfg(), rate=0.03)

    assert report["completed_rate_windows"] == 1000
    assert not report["all_completed_rate_windows_in_band"]
    assert not report["million_step_gate_passed"]

    state["target_rate_windows"] = 999
    state["invalid_samples"] = 1
    report = _step_monitor(state, PathologyCfg(), rate=0.03)
    assert not report["million_step_gate_passed"]


def test_sst_is_apical_only_and_ei_metrics_are_exposed():
    moe = small_moe()
    column = moe.columns[0]
    column.reset_state(1)
    column._mod_ctx = {}
    column._last_s = torch.zeros(1, column.zcfg.n_neurons)
    column.v_sst.fill_(1.0)
    original_step = column.pyr.step
    captured = {}

    def record_pathways(g_ampa, g_nmda, g_gaba, *args, **kwargs):
        captured["pv_soma"] = g_gaba.detach().clone()
        captured["sst_apical"] = kwargs["g_gaba_d"].detach().clone()
        return original_step(g_ampa, g_nmda, g_gaba, *args, **kwargs)

    column.pyr.step = record_pathways
    column.step(torch.ones(1, moe.n_in), torch.ones(1, moe.neurons_per_column),
                f_mod=0.0, vip_mod=0.0, learn=False)

    assert float(captured["pv_soma"].abs().sum()) == 0.0
    assert float(captured["sst_apical"].sum()) > 0.0
    stats = column.last_phase1_stats
    assert stats["pv_gaba_conductance_mean"] == 0.0
    assert stats["sst_apical_gaba_conductance_mean"] > 0.0
    assert math.isfinite(stats["ei_charge_ratio"])
    assert math.isfinite(stats["ei_conductance_ratio"])
    assert math.isfinite(stats["last_pathology_report"]["last_ei_conductance_ratio"])
    assert isinstance(stats["last_pathology_report"], dict)
    assert stats["last_pathology_report"]["total_steps"] == 1


def test_pv_k_wta_inhibits_nontopk_neurons_when_spikes_are_binary():
    moe = small_moe()
    column = moe.columns[0]
    column.reset_state(1)
    column._mod_ctx = {}
    column._last_s = torch.zeros(1, column.zcfg.n_neurons)
    column._last_s[0, 0] = 1.0
    column.w_pv.fill_(1.0)
    column.w_pv_in.fill_(1.0)
    captured = {}
    original_step = column.pyr.step

    def record_soma_inhibition(g_ampa, g_nmda, g_gaba, *args, **kwargs):
        captured["pv_soma"] = g_gaba.detach().clone()
        return original_step(g_ampa, g_nmda, g_gaba, *args, **kwargs)

    column.pyr.step = record_soma_inhibition
    column.step(torch.ones(1, moe.n_in), torch.zeros(1, moe.neurons_per_column),
                f_mod=0.0, vip_mod=0.0, learn=False)

    assert torch.count_nonzero(captured["pv_soma"]) > 0
    assert captured["pv_soma"][0, 0] == 0.0  # strongest spike spared
    assert torch.count_nonzero(captured["pv_soma"][0, 1:]) > 0
    assert column.last_phase1_stats["pv_gaba_conductance_mean"] > 0.0
