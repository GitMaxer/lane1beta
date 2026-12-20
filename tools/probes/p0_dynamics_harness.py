"""Behavioral endurance probe for one live cortical microcircuit.

Run a short smoke probe first. The 1,000,000-step acceptance run is deliberately
explicit and should be launched through tools/limited_run.py on Windows.

Example:
  python tools/limited_run.py --ram-pct 55 --cpu-pct 50 --log runs/p0_endurance.log -- \
    python tools/probes/p0_dynamics_harness.py --steps 1000000 --output runs/p0_endurance.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _row_norm_summary(weights: torch.Tensor) -> Dict[str, float]:
    norms = weights.detach().float().norm(dim=1).cpu()
    qs = torch.quantile(norms, torch.tensor([0.05, 0.50, 0.95]))
    return {"p05": float(qs[0]), "p50": float(qs[1]), "p95": float(qs[2]),
            "max": float(norms.max()) if norms.numel() else 0.0}


def _finite_state(column) -> bool:
    tensors = [column.pyr.v_s, column.pyr.v_d, column.pyr.v_a, column.pyr.theta,
               column.pyr.theta_base, column.pyr.energy, column.pyr.ca,
               column.w_ff.w_fast, column.w_ff.w_slow,
               column.w_fb.w_fast, column.w_fb.w_slow,
               column.w_rec.w_fast, column.w_rec.w_slow,
               column.w_pv_in, column.w_sst_in]
    return all(bool(torch.isfinite(value).all()) for value in tensors)


def run_probe(*, steps: int, neurons: int, seed: int, window: int,
              target_rate: float, input_profile: str, learn: bool) -> Dict[str, Any]:
    from ziwago.config import HomeostasisCfg, USNeuronCfg, USSynapseCfg, ZoneCfg
    from ziwago.core.criticality import CriticalityMonitor
    from ziwago.cortex.column import CorticalColumn
    from ziwago.homeostasis.controller import HomeostaticController

    if steps < 1 or neurons < 8 or window < 1:
        raise ValueError("steps/window must be positive; neurons must be >= 8")
    if not 0.01 <= target_rate <= 0.05:
        raise ValueError("target_rate must lie in the requested 1-5% band")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    n_in = max(16, neurons)
    zone = ZoneCfg(name="P0_ENDURANCE", g=0.35, n_neurons=neurons,
                   n_pv=max(2, neurons // 8), n_sst=max(1, neurons // 16),
                   n_vip=max(1, neurons // 16))
    neuron_cfg = USNeuronCfg(stochastic=False, target_spike_rate=target_rate)
    column = CorticalColumn(zone, n_in, n_in, neuron_cfg, USSynapseCfg(), seed=seed)
    column.reset_state(batch=1)
    for synapse in (column.w_ff, column.w_fb, column.w_rec):
        synapse.externally_clocked = True
        synapse.learning_enabled = bool(learn)
    column.pyr.external_energy = True
    column.pyr.energy.fill_(1.0)
    column.pyr.ado_i.zero_()
    criticality = CriticalityMonitor(target_sigma=0.98)
    controller = HomeostaticController(
        HomeostasisCfg(target_sigma=0.98, target_spike_rate=target_rate,
                       wnorm_every=200), monitor=criticality)

    zero_fb = torch.zeros(1, n_in)
    previous_spikes = torch.zeros(1, neurons)
    window_spikes = 0.0
    window_active_steps = 0
    window_burst_steps = 0
    window_ei = []
    window_ei_charge = []
    window_exc_current = []
    window_inh_current = []
    window_pv_conductance = []
    window_sst_conductance = []
    window_e_exc_conductance = []
    window_i_conductance = []
    window_soma_voltage = []
    window_energy = []
    window_sigma = []
    windows: List[Dict[str, Any]] = []
    total_spikes = 0.0
    active_steps = 0
    burst_steps = 0
    finite = True
    max_silent_run = 0
    current_silent_run = 0
    controller_updates = 0
    scaling_events = 0
    scaling_measurements = 0
    scaling_event_reports: List[Dict[str, Any]] = []
    weight_pathology_events = 0
    last_controller_report: Dict[str, Any] = {}
    homeostasis_interval_ms = 32
    started = time.perf_counter()

    for tick in range(steps):
        x_ff = torch.zeros(1, n_in)
        if input_profile == "rotating_sparse":
            x_ff[0, (tick * 7 + seed) % n_in] = 1.0
            if tick % 11 == 0:
                x_ff[0, (tick * 7 + seed + n_in // 3) % n_in] = 0.5
        elif input_profile == "silence":
            pass
        elif input_profile == "burst_then_sparse":
            if tick < max(1, steps // 100):
                x_ff.fill_(1.0)
            else:
                x_ff[0, (tick * 7 + seed) % n_in] = 1.0
        else:
            raise ValueError(f"Unknown input profile: {input_profile}")

        # Match SparselyGatedCorticalMoE's production owner-clock contract:
        # one monotonic clock tick, explicit learning gate, and time advance
        # owned by the external cortical loop.
        column._mod_ctx = {
            "ach": 0.5, "ne": 0.3, "p_rel": 1.0, "a1_gain": 1.0,
            "gaba_tonic": 1.0, "lambda_atp": 0.0,
            "learning_enabled": bool(learn), "clock_tick": tick + 1,
            "is_sleep_tick": False,
        }
        out = column.step(x_ff, zero_fb, f_mod=0.1, vip_mod=0.1, learn=learn)
        spikes = out.s.detach().float()
        count = float(spikes.sum())
        rate = count / max(1, neurons)
        total_spikes += count
        active_steps += int(count > 0.0)
        burst_steps += int(rate > 0.20)
        window_spikes += count
        window_active_steps += int(count > 0.0)
        window_burst_steps += int(rate > 0.20)
        current_silent_run = current_silent_run + 1 if count == 0.0 else 0
        max_silent_run = max(max_silent_run, current_silent_run)

        stats = getattr(column, "last_phase1_stats", {})
        if isinstance(stats, dict):
            ei = stats.get("ei_conductance_ratio")
            if isinstance(ei, (int, float)) and math.isfinite(float(ei)):
                window_ei.append(float(ei))
            charge_ratio = stats.get("ei_charge_ratio")
            if isinstance(charge_ratio, (int, float)) and math.isfinite(float(charge_ratio)):
                window_ei_charge.append(float(charge_ratio))
            for values, key in (
                (window_exc_current, "excitatory_synaptic_current_mean"),
                (window_inh_current, "inhibitory_synaptic_current_mean"),
                (window_pv_conductance, "pv_gaba_conductance_mean"),
                (window_sst_conductance, "sst_apical_gaba_conductance_mean"),
                (window_e_exc_conductance, "excitatory_synaptic_conductance_mean"),
                (window_i_conductance, "inhibitory_synaptic_conductance_mean"),
                (window_soma_voltage, "soma_voltage_mean"),
            ):
                value = stats.get(key)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    values.append(float(value))
            window_energy.append(float(stats.get("local_energy_mean", 0.0)))
            window_sigma.append(float(stats.get("local_sigma", float("nan"))))

        controller.observe(spikes, previous_spikes)
        controller.observe_zones({column.name: spikes})
        previous_spikes = spikes
        if ((tick + 1) % homeostasis_interval_ms == 0
                and criticality.sigma_hat_ready):
            last_controller_report = controller.regulate(
                [column], sigma=criticality.sigma_hat,
                dt_ms=float(homeostasis_interval_ms))
            controller_updates += 1
            scaling_report = last_controller_report.get("synaptic_scaling", {})
            if bool(scaling_report.get("due", False)):
                scaling_measurements += 1
                if float(scaling_report.get("rows_scaled", 0.0)) > 0:
                    scaling_events += 1
                    scaling_event_reports.append({
                        "controller_tick": controller_updates,
                        "synaptic_scaling": scaling_report,
                        "weight_pathology": last_controller_report.get(
                            "synaptic_weight_pathology", {}),
                    })
            weight_pathology_events += int(
                last_controller_report.get("synaptic_weight_pathology", {}).get("events", 0))

        at_boundary = (tick + 1) % window == 0 or tick + 1 == steps
        if at_boundary:
            finite = finite and _finite_state(column)
            n_window = min(window, tick + 1 - len(windows) * window)
            rate_mean = window_spikes / max(1, n_window * neurons)
            e_cond_mean = statistics.fmean(window_e_exc_conductance) if window_e_exc_conductance else None
            i_cond_mean = statistics.fmean(window_i_conductance) if window_i_conductance else None
            e_current_mean = statistics.fmean(window_exc_current) if window_exc_current else None
            i_current_mean = statistics.fmean(window_inh_current) if window_inh_current else None
            weights = {
                "ff_slow_row_norm": _row_norm_summary(column.w_ff.w_slow),
                "fb_slow_row_norm": _row_norm_summary(column.w_fb.w_slow),
                "rec_slow_row_norm": _row_norm_summary(column.w_rec.w_slow),
            }
            windows.append({
                "start_step": tick + 2 - n_window,
                "end_step": tick + 1,
                "firing_rate": rate_mean,
                "active_step_fraction": window_active_steps / max(1, n_window),
                "burst_step_fraction_gt20pct": window_burst_steps / max(1, n_window),
                "ei_conductance_ratio_ema_mean": (statistics.fmean(window_ei)
                                                   if window_ei else None),
                "ei_conductance_ratio_of_window_means": (
                    None if e_cond_mean is None or i_cond_mean is None else
                    min(1_000_000.0, e_cond_mean / max(1e-8, i_cond_mean))),
                "ei_charge_ratio_per_tick_mean": (statistics.fmean(window_ei_charge)
                                                   if window_ei_charge else None),
                "ei_charge_ratio_of_window_means": (
                    None if e_current_mean is None or i_current_mean is None else
                    min(1_000_000.0, e_current_mean / max(1e-8, i_current_mean))),
                "excitatory_current_mean": e_current_mean,
                "inhibitory_current_mean": i_current_mean,
                "pv_gaba_conductance_mean": (statistics.fmean(window_pv_conductance)
                                             if window_pv_conductance else None),
                "sst_apical_gaba_conductance_mean": (statistics.fmean(window_sst_conductance)
                                                      if window_sst_conductance else None),
                "excitatory_synaptic_conductance_mean": e_cond_mean,
                "inhibitory_synaptic_conductance_mean": i_cond_mean,
                "soma_voltage_mean": statistics.fmean(window_soma_voltage)
                if window_soma_voltage else None,
                "local_energy_mean": statistics.fmean(window_energy) if window_energy else None,
                "local_sigma_mean": statistics.fmean(window_sigma) if window_sigma else None,
                "weights": weights,
                "finite_state": finite,
                "pathology": getattr(column, "last_pathology_report", None),
            })
            window_spikes = 0.0
            window_active_steps = 0
            window_burst_steps = 0
            window_ei = []
            window_ei_charge = []
            window_exc_current = []
            window_inh_current = []
            window_pv_conductance = []
            window_sst_conductance = []
            window_e_exc_conductance = []
            window_i_conductance = []
            window_soma_voltage = []
            window_energy = []
            window_sigma = []

    elapsed = time.perf_counter() - started
    rates = [float(row["firing_rate"]) for row in windows]
    within_band = [0.01 <= rate <= 0.05 for rate in rates]
    pathology_reports = [row.get("pathology") for row in windows
                         if isinstance(row.get("pathology"), dict)]
    pathology_status_counts: Dict[str, int] = {}
    for row in pathology_reports:
        status = str(row.get("status", "unknown"))
        pathology_status_counts[status] = pathology_status_counts.get(status, 0) + 1
    pathology_alarm_statuses = {"alarm", "invalid"}
    no_pathology = bool(pathology_reports) and len(pathology_reports) == len(windows) and all(
        str(row.get("status", "unknown")) not in pathology_alarm_statuses
        and not bool(row.get("triggered", False))
        and int(row.get("collapse_episode_count", 0)) == 0
        and int(row.get("invalid_samples", 0)) == 0
        for row in pathology_reports)
    criterion_evaluable = (steps >= 1_000_000 and len(windows) > 0
                           and len(pathology_reports) == len(windows))
    criterion_passed = bool(criterion_evaluable and finite and all(within_band)
                            and no_pathology and weight_pathology_events == 0)
    return {
        "schema_version": 1,
        "mode": "single_cortical_column_external_clock_endurance",
        "clock_path": "SparselyGatedCorticalMoE external owner-clock contract",
        "scope": "one CorticalColumn plus CriticalityMonitor/HomeostaticController; not full-organism acceptance",
        "steps": steps, "neurons": neurons, "seed": seed, "window_steps": window,
        "input_profile": input_profile, "learning_enabled": bool(learn),
        "homeostasis_interval_ms": homeostasis_interval_ms,
        "target_rate": target_rate, "criterion_rate_band": [0.01, 0.05],
        "criterion_steps": 1_000_000, "criterion_evaluable": criterion_evaluable,
        "criterion_passed": criterion_passed,
        "firing_rate_overall": total_spikes / max(1, steps * neurons),
        "active_step_fraction": active_steps / max(1, steps),
        "burst_step_fraction_gt20pct": burst_steps / max(1, steps),
        "max_silent_run_steps": max_silent_run,
        "finite_state": finite,
        "pathology_status_counts": pathology_status_counts,
        "pathology_trigger_count": sum(
            str(row.get("status", "unknown")) in pathology_alarm_statuses
            or bool(row.get("triggered", False)) for row in pathology_reports),
        "pathology_reports_available": len(pathology_reports),
        "synaptic_weight_pathology_events": weight_pathology_events,
        "controller_updates": controller_updates,
        "controller_scaling_measurements": scaling_measurements,
        "controller_scaling_events": scaling_events,
        "controller_scaling_event_reports": scaling_event_reports,
        "last_controller_report": last_controller_report,
        "window_rates_all_within_band": bool(within_band and all(within_band)),
        "elapsed_seconds": round(elapsed, 3),
        "steps_per_second": round(steps / max(1e-9, elapsed), 2),
        "windows": windows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--neurons", type=int, default=32)
    parser.add_argument("--window", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--target-rate", type=float, default=0.03)
    parser.add_argument("--input-profile", choices=("rotating_sparse", "silence", "burst_then_sparse"),
                        default="rotating_sparse")
    parser.add_argument("--no-learning", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_probe(steps=args.steps, neurons=args.neurons, seed=args.seed,
                       window=args.window, target_rate=args.target_rate,
                       input_profile=args.input_profile, learn=not args.no_learning)
    output = args.output or ROOT / "runs" / f"p0_dynamics_{args.steps}_{args.seed}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "mode", "steps", "firing_rate_overall", "criterion_evaluable",
        "criterion_passed", "finite_state", "max_silent_run_steps",
        "controller_updates", "controller_scaling_events", "elapsed_seconds",
        "steps_per_second", "output") if k in report}, ensure_ascii=False), flush=True)
    print(f"report={output}", flush=True)
    return 0 if report["finite_state"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
