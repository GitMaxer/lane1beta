"""Кортикальная колонка V10 (§II.2.1-2.2).

Микроцепь:
  PYR (US-нейроны): базальный дендрит ← AMPA-FF от предыдущей зоны;
                    апикальный ← NMDA-FB от следующей зоны + GW;
  PV — перисоматическое торможение, k-WTA на сому (быстрая реакция);
  SST — дендритное торможение на апикальный вход (гейтинг FB);
  VIP — тормозит SST → дизингибиция апикала. g = g_0/(1+([VIP]/K_d)^n).

Обучение: трёхфакторное правило с внутренней ошибкой зоны
error_i = S_i - φ(V*_D,i) (Rao & Ballard 1999 внутри дендрита).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional

import torch

from ..config import PathologyCfg, USNeuronCfg, USSynapseCfg, ZoneCfg
from ..core.multirate import MinicolumnStateHierarchy, TickLadderScheduler
from ..core.neuron import USNeuronPool
from ..core.local_rng import generator_for
from ..core.synapse import GenesisSynapse
from .lfp import EphapticLFP
from . import afferent_delivery


def _column_drive(syn, signal, hint):
    """Keep local synaptic matrices resident. Hand only vectors back to soma."""
    device = syn.w_fast.device
    if device == signal.device:
        return syn.drive(signal, apical_subspace_hint=hint, return_transmission_gate=True)
    from .column_accelerator import projection_for
    callback = projection_for(syn)
    if callback is None:
        drive, gate = syn.drive(signal.to(device), apical_subspace_hint=hint,
                                return_transmission_gate=True)
    else:
        drive, gate = syn.drive_pdsr(signal.to(device), apical_subspace_hint=hint,
                                     return_transmission_gate=True, host_projection=callback)
    if gate is not None:
        gate = tuple(item.to(signal.device) for item in gate)
    return drive.to(signal.device), gate


def _column_learn(syn, error, pre, post, *args, **kwargs):
    # Native learn already transfers and validates NO fields and transmission
    # gates. The external cortical clock remains the sole owner of aging.
    device = syn.w_fast.device
    if device != error.device:
        error, pre, post = error.to(device), pre.to(device), post.to(device)
    syn.learn(error, pre, post, *args, **kwargs)


def _volume_ejection_reference(resource: torch.Tensor, release: torch.Tensor) -> None:
    """Original 2-AG recurrent resource update (broadcasted selector)."""
    eject_active = release.max() > 0.0
    ejected = resource * (1.0 - 0.35 * release.unsqueeze(1).clamp(0.0, 1.0))
    resource.copy_(torch.where(eject_active, ejected.clamp(0.05, 1.0), resource))


def _apply_volume_ejection(resource: torch.Tensor, release: torch.Tensor) -> None:
    """Avoid an NxN temporary for inactive CPU ejection without changing bytes.

    The native scalar selector chooses the original resource when max(release)
    is nonpositive *or NaN*. In that branch even out-of-range resource values
    and raw NaN/signed-zero bits must remain unchanged. Preserve the original
    in-place copy/version event; do not skip it or clamp dormant resources.
    For active CPU release the same pointwise multiply and clamp execute, but
    a scalar-true where is redundant. Noncanonical geometry, autograd inputs
    and non-CPU devices use the original path.
    """
    if (type(resource) is torch.Tensor and type(release) is torch.Tensor
            and resource.device.type == "cpu" and release.device == resource.device
            and resource.dtype == release.dtype and resource.dtype in (torch.float32, torch.float64)
            and resource.ndim == 2 and release.ndim == 1 and release.numel() > 0
            and release.numel() == resource.shape[0] and resource.is_contiguous()
            and release.is_contiguous() and not resource.requires_grad and not release.requires_grad):
        if bool(release.max() > 0.0):
            ejected = resource * (1.0 - 0.35 * release.unsqueeze(1).clamp(0.0, 1.0))
            resource.copy_(ejected.clamp_(0.05, 1.0))
        else:
            resource.copy_(resource)
        return
    _volume_ejection_reference(resource, release)


def afferent_gain(ach: float, snr_boost: float, *, nicotinic: bool = True) -> float:
    """Direct feedforward gain. Keep the SNR term in the receptor control."""
    nic = 1.0 + 0.35 * ach if nicotinic else 1.0
    return nic * (1.0 + 0.04 * max(0.0, snr_boost - 1.25))


def barbas_layer_slices(n_exc: int, gradient: float,
                        l5_idx: torch.Tensor) -> dict[str, slice]:
    """Структурная модель Барбас (Barbas 1986; Genesis level2/column.py):
    Гранулярная сенсорная кора (g=0.0) имеет выраженный слой L4,
    агранулярная префронтальная кора (g=0.9) — толстые слои L2/3 и L5/6.

    ``l5_idx`` is a legacy-named lower-third output span (L5 + L6), used to
    retain existing deep-output dimensions. The returned L5/L6 slices are the
    formal anatomical subpopulations.
    """
    n_sup = int(l5_idx[0].item()) if l5_idx.numel() > 0 else (2 * n_exc // 3)
    l4_frac = 0.45 - 0.35 * max(0.0, min(1.0, float(gradient)))
    n_l4 = max(1, int(round(n_sup * l4_frac)))
    n_l23 = max(1, n_sup - n_l4)
    n_l4 = max(0, n_sup - n_l23)
    n_deep = n_exc - n_sup
    n_l5 = max(1, int(round(n_deep * 0.65)))
    return {
        "L4": slice(0, n_l4),
        "L23": slice(n_l4, n_sup),
        "L5": slice(n_sup, n_sup + n_l5),
        "L6": slice(n_sup + n_l5, n_exc),
    }


def _new_pathology_state() -> dict:
    """Bounded, checkpoint-safe counters for one cortical column."""
    return {
        "schema_version": 2,
        "total_steps": 0,
        "elapsed_ms": 0.0,
        "total_spikes": 0,
        "total_neuron_steps": 0,
        "window_elapsed_ms": 0.0,
        "window_spikes": 0,
        "window_neuron_steps": 0,
        "completed_rate_windows": 0,
        "target_rate_windows": 0,
        "silence_ms": 0.0,
        "hyperactivity_ms": 0.0,
        "ei_imbalance_ms": 0.0,
        "sigma_epilepsy_ms": 0.0,
        "sigma_coma_ms": 0.0,
        "energy_collapse_ms": 0.0,
        "episode_counts": {},
        "active_flags": [],
        "last_window_rate": None,
        "last_ei_ratio": None,
        "ei_exc_conductance_ema": 0.0,
        "ei_inh_conductance_ema": 0.0,
        "last_status": "warming_up",
        "last_invalid_reason": None,
        "sigma_alarm_reachability": "unknown",
        "invalid_samples": 0,
        "clamp_events": 0,
    }


def _advance_pathology_state(
    state: dict,
    cfg: PathologyCfg,
    *,
    spike_count: int,
    neuron_count: int,
    local_sigma: float,
    low_energy_fraction: float,
    excitatory_drive: float,
    inhibitory_drive: float,
    dt_ms: float = 1.0,
) -> dict:
    """Update local firing/E-I alarms with finite checks and bounded counters.

    The detector reports; it does not suppress activity or alter weights.
    Rate windows are 1000 ms, while pathology duration counters follow the
    configured epilepsy/coma time constants. All state is primitive data so
    runtime snapshots can preserve consecutive durations and recovery.
    """
    required_state_keys = set(_new_pathology_state())
    if (not isinstance(state, dict) or state.get("schema_version") != 2
            or not required_state_keys.issubset(state)):
        state = _new_pathology_state()
    if not isinstance(state.get("episode_counts"), dict):
        state["episode_counts"] = {}

    def cfg_number(name: str, fallback: float, low: float, high: float) -> float:
        raw = getattr(cfg, name, fallback)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = fallback
            state["clamp_events"] += 1
        if not math.isfinite(value):
            value = fallback
            state["clamp_events"] += 1
        clipped = min(high, max(low, value))
        if clipped != value:
            state["clamp_events"] += 1
        return clipped

    sigma_high = cfg_number("sigma_epilepsy", 1.2, 0.0, 4.0)
    sigma_high_ms = cfg_number("sigma_epilepsy_ms", 100.0, 1.0, 1_000_000.0)
    sigma_low = cfg_number("sigma_coma", 0.7, 0.0, 4.0)
    sigma_low_ms = cfg_number("sigma_coma_ms", 500.0, 1.0, 1_000_000.0)
    energy_frac_limit = cfg_number("energy_collapse_frac", 0.5, 0.0, 1.0)
    state["sigma_alarm_reachability"] = "reachable" if (
        sigma_high <= 1.0632 and sigma_low >= 0.905
    ) else "unreachable_from_current_local_sigma_estimator_range"
    try:
        dt_raw = float(dt_ms)
    except (TypeError, ValueError, OverflowError):
        state["invalid_samples"] += 1
        state["last_status"] = "invalid"
        state["last_invalid_reason"] = "unparseable_dt_ms"
        return _pathology_snapshot(state, cfg)
    if not math.isfinite(dt_raw):
        state["invalid_samples"] += 1
        state["last_status"] = "invalid"
        state["last_invalid_reason"] = "nonfinite_dt_ms"
        return _pathology_snapshot(state, cfg)
    dt = min(10.0, max(0.0, dt_raw))
    if dt != dt_raw:
        state["clamp_events"] += 1
    try:
        sigma = float(local_sigma)
        energy_fraction = float(low_energy_fraction)
        exc = float(excitatory_drive)
        inh = float(inhibitory_drive)
        neurons = int(neuron_count)
        spikes = int(spike_count)
    except (TypeError, ValueError, OverflowError):
        state["invalid_samples"] += 1
        state["last_status"] = "invalid"
        state["last_invalid_reason"] = "unparseable_measurement"
        return _pathology_snapshot(state, cfg)
    if (neurons <= 0 or not all(math.isfinite(v)
                                for v in (sigma, energy_fraction, exc, inh))):
        state["invalid_samples"] += 1
        state["last_status"] = "invalid"
        state["last_invalid_reason"] = "nonfinite_measurement_or_empty_population"
        return _pathology_snapshot(state, cfg)

    bounded_spikes = min(neurons, max(0, spikes))
    bounded_energy = min(1.0, max(0.0, energy_fraction))
    bounded_exc = max(0.0, exc)
    bounded_inh = max(0.0, inh)
    state["clamp_events"] += sum((
        bounded_spikes != spikes,
        bounded_energy != energy_fraction,
        bounded_exc != exc,
        bounded_inh != inh,
    ))
    rate = bounded_spikes / neurons
    # Smooth phasic PV/SST conductances over 100 ms before assessing balance.
    # Instantaneous ratios are undefined on normal ticks with no inhibitory
    # event, even when the integrated E/I load is well balanced.
    ei_alpha = min(1.0, dt / (100.0 + dt))
    old_exc_ema = float(state.get("ei_exc_conductance_ema", 0.0))
    old_inh_ema = float(state.get("ei_inh_conductance_ema", 0.0))
    if not math.isfinite(old_exc_ema) or old_exc_ema < 0.0:
        old_exc_ema = 0.0
        state["clamp_events"] += 1
    if not math.isfinite(old_inh_ema) or old_inh_ema < 0.0:
        old_inh_ema = 0.0
        state["clamp_events"] += 1
    exc_ema = (1.0 - ei_alpha) * old_exc_ema + ei_alpha * bounded_exc
    inh_ema = (1.0 - ei_alpha) * old_inh_ema + ei_alpha * bounded_inh
    state["ei_exc_conductance_ema"] = exc_ema
    state["ei_inh_conductance_ema"] = inh_ema
    if exc_ema <= 1e-8 and inh_ema <= 1e-8:
        ei_ratio = 1.0  # no drive is unmeasured, not evidence of imbalance
    else:
        raw_ratio = exc_ema / max(1e-8, inh_ema)
        ei_ratio = min(1_000_000.0, raw_ratio)
        if inh_ema <= 1e-8 and exc_ema > 1e-8:
            state["clamp_events"] += 1

    state["total_steps"] += 1
    state["elapsed_ms"] += dt
    state["total_spikes"] += bounded_spikes
    state["total_neuron_steps"] += neurons
    state["window_elapsed_ms"] += dt
    state["window_spikes"] += bounded_spikes
    state["window_neuron_steps"] += neurons
    if state["window_elapsed_ms"] >= 1000.0:
        window_rate = state["window_spikes"] / max(1, state["window_neuron_steps"])
        state["last_window_rate"] = window_rate
        state["completed_rate_windows"] += 1
        if 0.01 <= window_rate <= 0.05:
            state["target_rate_windows"] += 1
        state["window_elapsed_ms"] = 0.0
        state["window_spikes"] = 0
        state["window_neuron_steps"] = 0

    state["silence_ms"] = state["silence_ms"] + dt if rate <= 0.001 else 0.0
    state["hyperactivity_ms"] = state["hyperactivity_ms"] + dt if rate >= 0.20 else 0.0
    # Total conductances are used for the E/I detector. Charge current alone
    # collapses toward zero when GABA holds the membrane near E_Cl, even when
    # inhibitory conductance is actively shunting the cell.
    state["ei_imbalance_ms"] = (state["ei_imbalance_ms"] + dt
                                if ei_ratio < 0.01 or ei_ratio > 100.0 else 0.0)
    state["sigma_epilepsy_ms"] = (state["sigma_epilepsy_ms"] + dt
                                  if sigma > sigma_high else 0.0)
    state["sigma_coma_ms"] = state["sigma_coma_ms"] + dt if sigma < sigma_low else 0.0
    state["energy_collapse_ms"] = (state["energy_collapse_ms"] + dt
                                   if bounded_energy >= energy_frac_limit else 0.0)
    flags = []
    if state["sigma_epilepsy_ms"] >= sigma_high_ms:
        flags.append("criticality_epilepsy")
    if state["sigma_coma_ms"] >= sigma_low_ms:
        flags.append("criticality_coma")
    if state["energy_collapse_ms"] >= sigma_low_ms:
        flags.append("energy_collapse")
    if state["silence_ms"] >= sigma_low_ms:
        flags.append("firing_silence")
    if state["hyperactivity_ms"] >= sigma_high_ms:
        flags.append("firing_hyperactivity")
    if state["ei_imbalance_ms"] >= sigma_high_ms:
        flags.append("ei_imbalance")

    previous_flags = set(state.get("active_flags", []))
    counts = state["episode_counts"]
    for flag in flags:
        if flag not in previous_flags:
            counts[flag] = int(counts.get(flag, 0)) + 1
    state["active_flags"] = flags
    state["last_ei_ratio"] = ei_ratio
    state["last_invalid_reason"] = None
    if flags:
        state["last_status"] = "alarm"
    elif rate > 0.001 and rate < 0.20 and 0.01 <= ei_ratio <= 100.0:
        state["last_status"] = "stable"
    else:
        state["last_status"] = "watch"
    return _pathology_snapshot(state, cfg)


def _pathology_snapshot(state: dict, cfg: PathologyCfg) -> dict:
    total_rate = state["total_spikes"] / max(1, state["total_neuron_steps"])
    collapse_names = {"criticality_epilepsy", "criticality_coma", "energy_collapse",
                      "firing_silence", "firing_hyperactivity", "ei_imbalance"}
    collapse_events = sum(int(v) for k, v in state["episode_counts"].items()
                          if k in collapse_names)
    target_met = 0.01 <= total_rate <= 0.05
    required = 1_000_000
    required_rate_windows = max(1, required // 1000)
    all_rate_windows_in_band = (
        state["completed_rate_windows"] >= required_rate_windows
        and state["target_rate_windows"] == state["completed_rate_windows"]
    )
    return {
        "status": state["last_status"],
        "invalid_reason": state["last_invalid_reason"],
        "active_flags": list(state["active_flags"]),
        "total_steps": int(state["total_steps"]),
        "elapsed_ms": float(state["elapsed_ms"]),
        "mean_firing_rate": float(total_rate),
        "target_firing_rate_band": [0.01, 0.05],
        "target_band_met_so_far": bool(target_met),
        "required_steps_for_gate": required,
        "required_rate_windows_for_gate": required_rate_windows,
        "all_completed_rate_windows_in_band": bool(all_rate_windows_in_band),
        "million_step_gate_passed": bool(
            state["total_steps"] >= required and target_met and all_rate_windows_in_band
            and collapse_events == 0 and state["invalid_samples"] == 0),
        "completed_rate_windows": int(state["completed_rate_windows"]),
        "target_rate_windows": int(state["target_rate_windows"]),
        "last_window_rate": state["last_window_rate"],
        "silence_duration_ms": float(state["silence_ms"]),
        "hyperactivity_duration_ms": float(state["hyperactivity_ms"]),
        "ei_imbalance_duration_ms": float(state["ei_imbalance_ms"]),
        "sigma_epilepsy_duration_ms": float(state["sigma_epilepsy_ms"]),
        "sigma_coma_duration_ms": float(state["sigma_coma_ms"]),
        "energy_collapse_duration_ms": float(state["energy_collapse_ms"]),
        "last_ei_conductance_ratio": state["last_ei_ratio"],
        "ei_conductance_ratio_alarm_range": [0.01, 100.0],
        "ei_ema_tau_ms": 100.0,
        "collapse_episode_count": int(collapse_events),
        "episode_counts": dict(state["episode_counts"]),
        "sigma_alarm_reachability": state["sigma_alarm_reachability"],
        "invalid_samples": int(state["invalid_samples"]),
        "clamp_events": int(state["clamp_events"]),
    }


@dataclass
class ColumnOut:
    s: torch.Tensor           # спайки пирамидальных
    error: torch.Tensor       # внутренняя ошибка зоны
    # Legacy deep-layer output (L5 + L6), retained for HO/BG and checkpoint-era
    # consumers whose projection matrices are sized to the lower third.
    l5_drive: torch.Tensor
    v_s: torch.Tensor
    ca: torch.Tensor          # Ca2+ → 2-AG/NO
    rate_d: torch.Tensor
    local_sigma: float | torch.Tensor = 0.97 # D3: локальный коэффициент ветвления колонки O(1) без глобального readout
    local_sigma_gain: float | torch.Tensor = 1.0
    # Strict anatomical L5 output. Optional so external/legacy ColumnOut
    # producers keep their construction contract.
    formal_l5_drive: Optional[torch.Tensor] = None
    refractory_dwell_summary: Optional[dict] = None
    cell_contacts: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    voltage_rows: Optional[tuple] = None


class CorticalColumn:
    """Зона на градиенте: PYR + PV + SST + VIP + LFP-Эфаптика + FF/FB/REC-синапсы."""

    def __init__(self, zcfg: ZoneCfg, n_in: int, n_fb: int,
                 ncfg: USNeuronCfg, scfg: USSynapseCfg, seed: int = 0,
                 pathology_cfg: Optional[PathologyCfg] = None,
                 collect_telemetry: bool = False):
        self.zcfg = zcfg
        self.name = zcfg.name
        self.collect_telemetry = bool(collect_telemetry)
        self.pathology_cfg = pathology_cfg if pathology_cfg is not None else PathologyCfg()
        self.pathology_state = _new_pathology_state()
        self.pathology_state_restore_status = "initialized"
        self.last_pathology_report = _pathology_snapshot(self.pathology_state, self.pathology_cfg)
        n = zcfg.n_neurons
        self.pyr = USNeuronPool(n, ncfg, name=zcfg.name)
        self.pyr._noise_seed = int(seed) + 9770
        self.pv = torch.zeros(zcfg.n_pv)
        self.sst = torch.zeros(zcfg.n_sst)
        self.vip = torch.zeros(zcfg.n_vip)
        # Мембранные потенциалы спайковых популяций интернейронов (LIF)
        self.v_pv = torch.zeros(zcfg.n_pv)
        self.v_sst = torch.zeros(zcfg.n_sst)
        self.v_vip = torch.zeros(zcfg.n_vip)
        self.vip_drive = 0.0                      # [VIP] для дизингибиции
        # Синапсы: FF (пред→basal), FB (след→apical), рекуррентные, к интернейронам
        self.w_ff = GenesisSynapse(n_in, n, scfg, f"{zcfg.name}_ff", seed,
                                   init_scale=1.2, collect_telemetry=self.collect_telemetry)
        self.w_fb = GenesisSynapse(n_fb, n, scfg, f"{zcfg.name}_fb", seed + 1,
                                   collect_telemetry=self.collect_telemetry)
        self.w_rec = GenesisSynapse(n, n, scfg, f"{zcfg.name}_rec", seed + 2,
                                    collect_telemetry=self.collect_telemetry)
        g_rng = torch.Generator().manual_seed(seed + 10)
        self.w_pv = torch.rand(n, zcfg.n_pv, generator=g_rng) * 0.35      # PYR→PV
        self.w_pv_in = torch.rand(zcfg.n_pv, n, generator=g_rng) * 0.4    # PV→PYR (soma)
        self.w_sst_in = torch.rand(zcfg.n_sst, n, generator=g_rng) * 0.3  # SST→PYR (apical)
        self.w_vip_in = torch.rand(zcfg.n_vip, zcfg.n_sst, generator=g_rng) * 0.5
        self.kd_vip, self.n_vip_hill = 0.4, 2.0
        # Legacy deep-layer output (L5 + L6), sized to preserve HO/BG consumers.
        # Formal layer membership is represented separately by layer_slices.
        self.l5_idx = torch.arange(2 * n // 3, n)
        # Ламинарные слои по градиенту Барбас + профили входа FF/FB
        g_val = float(getattr(zcfg, "g", getattr(zcfg, "gradient_pos", 0.0)))
        self.layer_slices = barbas_layer_slices(n, g_val, self.l5_idx)
        self.ff_layer_gain = torch.ones(1, n)
        self.fb_layer_gain = torch.ones(1, n)
        if self.layer_slices["L4"].stop > self.layer_slices["L4"].start:
            self.ff_layer_gain[:, self.layer_slices["L4"]] = 1.35
            self.fb_layer_gain[:, self.layer_slices["L4"]] = 0.35
        self.fb_layer_gain[:, self.layer_slices["L23"]] = 1.15
        self.fb_layer_gain[:, self.layer_slices["L5"]] = 1.10
        # Ламинарный LFP и эфаптическое поле (Уровень 6)
        self.lfp = EphapticLFP(n, self.layer_slices)
        # Базальное 7-уровневое дендритное дерево Poirazi / Beniaguev (v10.0: 7 ветвей с локальными Ca2+/NMDA-спайками)
        from ..core.dendrite import DendriticTree
        from .astrocyte import AstrocyteMicrodomain
        self.dendrite = DendriticTree(n, n_in, n_branch=7, seed=seed + 3)
        self.astrocyte = AstrocyteMicrodomain(n, tau_ca=2500.0, gamma_gli=0.65,
                                            theta_ca=0.20, diffusion=0.05, ne_boost=1.5)        # D3 (archnext.txt): O(1) Локальный оценщик критичности колонки без глобального readout
        self.local_sigma: float | torch.Tensor = 0.97
        self._loc_act_mean: float = 0.06
        self._loc_act_prev1: float = 0.06
        self._loc_act_prev2: float = 0.06
        self._loc_c0: float = 1e-4
        self._loc_c1: float = 0.97e-4
        self._loc_c2: float = 0.94e-4
        # --- Фаза 1 v8.0 (snnscience.docx §3.1, §3.2, §3.5, §3.7): Многоскоростное ядро ---
        self.tick_ladder = TickLadderScheduler(stride_2=10, stride_3=100, degenerate=False)
        self.minicolumn_hierarchy = MinicolumnStateHierarchy(
            n_neurons=n,
            tile_size=16,
            e_l=ncfg.e_l,
            tau_m=ncfg.c_m / max(1e-4, ncfg.g_l),
            tau_adapt=ncfg.tau_adapt,
        )
        self.last_phase1_stats: dict[str, float] = {}
        self._bcm_post_activity: float = 0.0
        self.ticks_per_token = 4
        self.apical_feedback_learning_enabled = False
        # Set only by Flat.freeze_internal_warmup(); live state and chemistry
        # still flow, while column-local synaptic/dendritic learning is held.
        self.freeze_internal_warmup = False
        self._reset_credit_ring()

    def _reset_credit_ring(self):
        size = getattr(self, "ticks_per_token", 4)
        self.ticks_per_token = size
        self._trace_ring = [None] * size
        self._trace_ring_tick_id = [-1] * size
        self._trace_ring_ptr = 0

    def reset_state(self, batch: int, device=None, dtype=torch.float32,
                    *, reset_synaptic_physiology: bool = False) -> None:
        self._ensure_pathology_state()
        self.pathology_state = _new_pathology_state()
        self.pathology_state_restore_status = "reset"
        self.last_pathology_report = _pathology_snapshot(self.pathology_state, self.pathology_cfg)
        self.pyr.reset_state(batch, device, dtype)
        self.dendrite.reset_state(batch, device, dtype)
        self.astrocyte.reset_state(batch, device=device, dtype=dtype)
        # Keep each synapse's stored astrocytic gain synchronized with the
        # astrocyte state that was just reset.
        self.astrocyte.apply_to_synapses(
            (self.w_ff, self.w_fb, self.w_rec), self.astrocyte.current_gate())
        state_device, state_dtype = self.pyr.v_s.device, self.pyr.v_s.dtype
        self.lfp.reset_state(batch, device=state_device, dtype=state_dtype)
        self._last_s = torch.zeros(batch, self.zcfg.n_neurons,
                                   device=state_device, dtype=state_dtype)
        self._last_x_ff = torch.zeros(batch, self.w_ff.n_pre,
                                      device=state_device, dtype=state_dtype)
        self._last_x_fb = torch.zeros(batch, self.w_fb.n_pre,
                                      device=state_device, dtype=state_dtype)
        self._last_x_rec = torch.zeros_like(self._last_s)
        self._last_transition_available = False
        self._reset_credit_ring()
        self._last_ff_transmission_gate = None
        self._last_fb_transmission_gate = None
        self._last_rec_transmission_gate = None
        # Clear event-local traces at a trajectory boundary. Learned weights
        # and short-term resource are preserved unless the caller explicitly
        # requests a full synaptic physiology reset.
        for syn in (self.w_ff, self.w_fb, self.w_rec):
            syn.z_pre.zero_()
            syn.z_post.zero_()
            syn.pre_silence_ticks.zero_()
            if isinstance(getattr(syn, "het_trace", None), torch.Tensor):
                syn.het_trace.zero_()
            if reset_synaptic_physiology:
                syn.u_syn.fill_(1.0)
                syn.stp_gain = 1.0
        self._bcm_post_activity = 0.0
        self.v_pv.zero_()
        self.v_sst.zero_()
        self.v_vip.zero_()
        self.pv.zero_()
        self.sst.zero_()
        self.vip.zero_()
        self.vip_drive = 0.0
        # A fresh trajectory starts with the SST gate fully open. Without this,
        # apical teaching before the next column step can inherit a prior VIP
        # gate even though all interneuron activity has been reset.
        self._last_sst_gate = 1.0
        self.local_sigma = 0.97
        self._loc_act_mean = 0.06
        self._loc_act_prev1 = 0.06
        self._loc_act_prev2 = 0.06
        self._loc_c0 = 1e-4
        self._loc_c1 = 0.97e-4
        self._loc_c2 = 0.94e-4

    def _advance_synaptic_clock(self, x_ff: torch.Tensor, x_fb: torch.Tensor,
                                x_rec: torch.Tensor, s_post: torch.Tensor,
                                decay_weights: bool = True,
                                plasticity_enabled: Optional[bool] = None,
                                dt_ms: float = 1.0) -> None:
        """Advance synaptic state after a forward or across a silent clock gap.

        BCM uses a column-local mean-square population rate, smoothed on the
        existing configurable calcium timescale rather than a global threshold.
        """
        dt_ms = float(dt_ms)
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError("synaptic clock dt_ms must be finite and nonnegative")
        if dt_ms == 0.0:
            return
        tick_ms = float(self.pyr.cfg.dt)
        alpha_tick = min(tick_ms / self.pyr.cfg.tau_ca, 1.0)
        elapsed_ticks = dt_ms / tick_ms
        alpha = 1.0 - (1.0 - alpha_tick) ** elapsed_ticks
        # Батч редукций по зонам (ff/fb/rec): BCM-среднее s_post и гейты
        # пресинаптической активности всех трёх зон собираются в ОДИН тензор
        # и читаются на хост одним вызовом .tolist() — вместо четырёх
        # независимых .item()/float() синхронизаций на такт (одна на BCM-статистику
        # и по одной на каждый float(x.max()) внутри advance_time каждой зоны).
        zone_pres = (x_ff, x_fb, x_rec)
        zone_active: list = [None, None, None]
        same_device = len({t.device for t in zone_pres} | {s_post.device}) == 1
        if same_device and all(t.ndim == 2 for t in zone_pres):
            reductions = [s_post.mean()]
            # Гейт зоны должен совпадать с внутренней проверкой advance_time:
            # max по батч-усреднённому s_pre (dim=0), а не по сырому входу.
            reductions += [t.mean(dim=0).max() for t in zone_pres]
            host_vals = torch.stack(reductions).tolist()
            measured = float(host_vals[0]) ** 2
            zone_active = [float(v) > 0.0 for v in host_vals[1:]]
        else:
            # Редкий смешанный случай: зоны сами вычисляют гейт внутри
            # advance_time (прежнее поведение, с внутренней синхронизацией).
            measured = float(s_post.mean().item()) ** 2
        self._bcm_post_activity = (
            (1.0 - alpha) * getattr(self, "_bcm_post_activity", 0.0) + alpha * measured
        )
        mod_ctx = getattr(self, "_mod_ctx", {})
        external = isinstance(mod_ctx, dict) and "clock_tick" in mod_ctx
        chemical_theta_shift = (
            float(mod_ctx.get("theta_ltp_shift", 0.0)) if external else 0.0)
        for (syn, pre), zone_gate in zip(
                ((self.w_ff, x_ff), (self.w_fb, x_fb), (self.w_rec, x_rec)),
                zone_active):
            syn.theta_m = (syn.cfg.theta_m0 + self._bcm_post_activity
                           + chemical_theta_shift)
            device = syn.w_fast.device
            syn.advance_time(dt=dt_ms, s_pre=pre.to(device), s_post=s_post.to(device),
                             decay_weights=decay_weights,
                             plasticity_enabled=plasticity_enabled,
                             spend_resource=True,
                             pre_active=zone_gate)

    def advance_idle_synaptic_clock(self, dt_ms: float, *, decay_weights: bool = True,
                                    plasticity_enabled: Optional[bool] = None) -> None:
        """Age a silent interval; callers must preserve changes in learning gates."""
        dt_ms = float(dt_ms)
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError("idle synaptic dt_ms must be finite and nonnegative")
        if dt_ms == 0.0:
            return
        tick_ms = float(self.pyr.cfg.dt)
        alpha_tick = min(tick_ms / self.pyr.cfg.tau_ca, 1.0)
        self._bcm_post_activity *= (1.0 - alpha_tick) ** (dt_ms / tick_ms)
        mod_ctx = getattr(self, "_mod_ctx", {})
        shift = float(mod_ctx.get("theta_ltp_shift", 0.0)) if "clock_tick" in mod_ctx else 0.0
        for syn in (self.w_ff, self.w_fb, self.w_rec):
            syn.theta_m = syn.cfg.theta_m0 + self._bcm_post_activity + shift
            syn.advance_idle(dt_ms, decay_weights=decay_weights,
                             plasticity_enabled=plasticity_enabled, per_tick_ms=tick_ms)

    def _update_local_activity_statistics(self, act_c,
                                          elapsed_ticks: float = 1.0):
        """Update the local activity proxy for observed or silent cortical time.

        Вся арифметика — в float64-тензорах (act_c может быть тензором с шага
        или числом из advance_idle): без хостовых синхронизаций, значения
        поразрядно совпадают с прежним python-float путём (IEEE-754 double,
        тот же порядок операций; min/max — через clamp).
        """
        elapsed_ticks = float(elapsed_ticks)
        if not math.isfinite(elapsed_ticks) or elapsed_ticks <= 0.0:
            raise ValueError("elapsed_ticks must be positive and finite")
        # These statistics persist between active steps and idle intervals.
        # Keep every scalar on the neuron-state device so a CUDA step followed
        # by advance_idle(0.0) never mixes a CPU literal with CUDA history.
        stat_names = ("_loc_act_mean", "_loc_act_prev1", "_loc_act_prev2",
                      "_loc_c0", "_loc_c1", "_loc_c2", "local_sigma")
        state_device = self.pyr.v_s.device
        for name in stat_names:
            value = getattr(self, name)
            if torch.is_tensor(value):
                if value.device != state_device or value.dtype != torch.float64:
                    setattr(self, name, value.to(device=state_device, dtype=torch.float64))
            else:
                setattr(self, name, torch.as_tensor(
                    float(value), device=state_device, dtype=torch.float64))
        if not torch.is_tensor(act_c):
            act_c = torch.as_tensor(float(act_c), device=state_device, dtype=torch.float64)
        elif act_c.device != state_device or act_c.dtype != torch.float64:
            act_c = act_c.to(device=state_device, dtype=torch.float64)
        alpha_c = 1.0 - (1.0 - 0.025) ** elapsed_ticks
        self._loc_act_mean = (1.0 - alpha_c) * self._loc_act_mean + alpha_c * act_c
        d0 = act_c - self._loc_act_mean
        d1 = self._loc_act_prev1 - self._loc_act_mean
        d2 = self._loc_act_prev2 - self._loc_act_mean
        self._loc_c0 = (1.0 - alpha_c) * self._loc_c0 + alpha_c * (d0 * d0) + 1e-8 * elapsed_ticks
        self._loc_c1 = (1.0 - alpha_c) * self._loc_c1 + alpha_c * abs(d0 * d1) + 0.97e-8 * elapsed_ticks
        self._loc_c2 = (1.0 - alpha_c) * self._loc_c2 + alpha_c * abs(d1 * d2) + 0.94e-8 * elapsed_ticks
        self._loc_act_prev2 = self._loc_act_prev1
        self._loc_act_prev1 = act_c
        if bool(getattr(self, "unclipped_local_sigma", False)):
            # Honest unclipped signed lag-1/lag-2 autocorrelation estimator (opt-in):
            # drops the algebraic [0.86, 1.08] / [0.935, 1.052] clamp so thresholds
            # 0.7/1.2 are genuinely reachable, and marks variance readiness explicitly.
            ready = self._loc_c0 >= 1e-6
            self.local_sigma_ready = bool(ready.item()) if torch.is_tensor(ready) else bool(ready)
            if self.local_sigma_ready:
                r1_raw = self._loc_c1 / self._loc_c0.clamp(min=1e-12)
                r2_raw = self._loc_c2 / self._loc_c1.clamp(min=1e-12)
                inst_loc_sigma = (0.5 * (r1_raw + r2_raw)).clamp(0.0, 3.0)
                sigma_alpha = 1.0 - (1.0 - 0.12) ** elapsed_ticks
                self.local_sigma = (1.0 - sigma_alpha) * self.local_sigma + sigma_alpha * inst_loc_sigma
        else:
            r1_loc = (self._loc_c1 / self._loc_c0.clamp(min=1e-8)).clamp(0.86, 1.08)
            r2_loc = (self._loc_c2 / self._loc_c1.clamp(min=1e-8)).clamp(0.86, 1.08)
            mr_loc = 0.5 * (r1_loc + r2_loc)
            act_tone = 0.935 + 0.65 * act_c.clamp(0.0, 0.18)
            inst_loc_sigma = 0.40 * mr_loc + 0.60 * act_tone
            sigma_alpha = 1.0 - (1.0 - 0.12) ** elapsed_ticks
            self.local_sigma = (1.0 - sigma_alpha) * self.local_sigma + sigma_alpha * inst_loc_sigma
        local_plasticity_gain = (0.75 + 0.9 * self.local_sigma).clamp(0.6, 1.8)
        self.last_local_plasticity_gain = local_plasticity_gain
        return local_plasticity_gain

    # ------------------------------------------------------------------
    def _ensure_astrocyte(self):
        """Астроцит создаётся ЛЕНИВО и всегда доступен.

        Восстановление старого чекпоинта не знает про новые поля: снимок
        v19 не содержит `astrocyte`, и код падал с
        `AttributeError: 'CorticalColumn' object has no attribute 'astrocyte'`
        на каждом шаге — то есть модель не отвечала ни на что. Ленивое
        создание чинит это и для любых будущих новых полей колонки.
        """
        astro = getattr(self, "astrocyte", None)
        if astro is None:
            from .astrocyte import AstrocyteMicrodomain
            n = int(getattr(self.zcfg, "n_neurons", 0) or getattr(self.pyr, "n", 1))
            astro = AstrocyteMicrodomain(n, tau_ca=2500.0, gamma_gli=0.65,
                                        theta_ca=0.20, diffusion=0.05, ne_boost=1.5)
            self.astrocyte = astro
        return astro

    def _ensure_pathology_state(self):
        """Restore-safe owner for persistent local safety counters/configuration."""
        if not isinstance(getattr(self, "pathology_cfg", None), PathologyCfg):
            self.pathology_cfg = PathologyCfg()
            self.pathology_state_restore_status = "default_config_after_legacy_restore"
        state = getattr(self, "pathology_state", None)
        if isinstance(state, dict) and state.get("schema_version") == 1:
            upgraded = _new_pathology_state()
            for key in upgraded:
                if key in state and key != "schema_version":
                    upgraded[key] = state[key]
            self.pathology_state = upgraded
            self.pathology_state_restore_status = "migrated_schema_v1_to_v2"
        elif not isinstance(state, dict) or state.get("schema_version") != 2:
            self.pathology_state = _new_pathology_state()
            self.pathology_state_restore_status = "initialized_after_legacy_restore"
        if not isinstance(getattr(self, "pathology_state_restore_status", None), str):
            self.pathology_state_restore_status = "restored"
        if not isinstance(getattr(self, "last_pathology_report", None), dict):
            self.last_pathology_report = _pathology_snapshot(self.pathology_state, self.pathology_cfg)
        return self.pathology_state

    def step(self, x_ff: torch.Tensor, x_fb: torch.Tensor,
             f_mod: float, vip_mod: float,
             ltp_field: Optional[torch.Tensor] = None,
             hipp_drive: Optional[torch.Tensor] = None,
             learn: bool = True, dt: float = 1.0,
             capture_refractory_dwell: bool = False,
             capture_cell_contacts: bool = False,
             integration_trace: Optional[tuple] = None,
             role_vsa_basal_drive: Optional[torch.Tensor] = None) -> ColumnOut:
        """x_ff [B,n_in] → basal AMPA; x_fb [B,n_fb] → apical NMDA.
        hipp_drive — CA1→L5 через NMDA+Mg²⁺-гейт (прайминг, не спайк).
        The column's shared NO field is postsynaptic by construction; only a
        direct single-synapse caller may select another coordinate axis."""
        mod_ctx = self._mod_ctx if isinstance(
            getattr(self, "_mod_ctx", None), dict) else {}
        ach_val = float(mod_ctx.get("ach", 0.5))
        ne_val = float(mod_ctx.get("ne", 0.3))
        da_phasic = mod_ctx.get("da_phasic", None)
        external = "clock_tick" in mod_ctx
        # Direct callers must not silently turn a malformed learning gate
        # into a closed gate or poison physical interneuron/receptor state.
        # These controls enter native inhibitory/afferent tensor arithmetic
        # before the later synaptic learner can reject an oversized gain.
        # Check the existing host conversion once rather than introducing
        # a second device synchronization for tensor controls.
        control_limit = torch.finfo(self.w_pv_in.dtype).max
        for name, value in (("f_mod", f_mod), ("vip_mod", vip_mod),
                            ("ach", ach_val), ("ne", ne_val), ("da_phasic", da_phasic)):
            if value is not None:
                numeric = float(value)
                if not math.isfinite(numeric):
                    raise ValueError(f"column {name} must be finite")
                if abs(numeric) > control_limit:
                    raise ValueError(f"column {name} exceeds physical tensor range")
        dt_ms = float(dt)
        if not math.isfinite(dt_ms) or dt_ms <= 0.0:
            raise ValueError("column step dt must be positive and finite")
        if abs(dt_ms - float(self.pyr.cfg.dt)) > 1e-9:
            raise ValueError(
                "column step dt must match the configured neuron integration dt; "
                "use advance_idle() for elapsed gaps")
        if external:
            assert dt == 1.0 and self.pyr.cfg.dt == 1.0
            learn = learn and bool(mod_ctx["learning_enabled"])
            # CRH/E2 act on the existing local BCM threshold API. Recompute
            # from the current chemical context on every externally clocked
            # forward, including a zero shift during chemistry ablation, so a
            # previous active concentration cannot linger in theta_m.
            theta_ltp_shift = float(mod_ctx.get("theta_ltp_shift", 0.0))
            if not math.isfinite(theta_ltp_shift):
                raise ValueError("column theta_ltp_shift must be finite")
            for synapse in (self.w_ff, self.w_fb, self.w_rec):
                synapse.set_metaplastic(
                    gc=0.0, e2=0.0, h2s=0.0, zn=0.0, mg=0.0,
                    theta_shift_ext=(self._bcm_post_activity + theta_ltp_shift))

        # Knowledge-pack warmup deliberately leaves the live chemistry and
        # SLL-owned apical-gate credit available, but not forward-local
        # column teaching (which also owns PV/SST and basal dendritic weights,
        # independently of GenesisSynapse.learning_enabled).
        if bool(getattr(self, "freeze_internal_warmup", False)):
            learn = False

        # --- Уровень 2 (Hasselmo 2006) + Инновация 6: ACh, Окситоцин, Опиоиды и D1/D2 ---
        # Никотиновые рецепторы α4β2 + окситоцин усиливают восходящий вход (FF) в L4,
        # мускариновые рецепторы M1/M4 подавляют старую реверберацию при высоком ACh,
        # а баланс D1/D2 управляет глубиной аттракторов w_rec и NMDA-проводимостью!
        snr_boost = float(mod_ctx.get("snr_boost", 1.0))
        d1_boost = float(mod_ctx.get("d1_nmda_boost", 1.0))
        d2_flex = float(mod_ctx.get("d2_flexibility", 0.0))
        alpha2a_tonus = float(mod_ctx.get("alpha2a_tonus", 0.0))
        alpha2a_reference = float(mod_ctx.get("alpha2a_reference_tonus", 0.0))
        alpha2a_enabled = bool(mod_ctx.get("column_alpha2a_enabled", True))
        net_reset = float(mod_ctx.get("network_reset", 0.0))
        nic_ff_gain = afferent_gain(ach_val, snr_boost)
        # D1 углубляет рекуррентный аттрактор (в особенности в PFC), а D2 и Network Reset
        # ослабляют удержание старого аттрактора для быстрого переключения контекста
        is_pfc = float(getattr(self.zcfg, "g", 0.0)) >= 0.7
        alpha2a_rec_delta = (
            alpha2a_tonus - alpha2a_reference
            if is_pfc and alpha2a_enabled else 0.0)
        d1_rec_gain = (1.0 + 0.15 * max(0.0, d1_boost - 1.3)) if is_pfc else 1.0
        musc_rec_gate = max(
            0.15,
            (1.0 - 0.35 * min(1.0, ach_val)) * d1_rec_gain
            * (1.0 - 0.25 * d2_flex) * (1.0 - 0.5 * net_reset)
            + alpha2a_rec_delta,
        )

        # 2-AG выталкивание из застрявшего аттрактора (VolumeTransmission eject)
        vol_eject = getattr(self, "_vol_eject", None)
        if vol_eject is not None and vol_eject.numel() == self.zcfg.n_neurons:
            release = vol_eject.to(self.w_rec.u_syn.device)
            _apply_volume_ejection(self.w_rec.u_syn, release)

        apical_hint = None
        if (hasattr(self.pyr, "v_a") and self.pyr.v_a.ndim >= 1
                and self.pyr.v_a.shape[-1] == self.zcfg.n_neurons):
            # Keep each sample's apical gate. PDSR may group rows for a shared
            # GEMM, but it applies the row gate separately to every sample.
            apical_hint = ((self.pyr.v_a - self.pyr.cfg.e_l) / 20.0).reshape(
                -1, self.zcfg.n_neurons)
        ff_drive, self._last_ff_transmission_gate = self.w_ff.drive(
            x_ff, apical_subspace_hint=apical_hint, return_transmission_gate=True)
        if capture_cell_contacts or integration_trace is not None:
            if afferent_delivery.current_delivery() is not None:
                raise ValueError("Contact provenance requires unremapped FF delivery")
            # Borrow the drive-time effective matrix until the spike below.
            # No additional call to w_ff.drive or change of physiology.
            try:
                contact_weight = self.w_ff.borrow_drive_weight()
            except RuntimeError:
                # A cold silent PDSR projection deliberately creates no
                # effective-weight buffer. No positive drive exists, so the
                # contact selector will index zero rows; only shape/device
                # metadata is needed. A missing buffer for any nonzero or
                # nonfinite drive is still an integrity error.
                if bool(torch.count_nonzero(ff_drive)):
                    raise
                contact_weight = self.w_ff.w_slow.detach()
        g_ampa = ff_drive.clamp(0.0, None) * 4.0 * nic_ff_gain * self.ff_layer_gain
        delivery = afferent_delivery.current_delivery()
        if delivery is not None:
            direct_ff = g_ampa
        # Stochastic basal tone gives silent columns a sparse, chemically
        # gated excitatory background. ACh raises event rate; local A1/ATP
        # load suppresses it. Sampling is per neuron and tick (Poisson count),
        # not a deterministic offset that could masquerade as learned drive.
        local_ado = getattr(self.pyr, "ado_i", None)
        local_energy = getattr(self.pyr, "energy", None)
        if isinstance(local_ado, torch.Tensor) and local_ado.shape == g_ampa.shape:
            local_ado_gain = (1.0 - 0.65 * local_ado).clamp(0.15, 1.0)
        else:
            local_ado_gain = torch.ones_like(g_ampa)
        if isinstance(local_energy, torch.Tensor) and local_energy.shape == g_ampa.shape:
            energy_gain = (0.45 + 0.55 * local_energy).clamp(0.25, 1.0)
        else:
            energy_gain = torch.ones_like(g_ampa)
        lambda_atp = max(0.0, min(1.0, float(mod_ctx.get("lambda_atp", 0.0))))
        zone_gain = 0.75 + 0.5 * max(0.0, min(1.0, float(getattr(self.zcfg, "g", 0.0))))
        ach_gain = max(0.25, min(1.8, 0.7 + 0.6 * ach_val))
        rate_hz = (float(getattr(self.pyr.cfg, "background_poisson_hz", 12.0))
                   * zone_gain * ach_gain * (1.0 - 0.55 * lambda_atp)
                   * local_ado_gain * energy_gain)
        bg_rate_per_tick = (rate_hz * max(0.0, float(dt)) / 1000.0).clamp(0.0, 0.25)
        bg_events = torch.bernoulli(
            bg_rate_per_tick, generator=generator_for(self.pyr, bg_rate_per_tick.device))
        bg_conductance = float(getattr(self.pyr.cfg, "background_event_conductance", 0.08))
        g_ampa = (g_ampa + bg_events * bg_conductance).clamp_min(0.0)
        if self.collect_telemetry:
            # One packed D2H transfer replaces 5 separate scalar .item() stalls.
            bg_vals = torch.stack((
                rate_hz.detach().float().mean().reshape(()),
                bg_events.detach().float().sum().reshape(()),
                (bg_events * bg_conductance).detach().float().sum().reshape(()),
                local_ado_gain.detach().float().mean().reshape(()),
                energy_gain.detach().float().mean().reshape(()),
            )).cpu().tolist()
            self.last_background_stats = {
                "rate_hz_mean": float(bg_vals[0]),
                "event_count": float(bg_vals[1]),
                "conductance_sum": float(bg_vals[2]),
                "ach_gain": float(ach_gain), "zone_gain": float(zone_gain),
                "ado_gain_mean": float(bg_vals[3]),
                "energy_gain_mean": float(bg_vals[4]),
            }
        else:
            self.last_background_stats = {}
        fb_drive, self._last_fb_transmission_gate = _column_drive(self.w_fb, x_fb, apical_hint)
        g_nmda = fb_drive.clamp(0.0, None) * self.fb_layer_gain * (1.0 + 0.10 * max(0.0, d1_boost - 1.3))
        # Закон 4: гиппокамп→L5 по апикальному NMDA-каналу; Mg-блок
        # в нейроне гарантирует, что без базального входа CA1 только
        # подготавливает кору (суб-пороговый прайминг).
        if hipp_drive is None:
            hipp_drive = getattr(self, "_hipp_in", None)
        if hipp_drive is not None:
            hd = hipp_drive
            if hd.dim() == 1:
                hd = hd.unsqueeze(0)
            l5_slice = self.layer_slices["L5"]
            l5_width = l5_slice.stop - l5_slice.start
            if (hd.dim() != 2 or hd.shape[-1] != l5_width
                    or hd.shape[0] not in (1, g_nmda.shape[0])):
                raise ValueError(
                    "hipp_drive must have shape [1 or batch, formal L5 width] "
                    f"({l5_width}), got {tuple(hd.shape)}")
            hd = hd.to(device=g_nmda.device, dtype=g_nmda.dtype)
            g_nmda = g_nmda.clone()
            g_nmda[:, l5_slice] += hd
        if hasattr(self, "_last_s"):
            rec_drive, self._last_rec_transmission_gate = _column_drive(self.w_rec, self._last_s, apical_hint)
            g_rec = rec_drive * musc_rec_gate
        else:
            g_rec = torch.zeros_like(g_ampa)
            self._last_rec_transmission_gate = None

        # --- Спайковые популяции интернейронов PV, SST и VIP (Уровень 2 и 6) ---
        pyr_s = self._last_s if hasattr(self, "_last_s") \
            else torch.zeros(x_ff.shape[0], self.zcfg.n_neurons,
                             device=x_ff.device, dtype=x_ff.dtype)
        # 1) VIP-интернейроны возбуждаются никотиновым ACh и верхнеуровневым vip_mod
        pyr_mean = pyr_s[0] if pyr_s.size(0) == 1 else pyr_s.mean(0)
        vip_in = pyr_mean[:self.zcfg.n_vip].mean() * 0.4 + vip_mod + 0.6 * ach_val
        self.v_vip = self.v_vip * 0.85 + vip_in * 0.25
        vip_s = (self.v_vip > 0.45).float()
        self.v_vip = self.v_vip * (1.0 - vip_s * 0.5)
        self.vip = 0.8 * self.vip + 0.2 * (0.5 * vip_s + 0.5 * self.v_vip.clamp(0.0, 1.5))
        # Среднее [VIP] остаётся 0-мерным тензором на устройстве (без .item()):
        # .double() от float32-редукции побитово равен прежнему
        # float(self.vip.mean().item()).
        vip_mean = self.vip.mean().double()
        self.vip_drive = vip_mean

        # 2) SST-интернейроны (клетки Мартинотти): тормозят апикальный дендрит,
        #    но подавляются активностью VIP: g_SST = g0 / (1 + ([VIP]/Kd)^n)
        # Хилловский гейт вычисляется в float64 (как прежний python-float) и
        # приводится к float32 перед умножением на float32-состояния
        # популяций — и dtype, и значения множителей совпадают со старым
        # скалярным путём.
        sst_gate = (1.0 / (1.0 + (vip_mean / self.kd_vip) ** self.n_vip_hill)
                    ).to(torch.float32)
        self._last_sst_gate = sst_gate
        nmda_mean = g_nmda[0] if g_nmda.size(0) == 1 else g_nmda.mean(0)
        sst_drive = (nmda_mean @ self.w_sst_in.t() * 0.15) - (self.vip @ self.w_vip_in) * 0.4
        self.v_sst = (self.v_sst * 0.88 + sst_drive * 0.20).clamp(min=0.0)
        self.sst = self.v_sst * sst_gate
        g_sst = (self.sst.unsqueeze(0) @ self.w_sst_in) * sst_gate
        g_nmda = g_nmda * sst_gate              # SST гейтит апикал

        # 3) PV-интернейроны (быстрые корзинчатые клетки): перисоматический k-WTA тормоз
        pv_drive = (pyr_s @ self.w_pv).clamp(min=0.0)
        pv_mean = pv_drive[0] if pv_drive.size(0) == 1 else pv_drive.mean(0)
        self.v_pv = self.v_pv * 0.80 + pv_mean * 0.30
        self.pv = self.v_pv
        k = max(1, int(0.3 * self.zcfg.n_neurons))
        # Construct the spared set from indices rather than a value threshold:
        # binary spikes create many ties at zero, which made `< kth_value`
        # suppress PV inhibition for the whole population.
        topk_indices = pyr_s.topk(k, dim=1).indices
        pv_targets = torch.ones_like(pyr_s)
        pv_targets.scatter_(1, topk_indices, 0.0)
        g_pv = (pv_drive @ self.w_pv_in) * pv_targets
        # Opt-in same-tick disynaptic feedforward PV inhibition (Pouille & Scanziani 2001).
        # Dot's T4 Phase 6 receipt proved constant DC shunting (threshold=0) kills
        # firing (32/32 silent at gain >= 0.5). Setting feedforward_pv_threshold > 0
        # enables an excess-only surge clamp: identically 0 during normal drive,
        # engaging only on synchronous high-conductance bursts.
        ff_pv_gain = float(getattr(self, "feedforward_pv_gain", 0.0))
        if ff_pv_gain != 0.0:
            if not math.isfinite(ff_pv_gain) or ff_pv_gain < 0.0:
                raise ValueError("feedforward_pv_gain must be finite and nonnegative")
            ff_pv_thr = float(getattr(self, "feedforward_pv_threshold", 0.0))
            if not math.isfinite(ff_pv_thr) or ff_pv_thr < 0.0:
                raise ValueError("feedforward_pv_threshold must be finite and nonnegative")
            mean_drive = g_ampa.detach().clamp_min(0.0).mean(dim=-1, keepdim=True)
            excess_drive = torch.relu(mean_drive - ff_pv_thr) if ff_pv_thr > 0.0 else mean_drive
            g_pv = g_pv + excess_drive * ff_pv_gain

        # Бёрлин E/I: opioids reduce inhibitory gain. The chemistry contract
        # supplies disinhibition in [0, 1], where zero is the resting baseline.
        disinh = float(mod_ctx.get("disinhibition", 0.0))
        disinh = min(1.0, max(0.0, disinh))
        ei_scale = ((1.0 + 0.5 * float(getattr(self, "_last_resid", 0.0)))
                    * (1.0 - 0.3 * disinh))
        # Keep the inhibitory populations on their intended compartments:
        # PV is perisomatic, SST is dendritic. Previously g_sst was folded into
        # g_gaba (soma) and also passed below as g_gaba_d (apical), double-counting
        # the same SST conductance and biasing the local E/I balance.
        g_gaba_pv = (g_pv * ei_scale).clamp(0.0, 5.0)
        g_sst_apical = (g_sst * ei_scale).clamp(0.0, 5.0)
        g_gaba = (g_gaba_pv + g_sst_apical).clamp(0.0, 5.0)

        # --- Локальная гомеостатическая корреляционная пластичность PV ---
        # Это не временное iSTDP-окно Vogels: правило использует текущие
        # корреляционные признаки. Химический f_mod управляет скоростью так же,
        # как и для остальных локальных обучающих путей.
        rho0 = float(getattr(self.pyr.cfg, "target_spike_rate", 0.03))
        if not math.isfinite(rho0):
            rho0 = 0.03
        rho0 = min(0.05, max(0.01, rho0))
        inhibitory_f_mod = max(0.0, float(f_mod))
        interneuron_weight_updates = 0
        interneuron_rows_updated = 0
        pv_weight_updates = 0
        pv_rows_updated = 0
        sst_weight_updates = 0
        sst_rows_updated = 0
        if learn and inhibitory_f_mod > 0.0:
            if pyr_s.size(0) == 1:
                # The single-organism path keeps its original operation order.
                post_err = pyr_mean - rho0                   # [N_pyr]
                pre_pv = pv_mean.clamp(0.0, 2.0)             # [N_pv]
                dw_istdp = (0.0015 * inhibitory_f_mod
                            * torch.outer(pre_pv, post_err))
            else:
                # Each PV drive is computed from its own preceding pyramidal
                # event. Pair these within-example signals before averaging;
                # a product of means invents cross-example correlations.
                post_err = (pyr_s - rho0).to(self.w_pv_in.dtype)  # [B, N_pyr]
                pre_pv = pv_drive.clamp(0.0, 2.0).to(self.w_pv_in.dtype)  # [B, N_pv]
                # The new reduction must not lower a FP32 owner's credit
                # precision merely because an external caller enables AMP.
                device_type = self.w_pv_in.device.type
                if (self.w_pv_in.dtype == torch.float32 and device_type in ("cpu", "cuda")
                        and torch.is_autocast_enabled(device_type)):
                    with torch.autocast(device_type=device_type, enabled=False):
                        paired = pre_pv.transpose(0, 1) @ post_err
                else:
                    paired = pre_pv.transpose(0, 1) @ post_err
                dw_istdp = (0.0015 * inhibitory_f_mod * (paired / pyr_s.size(0)))
            w_pv_before = self.w_pv_in
            candidate = (self.w_pv_in + dw_istdp).clamp(0.05, 3.0)
            active = pv_drive.abs().max() > 0
            self.w_pv_in = torch.where(active, candidate, self.w_pv_in)
            if self.collect_telemetry:
                changed = self.w_pv_in != w_pv_before
                pv_counts = torch.stack((
                    changed.sum().reshape(()),
                    changed.any(dim=1).sum().reshape(()),
                )).cpu().tolist()
                pv_weight_updates = int(pv_counts[0])
                pv_rows_updated = int(pv_counts[1])
                interneuron_weight_updates += pv_weight_updates
                interneuron_rows_updated += pv_rows_updated

        # Базальный вход идёт через 7-уровневые ветви Poirazi/Beniaguev: суперлинейная сумма + Ca2+/NMDA-плато + ADCG
        # Experimental compact receipt mode: take ownership of the exact
        # boolean predicate already computed in DendriticTree.step. The
        # canonical native floating activity and forward rule are unchanged.
        plateau_receipt = [] if getattr(self, "branch_credit_bool_enabled", False) is True else None
        g_tree = self.dendrite.step(
            x_ff, pyr_s, apical_potential=self.pyr.v_a, dt=dt,
            **({"plateau_receipt": plateau_receipt} if plateau_receipt is not None else {}))
        g_ampa = (g_ampa + g_tree).clamp(0.0, None)
        if role_vsa_basal_drive is not None:
            if (not isinstance(role_vsa_basal_drive, torch.Tensor)
                    or tuple(role_vsa_basal_drive.shape) != tuple(g_ampa.shape)):
                raise ValueError(
                    "role_vsa_basal_drive must be a finite nonnegative [batch, neurons] tensor")
            role_ok = torch.stack((
                torch.isfinite(role_vsa_basal_drive).all(),
                ~(role_vsa_basal_drive < 0.0).any(),
            )).all()
            if not bool(role_ok):
                raise ValueError(
                    "role_vsa_basal_drive must be a finite nonnegative [batch, neurons] tensor")
            # Experimental sparse role sender enters the same basal AMPA
            # conductance before the existing ACh/energy/astrocyte/neuron and
            # Mesh paths. It never writes the apical _hipp_in receiver.
            g_ampa = (g_ampa + role_vsa_basal_drive.to(g_ampa)).clamp(0.0, None)
        # A1 quenches the complete FF (including tree) and REC conductance once;
        # the independent release-probability path remains inside pyr.step.
        if external:
            a1_gain = float(mod_ctx["a1_gain"])
            g_ampa = g_ampa * a1_gain
            g_rec = g_rec * a1_gain
        # Тонический фон + эфаптическое поле LFP (Уровень 6)
        # Scale actual excitatory conductance, not observed load or spikes.
        basal_gain = float(mod_ctx.get("scco_basal_gain", 1.0))
        apical_gain = float(mod_ctx.get("scco_apical_gain", 1.0))
        if basal_gain != 1.0:
            g_ampa = g_ampa * basal_gain
            g_rec = g_rec * basal_gain
        if apical_gain != 1.0:
            g_nmda = g_nmda * apical_gain
        i_ext = torch.full_like(g_ampa, 1.5)
        eph_mv = self.lfp.ephaptic_mv if self.lfp.ephaptic_mv.shape == g_ampa.shape else None
        ahp_raw = mod_ctx.get("ahp_block")
        ahp_block = None if ahp_raw is None or float(ahp_raw) <= 0.65 else float(ahp_raw)
        basal = g_ampa + g_rec * 0.5
        if delivery is not None:
            direct_ff = direct_ff * (a1_gain if external else 1.0) * basal_gain
            tree_ff = g_tree * (a1_gain if external else 1.0) * basal_gain
            basal, ff_delta, prior_down, sample = afferent_delivery.route(
                self, delivery, direct_ff, basal, g_nmda, learn, tree=tree_ff)
            # Keep pathology and the hierarchy's afferent activity in sync
            # with the current reaching the soma, without adding recurrence.
            g_ampa = g_ampa + ff_delta
        factors = {} if integration_trace is not None else None
        out = self.pyr.step(basal, g_nmda, g_gaba_pv, i_ext,
                            ach=ach_val,
                            ne=ne_val,
                            histamine=mod_ctx.get("histamine", 0.0),
                            nmda_gain=mod_ctx.get("nmda_gain", 1.0),
                            p_rel=mod_ctx.get("p_rel", 1.0),
                            vth_shift=mod_ctx.get("vth_shift", 0.0),
                            gaba_tonic=mod_ctx.get("gaba_tonic", 1.0),
                            g_gaba_d=g_sst_apical,
                            ephaptic_mv=eph_mv,
                            rate_ceiling=max(1.0, float(mod_ctx.get("rate_ceiling", 1.0)) - 0.30),
                            ahp_block=ahp_block,
                            target_rate_scale=float(mod_ctx.get("scco_rate_scale", 1.0)),
                            calcium_clearance_scale=float(mod_ctx.get("scco_ca_scale", 1.0)),
                            capture_refractory_dwell=capture_refractory_dwell or delivery is not None,
                            **({"integration_factors": factors} if factors is not None else {}))
        voltage_rows = None
        if factors is not None:
            from .voltage_trace import direct_injection, advance_trace
            state, tick = integration_trace
            gain = 4.0 * nic_ff_gain * self.ff_layer_gain * (a1_gain if external else 1.0) * basal_gain
            injected = direct_injection(x_ff, contact_weight, ff_drive,
                                        self._last_ff_transmission_gate, gain, factors)
            voltage_rows = advance_trace(state, tick, injected, out.s, factors, self.pyr.cfg)
        cell_contacts = None
        if capture_cell_contacts:
            from .cell_contacts import spike_contacts
            cell_contacts = spike_contacts(x_ff, out.s, contact_weight, ff_drive,
                                           self._last_ff_transmission_gate)
        if delivery is not None:
            afferent_delivery.observe_result(self.pyr, prior_down, sample, out)
            if not capture_refractory_dwell:
                out.refractory_dwell_summary = None
        # Обновляем ламинарный LFP и эфаптический диполь для следующего такта
        self.lfp.step(self.pyr.last_i_ff, self.pyr.last_i_fb,
                      self.pyr.last_i_inh, dt=dt)
        if external:
            self._advance_synaptic_clock(x_ff, x_fb, pyr_s, out.s,
                                         decay_weights=learn,
                                         plasticity_enabled=learn,
                                         dt_ms=dt)
        elif not learn:
            # Legacy standalone columns still advance effective synaptic
            # physiology while teaching is closed. No durable decay or
            # plasticity-owned trace aging occurs on this read-only tick.
            self._advance_synaptic_clock(x_ff, x_fb, pyr_s, out.s,
                                         decay_weights=False,
                                         plasticity_enabled=False,
                                         dt_ms=dt)
        self._last_s = out.s
        self._last_x_ff = x_ff.detach()
        self._last_x_fb = x_fb.detach()
        self._last_x_rec = pyr_s.detach()
        self._last_transition_available = True
        if not hasattr(self, "_trace_ring"):
            self._reset_credit_ring()
        slot = self._trace_ring_ptr % self.ticks_per_token
        def copy_gate(gate):
            return (tuple(t.detach().clone() for t in gate) if gate is not None else None)
        trace_tick = int(mod_ctx.get("clock_tick", self.tick_ladder.tick))
        # Capture exposure-time branch drive, plateau and actual SST activity
        # alongside the existing presynaptic/postspike receipt. These tensors
        # must not alias the current physical cache or be consumed by teaching.
        if plateau_receipt is None:
            branch_tag = "branch-credit-v1"
            recorded_on = self.dendrite._last_on.detach().clone()
        else:
            if (len(plateau_receipt) != 1
                    or not isinstance(plateau_receipt[0], torch.Tensor)
                    or plateau_receipt[0].dtype != torch.bool
                    or plateau_receipt[0].shape != self.dendrite._last_on.shape):
                raise ValueError("Invalid compact plateau receipt from dendritic step")
            branch_tag = "branch-credit-v2-bool"
            recorded_on = plateau_receipt[0]
        branch_receipt = (
            branch_tag, trace_tick,
            self.dendrite._last_branch_act.detach().clone(),
            recorded_on, self.sst.detach().clone(),
        )
        self._trace_ring[slot] = (
            x_ff.detach().clone(), x_fb.detach().clone(), pyr_s.detach().clone(),
            out.s.detach().clone(), copy_gate(self._last_ff_transmission_gate),
            copy_gate(self._last_fb_transmission_gate), copy_gate(self._last_rec_transmission_gate),
            float(self._last_sst_gate), branch_receipt,
        )
        self._trace_ring_tick_id[slot] = trace_tick
        self._trace_ring_ptr += 1

        astro = self._ensure_astrocyte()
        astro_gate = astro.step(out.s, ne=ne_val, dt=dt)
        astro.apply_to_synapses((self.w_ff, self.w_fb, self.w_rec), astro_gate)
        if hasattr(self.dendrite, "apply_theta_ca_shift"):
            self.dendrite.apply_theta_ca_shift(astro.theta_ca_shift())

        # --- D3 (archnext.txt): O(1) Локальная оценка критичности колонки без глобального readout ---
        # Использует 2-лаговую экспоненциальную автоковариацию (Local MR Estimator, Wilting & Priesemann 2018)
        # и локальный баланс возбуждения/торможения внутри самой колонки:
        # Both terms are fractions in [0, 1]: spikes are binary and rate_d is
        # emitted in phi_max units. Keep local criticality/plasticity control
        # independent of the arbitrary display scale used by the predictor.
        predicted_rate_fraction = (
            out.rate_d.float() / max(float(self.pyr.cfg.phi_max), 1e-8)
        ).clamp(0.0, 1.0)
        # Активность остаётся на устройстве: .double() от float32-редукции
        # побитово равен прежнему float(...item()). Вся локальная статистика
        # дальше ведётся в float64-тензорах — арифметика поразрядно совпадает
        # с прежней python-float арифметикой.
        act_c = (0.5 * out.s.float().clamp(0.0, 1.0).mean()
                 + 0.5 * predicted_rate_fraction.mean()).double()
        local_plasticity_gain = self._update_local_activity_statistics(act_c)
        met_conductance = self.pyr.met_gain * (
            self.pyr.cfg.k_atp * (1.0 - self.pyr.energy).pow(2)
            + self.pyr.cfg.k_girk * self.pyr.ado_i)
        # Read the effective currents after release-probability and NMDA gates,
        # not raw conductance alone, so this ratio measures the actual pathway.
        excitatory_current = (
            self.pyr.last_i_ff.clamp_min(0.0) + self.pyr.last_i_fb.clamp_min(0.0)
        ).mean()
        inhibitory_soma_current = self.pyr.last_i_inh_soma.clamp_min(0.0).mean()
        inhibitory_apical_current = self.pyr.last_i_inh_apical.clamp_min(0.0).mean()
        inhibitory_current = inhibitory_soma_current + inhibitory_apical_current
        excitatory_conductance = (g_ampa + g_nmda).clamp_min(0.0).mean()
        inhibitory_conductance = (g_gaba_pv + g_sst_apical).clamp_min(0.0).mean()
        if self.collect_telemetry:
            # Pack all 4 pathology scalars into a single D2H transfer.
            path_vals = torch.stack((
                (self.pyr.energy <= float(getattr(self.pyr, "theta_down_atp", 0.02)))
                .detach().float().mean().reshape(()),
                torch.count_nonzero(out.s.detach()).float().reshape(()),
                excitatory_conductance.detach().float().reshape(()),
                inhibitory_conductance.detach().float().reshape(()),
            )).cpu().tolist()
            low_energy_fraction = float(path_vals[0])
            pathology_state = self._ensure_pathology_state()
            pathology_metrics = _advance_pathology_state(
                pathology_state, self.pathology_cfg,
                spike_count=int(path_vals[1]),
                neuron_count=int(out.s.numel()),
                local_sigma=float(self.local_sigma),
                low_energy_fraction=low_energy_fraction,
                excitatory_drive=float(path_vals[2]),
                inhibitory_drive=float(path_vals[3]),
                dt_ms=float(dt),
            )
            self.last_pathology_report = pathology_metrics

        else:
            self.last_pathology_report = {}

        # --- P1 (Mikulasch et al. 2023): Дендритное предиктивное обучение SST→Apical ---
        if learn and inhibitory_f_mod > 0.0:
            apical_mismatch = ((self.pyr.v_a - self.pyr.cfg.e_l) / 25.0).mean(0).clamp(-1.0, 1.0)
            dw_sst = (0.001 * inhibitory_f_mod
                      * torch.outer(self.sst.clamp(0.0, 2.0), apical_mismatch))
            w_sst_before = self.w_sst_in
            candidate = (self.w_sst_in + dw_sst).clamp(0.02, 1.5)
            active = self.sst.abs().max() > 1e-5
            self.w_sst_in = torch.where(active, candidate, self.w_sst_in)
            if self.collect_telemetry:
                changed = self.w_sst_in != w_sst_before
                sst_counts = torch.stack((
                    changed.sum().reshape(()),
                    changed.any(dim=1).sum().reshape(()),
                )).cpu().tolist()
                sst_weight_updates = int(sst_counts[0])
                sst_rows_updated = int(sst_counts[1])
                interneuron_weight_updates += sst_weight_updates
                interneuron_rows_updated += sst_rows_updated

        if ltp_field is None:
            ltp_field = getattr(self, "_no_ltp_field", None)
        synaptic_rows_updated = 0
        synaptic_weight_updates = 0
        if learn:
            lam_atp = float(mod_ctx.get("lambda_atp", 0.0))
            # Локальный множитель остаётся тензором на устройстве: приведение
            # к float32 перед умножением на float32-состояния даёт те же
            # значения, что и прежний python-float скаляр (float64 -> float32).
            gain32 = local_plasticity_gain.to(torch.float32)
            effective_error = out.error * gain32
            # Гейт обучения решается на хосте по исходному f_mod: локальный
            # множитель всегда в [0.6, 1.8] > 0 и знака не меняет, поэтому
            # max(0, f_mod*gain) == max(0, f_mod)*gain. Тензорный effective_f_mod
            # уходит в learn() без хостового чтения; при закрытом гейте
            # передаётся число 0.0. Синаптический вход проверяет группу
            # скалярных тензорных гейтов до изменения веса, включая D2H
            # для CUDA; это integrity guard, не обещание zero-sync.
            f_mod_host = float(f_mod)
            effective_f_mod = (f_mod_host * gain32 if f_mod_host > 0.0 else 0.0)
            # Дендритная химия и фаза сна передаются в правило пластичности
            # как отдельные факторы. Доля Ca2+-плато читается лениво (одна
            # синхронизация на такт вместо одной на дерево), шунт SST
            # приходит из уже посчитанного гейта интернейронов.
            ca_frac_teach = float(self.dendrite.last_ca_spike_fraction)
            # Шунт SST идёт тензором (гейт уже лежит в [0, 1]): learn()
            # принимает скалярный тензор без хостовой синхронизации.
            last_sst_gate = getattr(self, "_last_sst_gate", 0.0)
            sst_shunt = (last_sst_gate.clamp(0.0, 1.0) if torch.is_tensor(last_sst_gate)
                         else max(0.0, min(1.0, float(last_sst_gate))))
            sleep_phase_teach = bool(mod_ctx.get("is_sleep_tick", False))
            # pyr_s was captured before the neuron step, so it is the actual
            # recurrent presynaptic state for this transition in both clock
            # modes. self._last_s is updated to out.s above and is post-state.
            syn_count_tensors = [] if self.collect_telemetry else None
            for syn, pre, transmission_gate in (
                    (self.w_ff, x_ff, self._last_ff_transmission_gate),
                    (self.w_fb, x_fb, self._last_fb_transmission_gate),
                    (self.w_rec, pyr_s, self._last_rec_transmission_gate)):
                before = syn.w_fast + syn.w_slow if self.collect_telemetry else None
                _column_learn(syn, effective_error, pre, out.s, effective_f_mod, ltp_field, dt,
                          ach=ach_val, da_phasic=da_phasic, lambda_atp=lam_atp,
                          transmission_gate=transmission_gate,
                          ltp_field_axis="post", ca_plateau_fraction=ca_frac_teach,
                          ltd_shunt=sst_shunt, sleep_phase=sleep_phase_teach)
                if self.collect_telemetry:
                    changed = ((syn.w_fast + syn.w_slow) != before) & syn.mask
                    syn_count_tensors.append(changed.any(dim=1).sum().to(torch.int64).reshape(()))
                    syn_count_tensors.append(changed.sum().to(torch.int64).reshape(()))
            if syn_count_tensors:
                # One packed D2H transfer for all three synaptic pathways (6->1 sync).
                host_counts = torch.stack(syn_count_tensors).cpu().tolist()
                synaptic_rows_updated += int(sum(host_counts[0::2]))
                synaptic_weight_updates += int(sum(host_counts[1::2]))
            ap_err_step = ((self.pyr.v_a - self.pyr.cfg.e_l) / 25.0).clamp(-1.5, 1.5)
            # The tree records the prior-cycle soma target in step(); this
            # same-cycle neuron error is the owning column's teaching signal.
            self.dendrite.learn(effective_error, x_ff, apical_error=ap_err_step,
                                f_mod=effective_f_mod)
            # Structural mask changes are sleep-phased: SWS prunes; REM
            # sprouts only from paired fresh/old episode co-activity.
        else:
            # Inference has no local FEP teaching target. Invalidate the
            # training diagnostic; the current neuron prediction residual is
            # emitted separately by MoECortexOut for reflection/mesh consumers.
            self.dendrite.last_somatic_fep_error = 0.0
            self.dendrite.last_somatic_fep_error_available = False
            self.dendrite.last_apical_fep_error = 0.0
            self.dendrite.last_apical_fep_error_available = False
        # --- Фаза 1 v8.0: Шаг логарифмической лестницы тиков и коалесированных ярусов HOT/WARM/COLD ---
        if external:
            self.tick_ladder.tick = int(mod_ctx["clock_tick"]) - 1
        ladder_step = self.tick_ladder.step(
            is_sleep_tick=bool(mod_ctx.get("is_sleep_tick", False)),
            lambda_atp=float(mod_ctx.get("lambda_atp", 0.0)),
        )
        batch_size = int(out.s.shape[0]) if out.s.dim() > 1 else 1
        tier_stats = self.minicolumn_hierarchy.update_tiers(
            tick=ladder_step.tick,
            afferent_drive=g_ampa + g_nmda,
            spikes=out.s,
            v_s=self.pyr.v_s,
            adapt=self.pyr.theta,
            ladder_step=ladder_step,
            measured_neuron_updates=batch_size * self.zcfg.n_neurons,
            measured_synaptic_rows_updated=synaptic_rows_updated + interneuron_rows_updated,
            measured_synaptic_weight_updates=synaptic_weight_updates + interneuron_weight_updates,
            g_ampa=g_ampa,
            g_nmda=g_nmda,
            g_gaba=g_gaba,
        )
        if self.collect_telemetry:
            self.last_phase1_stats = tier_stats
            # Batch both diagnostic quantiles. The physiological homeostat
            # still acts on the independent pre-reset voltage in neuron.step.
            voltage_p99 = torch.quantile(torch.stack((
                out.v_s.detach().float().flatten(), out.v_s_pre_reset.detach().float().flatten()
            )), 0.99, dim=1).tolist()
            # Single packed D2H transfer replaces 25 individual .item() stalls per column tick.
            p1_vals = torch.stack((
                out.s.detach().float().mean().reshape(()),
                self.pyr.theta.detach().float().mean().reshape(()),
                self.pyr.theta_base.detach().float().mean().reshape(()),
                out.theta_eff.detach().float().mean().reshape(()),
                out.v_s.detach().float().mean().reshape(()),
                out.v_s_pre_reset.detach().float().mean().reshape(()),
                (out.v_s_pre_reset.detach().float()
                 > (out.theta_eff.detach().float() - 5.0)).float().mean().reshape(()),
                (out.theta_eff - out.v_s_pre_reset).detach().float().mean().reshape(()),
                g_ampa.detach().float().mean().reshape(()),
                g_ampa.detach().float().max().reshape(()),
                self.pyr.r_ip.detach().float().mean().reshape(()),
                self.pyr.ado_i.detach().float().mean().reshape(()),
                self.pyr.energy.detach().float().mean().reshape(()),
                out.v_d.detach().float().mean().reshape(()),
                out.v_a.detach().float().mean().reshape(()),
                self.pyr.last_i_ff.detach().float().mean().reshape(()),
                self.pyr.last_i_inh.detach().float().mean().reshape(()),
                inhibitory_apical_current.detach().float().reshape(()),
                met_conductance.detach().float().mean().reshape(()),
                g_gaba.detach().float().mean().reshape(()),
                g_gaba_pv.detach().float().mean().reshape(()),
                g_sst_apical.detach().float().mean().reshape(()),
                excitatory_current.detach().float().reshape(()),
                inhibitory_current.detach().float().reshape(()),
                (g_ampa + g_nmda).detach().float().mean().reshape(()),
                (g_gaba_pv + g_sst_apical).detach().float().mean().reshape(()),
            )).cpu().tolist()
            self.last_phase1_stats.update(
                measured_neuron_step_elements=int(out.s.numel()),
                measured_neuron_updates=batch_size * self.zcfg.n_neurons,
                measured_synaptic_rows_updated=synaptic_rows_updated,
                measured_synaptic_weight_updates=synaptic_weight_updates,
                measured_interneuron_rows_updated=interneuron_rows_updated,
                measured_interneuron_weight_updates=interneuron_weight_updates,
                measured_pv_rows_updated=pv_rows_updated,
                measured_pv_weight_updates=pv_weight_updates,
                measured_sst_rows_updated=sst_rows_updated,
                measured_sst_weight_updates=sst_weight_updates,
                measured_total_weight_rows_updated=synaptic_rows_updated + interneuron_rows_updated,
                measured_total_weight_updates=synaptic_weight_updates + interneuron_weight_updates,
                local_sigma=self.local_sigma,
                local_sigma_plasticity_gain=local_plasticity_gain,
                d1_nmda_boost=d1_boost,
                d2_flexibility=d2_flex,
                alpha2a_tonus=alpha2a_tonus,
                alpha2a_reference_tonus=alpha2a_reference,
                alpha2a_recurrent_delta=alpha2a_rec_delta,
                alpha2a_enabled=alpha2a_enabled,
                network_reset=net_reset,
                snr_boost=snr_boost,
                recurrent_modulator_gain=musc_rec_gate,
                ff_modulator_gain=nic_ff_gain,
                spike_fraction=float(p1_vals[0]),
                threshold_mean=float(p1_vals[1]),
                threshold_base_mean=float(p1_vals[2]),
                threshold_eff_mean=float(p1_vals[3]),
                soma_voltage_mean=float(p1_vals[4]),
                soma_voltage_p99=voltage_p99[0],
                soma_voltage_pre_reset_mean=float(p1_vals[5]),
                soma_voltage_pre_reset_p99=voltage_p99[1],
                soma_threshold_near_fraction=float(p1_vals[6]),
                soma_threshold_gap_mean=float(p1_vals[7]),
                basal_input_mean=float(p1_vals[8]),
                basal_input_max=float(p1_vals[9]),
                intrinsic_rate_mean=float(p1_vals[10]),
                local_ado_mean=float(p1_vals[11]),
                local_energy_mean=float(p1_vals[12]),
                basal_voltage_mean=float(p1_vals[13]),
                apical_voltage_mean=float(p1_vals[14]),
                effective_ff_current_mean=float(p1_vals[15]),
                inhibitory_current_mean=float(p1_vals[16]),
                apical_inhibitory_current_mean=float(p1_vals[17]),
                metabolic_conductance_mean=float(p1_vals[18]),
                release_probability=float(mod_ctx.get("p_rel", 1.0)),
                a1_gain=float(mod_ctx.get("a1_gain", 1.0)),
                gaba_tonic=float(mod_ctx.get("gaba_tonic", 1.0)),
                gaba_conductance_mean=float(p1_vals[19]),
                ach=float(ach_val), lambda_atp=float(lambda_atp),
                background_event_count=float(self.last_background_stats["event_count"]),
                background_rate_hz_mean=float(self.last_background_stats["rate_hz_mean"]),
                pv_gaba_conductance_mean=float(p1_vals[20]),
                sst_apical_gaba_conductance_mean=float(p1_vals[21]),
                pv_istdp_target_rate=float(rho0),
                excitatory_synaptic_current_mean=float(p1_vals[22]),
                inhibitory_synaptic_current_mean=float(p1_vals[23]),
                excitatory_synaptic_conductance_mean=float(p1_vals[24]),
                inhibitory_synaptic_conductance_mean=float(p1_vals[25]),
                ei_conductance_ratio=pathology_metrics["last_ei_conductance_ratio"],
                opioid_disinhibition=disinh,
                disinhibition_ei_scale=ei_scale,
                ei_charge_ratio=min(
                    1_000_000.0,
                    float(p1_vals[22]) /
                    max(1e-8, float(p1_vals[23]))),
                last_pathology_report=pathology_metrics,
                pathology_state_restore_status=self.pathology_state_restore_status,
            )
        else:
            self.last_phase1_stats = {}

        return ColumnOut(s=out.s, error=out.error,
                         l5_drive=out.s[:, self.l5_idx],
                         v_s=out.v_s, ca=out.ca, rate_d=out.rate_d,
                         local_sigma=self.local_sigma,
                         local_sigma_gain=local_plasticity_gain,
                         formal_l5_drive=out.s[:, self.layer_slices["L5"]],
                         refractory_dwell_summary=out.refractory_dwell_summary,
                         cell_contacts=cell_contacts, voltage_rows=voltage_rows)

    @torch.no_grad()
    def advance_idle(self, dt_ms: float) -> None:
        """Advance state owned by a dormant column without replaying old events.

        Synaptic resources/traces are advanced by MoE's external synaptic
        clock. This method handles neuron, inhibitory-population, dendritic,
        astrocytic, field and cached-input state so the same interval is not
        applied twice to synapses, ATP, or organism chemistry.
        """
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("idle dt_ms must be finite and nonnegative")
        if dt == 0.0:
            return
        tick_ms = float(getattr(self.pyr.cfg, "dt", 1.0))
        if not math.isfinite(tick_ms) or tick_ms <= 0.0:
            raise ValueError("neuron dt must be finite and positive")
        steps = dt / tick_ms
        # Local criticality is elapsed-time state, not a pair of observations
        # that remain adjacent across a long inactive interval. Relax its mean
        # over the silent interval and break the lag-one/lag-two pair.
        self._loc_act_prev1 = 0.0
        self._loc_act_prev2 = 0.0
        self._update_local_activity_statistics(0.0, elapsed_ticks=steps)
        self._loc_act_prev1 = 0.0
        self._loc_act_prev2 = 0.0
        mod_ctx = getattr(self, "_mod_ctx", None)
        ca_clearance_scale = float(
            mod_ctx.get("scco_ca_scale", 1.0) if isinstance(mod_ctx, dict) else 1.0)
        self.pyr.advance_idle(dt, calcium_clearance_scale=ca_clearance_scale)
        self.v_pv = self.v_pv * (0.80 ** steps)
        self.pv = self.v_pv
        self.v_sst = self.v_sst * (0.88 ** steps)
        self.sst = self.v_sst
        self.v_vip = self.v_vip * (0.85 ** steps)
        self.vip = self.vip * (0.80 ** steps)
        self.vip_drive = float(self.vip.mean().item()) if self.vip.numel() else 0.0
        self.dendrite.advance_idle(dt)
        astrocyte = self._ensure_astrocyte()
        if callable(getattr(astrocyte, "advance_idle", None)):
            astrocyte.advance_idle(dt)
            gate = astrocyte.current_gate()
            astrocyte.apply_to_synapses((self.w_ff, self.w_fb, self.w_rec), gate)
            astrocyte.apply_theta_ca_shift(self.dendrite)
        if callable(getattr(self.lfp, "advance_idle", None)):
            self.lfp.advance_idle(dt)
        for name in ("_last_s", "_last_x_ff", "_last_x_fb", "_last_x_rec"):
            value = getattr(self, name, None)
            if isinstance(value, torch.Tensor):
                setattr(self, name, torch.zeros_like(value))
        self._last_transition_available = False
        self._reset_credit_ring()
        self._last_sst_gate = 1.0 / (1.0 + (self.vip_drive / self.kd_vip)
                                     ** self.n_vip_hill)

    def enable_phase1_v8(self, enable_scaffold: bool = True,
                         enable_block_sparse: bool = True,
                         promote_core_quantile: Optional[float] = None) -> None:
        """Включает механизмы Фазы 1 v8.0 (MC-MREI, CT-PNN Scaffold, PDSR Block-Sparse)."""
        self.tick_ladder.degenerate = False
        self.minicolumn_hierarchy.degenerate = False
        for w in (self.w_ff, self.w_fb, self.w_rec):
            w.enable_scaffold = bool(enable_scaffold)
            w.enable_block_sparse = bool(enable_block_sparse)
            if promote_core_quantile is not None:
                w.promote_scaffold_first(weight_quantile=float(promote_core_quantile))

    def phase1_telemetry(self) -> dict[str, object]:
        """Возвращает сводную телеметрию Фазы 1 v8.0 по колонке."""
        return {
            "zone": self.name,
            "local_sigma": float(self.local_sigma),
            "local_sigma_plasticity_gain": float(self.last_phase1_stats.get("local_sigma_plasticity_gain", self.local_sigma)),
            "state_compression_ratio": round(
                float(self.last_phase1_stats.get("compression_ratio", 1.0)), 3
            ),
            "ladder_compression_ratio": round(self.tick_ladder.ladder_compression_ratio(), 3),
            "hot_frac": round(float(self.last_phase1_stats.get("hot_frac", 1.0)), 3),
            "warm_frac": round(float(self.last_phase1_stats.get("warm_frac", 0.0)), 3),
            "cold_frac": round(float(self.last_phase1_stats.get("cold_frac", 0.0)), 3),
            "exact_wakeups": int(self.minicolumn_hierarchy.total_exact_wakeups),
            "measured_neuron_step_elements": int(self.last_phase1_stats.get("measured_neuron_step_elements", 0)),
            "measured_neuron_updates": int(self.last_phase1_stats.get("measured_neuron_updates", 0)),
            "measured_synaptic_rows_updated": int(self.last_phase1_stats.get("measured_synaptic_rows_updated", 0)),
            "measured_synaptic_weight_updates": int(self.last_phase1_stats.get("measured_synaptic_weight_updates", 0)),
            "measured_interneuron_rows_updated": int(self.last_phase1_stats.get("measured_interneuron_rows_updated", 0)),
            "measured_interneuron_weight_updates": int(self.last_phase1_stats.get("measured_interneuron_weight_updates", 0)),
            "measured_total_weight_rows_updated": int(self.last_phase1_stats.get("measured_total_weight_rows_updated", 0)),
            "measured_total_weight_updates": int(self.last_phase1_stats.get("measured_total_weight_updates", 0)),
            "flop_efficiency_ff": round(float(self.w_ff.last_flop_efficiency), 4),
            "scaffold_ff": self.w_ff.scaffold_stats(),
        }

    def _apical_credit_slot(self, tick_id: Optional[int]):
        """Resolve exactly one bounded physical receipt; never coerce a tick."""
        if tick_id is not None and (type(tick_id) is not int or tick_id < 0):
            raise ValueError("Apical credit tick must be a nonnegative Python int")
        if not bool(getattr(self, "_last_transition_available", False)):
            return None
        ring = getattr(self, "_trace_ring", None)
        stamps = getattr(self, "_trace_ring_tick_id", None)
        if not ring or not stamps or len(ring) != len(stamps):
            return None
        latest = (self._trace_ring_ptr - 1) % len(ring)
        if tick_id is None:
            slot = latest
        else:
            matches = [i for i, t in enumerate(stamps) if type(t) is int and t == tick_id]
            if len(matches) != 1:
                return None
            slot = matches[0]
        trace, stamp = ring[slot], stamps[slot]
        if (not isinstance(trace, tuple) or len(trace) < 7
                or type(stamp) is not int or stamp < 0):
            return None
        # A legacy receipt can only borrow the live cache if it is both the
        # latest slot and the current physical owner tick. An inactive zone may
        # retain its last slot while the shared clock advances; do not infer
        # that older legacy branch/SST evidence is still contemporaneous.
        ctx = getattr(self, "_mod_ctx", {})
        current = slot == latest and ("clock_tick" not in ctx or ctx["clock_tick"] == stamp)
        return trace, stamp, current

    def _apical_branch_evidence(self, resolved):
        """Return exposure-time branch/SST evidence or no historical receipt.

        Only the exact latest legacy slot may consult the live cache. Earlier
        legacy snapshots did not record these variables; never guess them.
        """
        trace, stamp, latest = resolved
        compact = False
        if len(trace) >= 9:
            receipt = trace[8]
            if (not isinstance(receipt, tuple) or len(receipt) != 5
                    or receipt[0] not in ("branch-credit-v1", "branch-credit-v2-bool")
                    or type(receipt[1]) is not int or receipt[1] != stamp):
                raise ValueError("Invalid historical dendritic receipt identity")
            compact = receipt[0] == "branch-credit-v2-bool"
            act, on, sst = receipt[2:]
        elif latest:
            act = getattr(self.dendrite, "_last_branch_act", None)
            on = getattr(self.dendrite, "_last_on", None)
            sst = getattr(self, "sst", None)
            if (act is None or on is None or sst is None
                    or getattr(self.dendrite, "_last_somatic_target", None) is None):
                return None
        else:
            return None
        # Validate before V_A or any durable learning changes. The current
        # receipt is a cloned tensor value even after a later physical step.
        s_post = trace[3]
        expected = (s_post.shape[0], self.dendrite.n, self.dendrite.k)
        if (not isinstance(act, torch.Tensor) or not isinstance(on, torch.Tensor)
                or not isinstance(sst, torch.Tensor) or act.shape != expected
                or on.shape != expected or sst.shape != self.sst.shape
                or not all(v.device == s_post.device for v in (act, on, sst))
                or not act.is_floating_point() or not sst.is_floating_point()
                or (on.dtype != torch.bool if compact else not on.is_floating_point())):
            raise ValueError("Invalid historical dendritic receipt tensors")
        checks = [torch.isfinite(act).all(), torch.isfinite(sst).all()]
        if not compact:
            checks.append(torch.isfinite(on).all())
            # Every native plateau mask is binary; malformed legacy values
            # are not reinterpreted as true or silently compressed.
            checks.append(((on == 0) | (on == 1)).all())
        if not bool(torch.stack(checks).all()):
            raise ValueError("Invalid historical dendritic receipt tensors")
        # Native step's `(plateau > 0).float()` dtype is FP32, not the
        # possibly mixed-precision act/error dtype. Reconstruct it exactly.
        return act, on.to(torch.float32) if compact else on, sst

    def learn_apical_gate_for_tick(self, apical_error: torch.Tensor, f_mod: float = 1.0,
                                  tick_id: Optional[int] = None) -> float:
        """Route the distinct SLL apical-gate receiver to the same exposure."""
        ctx = getattr(self, "_mod_ctx", {})
        if ("clock_tick" in ctx and not ctx["learning_enabled"]) or f_mod <= 0.0:
            return 0.0
        resolved = self._apical_credit_slot(tick_id)
        if resolved is None:
            return 0.0
        evidence = self._apical_branch_evidence(resolved)
        if evidence is None:
            return 0.0
        return self.dendrite.learn_apical_gate(
            apical_error, f_mod=f_mod, on_evidence=evidence[1])

    def inject_apical_error(self, apical_err: torch.Tensor,
                            f_mod: float = 1.0,
                            ach: float = 0.5,
                            da_phasic: Optional[float] = None,
                            tick_id: Optional[int] = None) -> torch.Tensor:
        """P1 (Sacramento et al. 2018 / Urbanczik-Senn 2014):
        Инжекция нисходящего целевого сигнала ошибки в апикальные дендриты колонки.
        Деполяризует/гиперполяризует V_A, обучает базальные FF/REC/ветви Poirazi
        и возвращает ошибку для следующей нижележащей зоны."""
        mod_ctx = getattr(self, "_mod_ctx", {})
        external = isinstance(mod_ctx, dict) and "clock_tick" in mod_ctx
        if external:
            if not mod_ctx["learning_enabled"]:
                return torch.zeros_like(self.pyr.v_a)
            ach = float(mod_ctx.get("ach", ach))
            da_phasic = mod_ctx.get("da_phasic", None)
        if (f_mod <= 0.0 or not hasattr(self, "_last_x_ff")
                or not bool(getattr(self, "_last_transition_available", False))):
            return torch.zeros_like(self.pyr.v_a)
        resolved = self._apical_credit_slot(tick_id)
        if resolved is None:
            return torch.zeros_like(self.pyr.v_a)
        trace, _stamp, latest = resolved
        if len(trace) >= 8:
            (x_ff_trace, x_fb_trace, x_rec_trace, s_post, ff_gate, fb_gate,
             rec_gate, sst_g) = trace[:8]
        elif latest:  # pre-SST-receipt snapshot, only current exposure is identifiable
            x_ff_trace, x_fb_trace, x_rec_trace, s_post, ff_gate, fb_gate, rec_gate = trace
            sst_g = float(getattr(self, "_last_sst_gate", 0.5))
        else:
            return torch.zeros_like(self.pyr.v_a)
        evidence = self._apical_branch_evidence(resolved)
        if apical_err.dim() == 1:
            apical_err = apical_err.unsqueeze(0)
        # Гейтинг через VIP/SST: при высоком внимании/новизне (VIP↑ → sst_gate↓)
        # апикальный дендрит открыт для приёма обучающей ошибки сверху!
        sst_g = float(sst_g)
        apical_open = 1.0 - 0.5 * sst_g
        eff_err = (apical_err * apical_open).clamp(-1.5, 1.5)
        # Сдвигаем потенциал апикального дендрита V_A
        self.pyr.v_a = (self.pyr.v_a + eff_err * 6.0).clamp(-100.0, 40.0)
        self.pyr.apical_error = eff_err
        if bool(getattr(self, "freeze_internal_warmup", False)):
            # Keep the error available to the SLL-owned apical-gate receiver.
            # The warmup permits Mesh junction and DendriticTree.w_apical_gate
            # updates; it freezes local column synapses, SST weights, and the
            # basal dendritic tree's broader local learning rule.
            return eff_err
        # SST-интернейроны адаптируются к апикальной ошибке (Mikulasch et al. 2023)
        # Only SST activity that actually occurred can own this local credit.
        # A positive floor here taught silent SST populations from unrelated
        # apical errors and could mutate weights even when no SST signal existed.
        if evidence is not None:
            sst_act = evidence[2].clamp(min=0.0, max=2.0)
            if float(sst_act.abs().max()) > 1e-5:
                self.w_sst_in = (self.w_sst_in + 0.002 * f_mod * torch.outer(
                    sst_act, eff_err.mean(0)
                )).clamp(0.02, 1.5)
        # Локальное трёхфакторное обновление синапсов колонки по апикальному градиенту
        lam_atp = float(mod_ctx["lambda_atp"]) if external else 0.0
        _column_learn(self.w_ff, eff_err, x_ff_trace, s_post, f_mod * 0.65,
                        ach=ach, da_phasic=da_phasic, lambda_atp=lam_atp,
                        transmission_gate=ff_gate)
        _column_learn(self.w_rec, eff_err, x_rec_trace, s_post, f_mod * 0.45,
                         ach=ach, da_phasic=da_phasic, lambda_atp=lam_atp,
                         transmission_gate=rec_gate)
        if getattr(self, "apical_feedback_learning_enabled", False):
            _column_learn(self.w_fb, eff_err, x_fb_trace, s_post, f_mod * 0.55,
                          ach=ach, da_phasic=da_phasic, lambda_atp=lam_atp,
                          transmission_gate=fb_gate)
        if evidence is not None:
            self.dendrite.learn(eff_err, x_ff_trace, f_mod=f_mod * 0.65,
                                branch_evidence=(evidence[0], evidence[1]))
        return eff_err

    def l6_output(self) -> float:
        """Выход кортикоталамического слоя L6 для управления сектором TRN."""
        if not hasattr(self, "_last_s"):
            return 0.5
        sl_l6 = self.layer_slices.get("L6", slice(0, 0))
        if sl_l6.stop > sl_l6.start:
            val = float(self._last_s[:, sl_l6].mean().item())
        else:
            val = float(self._last_s.mean().item())
        return max(0.15, min(1.0, 0.35 + 1.5 * val))

    def consolidate(self, factor: float = 0.5,
                    spindle_gain: float = 1.0,
                    error_level: Optional[float] = None,
                    microglia_boost: float = 1.0,
                    bdnf: float = 0.35) -> Dict[str, object]:
        """Узел 1 + 4: Сонная консолидация w_fast → w_slow под таламическими веретёнами
        и прунинг слабых существующих связей. Рост связей оставлен REM-фазе."""
        synapses = {}
        for name, w in (("w_ff", self.w_ff), ("w_fb", self.w_fb),
                        ("w_rec", self.w_rec)):
            transfer = w.consolidate(factor, spindle_gain=spindle_gain,
                                     return_stats=True) or {}
            n_pruned, _ = w.structural_plasticity(
                error_level=error_level, microglia_boost=microglia_boost,
                bdnf=bdnf, allow_pruning=True, allow_sprouting=False)
            synapses[name] = {**transfer, "edges_pruned": n_pruned,
                              "edges_sprouted": 0,
                              "connected_edges_after": int(w.mask.sum().item())}
        return {"synapses": synapses,
                "edges_pruned": sum(item["edges_pruned"] for item in synapses.values()),
                "edges_sprouted": 0}
