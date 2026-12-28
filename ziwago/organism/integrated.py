"""Clocked orchestration of the existing language cortex; model time is milliseconds."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import math
import random
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from ..action.contextual import ContextualActionGate
from ..cortex.routing_ids import validate_route_lock_ids
from ..thalamus.relay import ThalamusFO, ThalamicHO
from ..thalamus.trn import TRN


@dataclass
class IntegrationConfig:
    ticks_per_token: int = 4
    # Generation may spend up to ticks_per_token on a token.  The incremental
    # budget is driven by normalized candidate entropy, dopamine value, and ATP.
    dwell_value_gain: float = 0.55
    dwell_discount: float = 0.55
    dwell_cost_per_tick: float = 0.20
    dwell_atp_reference: float = 0.5
    dwell_atp_floor: float = 0.05
    dwell_da_tonic_gain: float = 0.5
    dwell_da_phasic_gain: float = 0.5
    max_step_ticks: int = 4096
    max_sleep_ticks: int = 4096
    replay_capacity: int = 128
    replay_interval_ms: int = 40
    replay_transfer: float = 0.1
    replay_audit_enabled: bool = False  # SCCO I-14; diagnostic only
    replay_qualification_enabled: bool = False  # SCCO I-15; capture-only
    meta_replay_priority_enabled: bool = True
    broadcast_gain: float = 0.15
    higher_order_gain: float = 0.1
    baseline_load: float = 0.05
    spike_reference_per_ms: float = 0.05
    current_reference: float = 100.0
    decision_budget_ms: int = 64
    criticality_window: int = 512
    # ── 13.11.2026: ЕДИНЫЙ КОНТУР ────────────────────────────────────────────
    # Раньше эти пять флагов были выключены, и «интегрированная архитектура»
    # оставалась набором переключателей: в живом пути не работал ни таламус,
    # ни TRN, ни AST/GW, ни интероцепция, ни лимбика, ни гиппокамп, ни
    # активная критичность. При этом причинные проводы у них ЕСТЬ и были
    # измерены: лимбика и гиппокамп пишут в `da_phasic` (третий фактор
    # пластичности), объёмная химия — в `organism_context` → `col._mod_ctx`
    # (nmda_gain/vth_shift/gaba_tonic/ahp_block/rate_ceiling/bdnf), а
    # критичность — в силу таламического релея. То есть модули были написаны
    # и подключены, но выключены; теперь контур один и биология включена.
    criticality_control_enabled: bool = True
    criticality_target: float = 0.97
    criticality_gain_rate: float = 0.5
    criticality_gain_min: float = 0.5
    criticality_gain_max: float = 1.5
    homeostasis_interval_ms: int = 32
    volume_chemistry_enabled: bool = True
    interoception_enabled: bool = True
    limbic_enabled: bool = True
    intero_allostatic_threshold: float = 0.35
    intero_sleep_gain: float = 0.008
    intero_met_gain_scale: float = 0.5
    limbic_da_valence_gain: float = 0.5
    dual_hippocampus_enabled: bool = True
    hippo_n_ec: int = 64
    hippo_theta_mode: str = "token"
    hippo_theta_cycle_steps: float = 8.0
    hippo_novelty_da_gain: float = 0.5
    # Optional fixed physical span for a language token. Old snapshots
    # continue using the adaptive window.
    language_full_window: bool = False
    # Experimental local co-agonist wiring. Preserve legacy behavior by default.
    volume_h2s_nmda_enabled: bool = False
    replay_balanced_enabled: bool = False  # Wave44; qualified event scheduling
    replay_resilience_enabled: bool = False  # Wave45; diversity admission + retry cooldown
    replay_homeostasis_enabled: bool = False  # Wave46; energy/pressure scan cadence
    replay_allocation_enabled: bool = False  # Wave48; fresh/carried receipt allocation

    def __post_init__(self):
        self.validate_controls()
        # Preserve default/legacy runtime-tree bytes (which export vars).
        # The class default remains visible to dataclass equality and replace;
        # explicitly enabled experiments own a snapshot-bound attribute.
        if not self.volume_h2s_nmda_enabled:
            self.__dict__.pop("volume_h2s_nmda_enabled", None)
        if not self.replay_balanced_enabled:
            self.__dict__.pop("replay_balanced_enabled", None)
        if not self.replay_resilience_enabled:
            self.__dict__.pop("replay_resilience_enabled", None)
        if not self.replay_homeostasis_enabled:
            self.__dict__.pop("replay_homeostasis_enabled", None)
        if not self.replay_allocation_enabled:
            self.__dict__.pop("replay_allocation_enabled", None)

    def validate_controls(self) -> None:
        """Pure admission for mutable/restored orchestration configuration."""
        if type(self.volume_h2s_nmda_enabled) is not bool:
            raise ValueError("volume_h2s_nmda_enabled must be a bool")
        if not isinstance(self.language_full_window, bool):
            raise ValueError("language_full_window must be a bool")
        if not isinstance(self.replay_qualification_enabled, bool):
            raise ValueError("replay_qualification_enabled must be a boolean")
        if type(self.replay_balanced_enabled) is not bool:
            raise ValueError("replay_balanced_enabled must be a bool")
        if self.replay_balanced_enabled and not self.replay_qualification_enabled:
            raise ValueError("balanced replay requires qualified capture")
        if type(self.replay_resilience_enabled) is not bool:
            raise ValueError("replay_resilience_enabled must be a bool")
        if self.replay_resilience_enabled and not self.replay_balanced_enabled:
            raise ValueError("replay resilience requires balanced qualified replay")
        if type(self.replay_homeostasis_enabled) is not bool:
            raise ValueError("replay_homeostasis_enabled must be a bool")
        if self.replay_homeostasis_enabled and not self.replay_resilience_enabled:
            raise ValueError("replay homeostasis requires resilient qualified replay")
        if type(self.replay_allocation_enabled) is not bool:
            raise ValueError("replay_allocation_enabled must be a bool")
        if self.replay_allocation_enabled and not self.replay_homeostasis_enabled:
            raise ValueError("replay allocation requires homeostatic qualified replay")
        if not isinstance(self.replay_audit_enabled, bool):
            raise ValueError("replay_audit_enabled must be a boolean")
        if not isinstance(self.meta_replay_priority_enabled, bool):
            raise ValueError("meta_replay_priority_enabled must be a boolean")
        for name in ("ticks_per_token", "max_step_ticks", "max_sleep_ticks", "replay_capacity",
                     "replay_interval_ms", "decision_budget_ms", "criticality_window"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (not isinstance(self.homeostasis_interval_ms, int)
                or isinstance(self.homeostasis_interval_ms, bool)
                or self.homeostasis_interval_ms < 1):
            raise ValueError("homeostasis_interval_ms must be a positive integer")
        for name in ("broadcast_gain", "higher_order_gain", "baseline_load", "replay_transfer"):
            if not math.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.ticks_per_token > self.max_step_ticks or self.criticality_window < 32:
            raise ValueError("Token ticks must fit the step budget; the measurement window must be at least 32")
        for name in ("spike_reference_per_ms", "current_reference"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("dwell_value_gain", "dwell_cost_per_tick"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("dwell_atp_reference", "dwell_atp_floor"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.dwell_discount) or not 0 < self.dwell_discount <= 1:
            raise ValueError("dwell_discount must lie in (0, 1]")
        for name in ("dwell_da_tonic_gain", "dwell_da_phasic_gain"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0 < self.criticality_target <= 1.5:
            raise ValueError("criticality_target must lie in (0, 1.5]")
        if not math.isfinite(self.criticality_gain_rate) or self.criticality_gain_rate < 0:
            raise ValueError("criticality_gain_rate must be finite and non-negative")
        if (not math.isfinite(self.criticality_gain_min)
                or not math.isfinite(self.criticality_gain_max)
                or not 0 < self.criticality_gain_min <= 1 <= self.criticality_gain_max):
            raise ValueError("criticality gain bounds must satisfy 0 < min <= 1 <= max")
        if not 0 <= self.intero_allostatic_threshold <= 1:
            raise ValueError("intero_allostatic_threshold must lie in [0, 1]")
        for name in ("intero_sleep_gain", "intero_met_gain_scale", "limbic_da_valence_gain"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not isinstance(self.hippo_n_ec, int) or isinstance(self.hippo_n_ec, bool) or self.hippo_n_ec < 1:
            raise ValueError("hippo_n_ec must be a positive integer")
        if self.hippo_theta_mode not in ("baseline", "fast", "token"):
            raise ValueError("hippo_theta_mode must be baseline, fast or token")
        if not math.isfinite(self.hippo_theta_cycle_steps) or self.hippo_theta_cycle_steps <= 0:
            raise ValueError("hippo_theta_cycle_steps must be positive and finite")
        if not math.isfinite(self.hippo_novelty_da_gain) or self.hippo_novelty_da_gain < 0:
            raise ValueError("hippo_novelty_da_gain must be finite and non-negative")


def resample(vector: torch.Tensor, width: int) -> torch.Tensor:
    return F.interpolate(vector.reshape(1, 1, -1), size=width,
                         mode="linear", align_corners=False).reshape(-1)


def compress_population_for_workspace(vector: torch.Tensor, width: int) -> torch.Tensor:
    """Downsample a population vector with full source-coordinate coverage.

    Unlike point interpolation, adaptive average pooling assigns every source
    coordinate to at least one output bin when reducing dimensionality. It is
    used only at the deep-population → Global Workspace boundary.
    """
    values = torch.as_tensor(vector).detach().float().flatten()
    width = int(width)
    if values.numel() == 0 or width <= 0:
        raise ValueError("workspace population compression requires nonempty input and positive width")
    if values.numel() == width:
        return values
    return F.adaptive_avg_pool1d(values.reshape(1, 1, -1), width).reshape(-1)


def resample_sector_gain(vector: torch.Tensor, width: int) -> torch.Tensor:
    """Раскладка секторного профиля по БЛОКАМ каналов — без размытия.

    Линейная интерполяция 5 секторов в 128 каналов превращала профиль
    «победитель/проигравший = 6.9» в плато (max/4-й = 1.035): конкуренция
    приоритетов внимания терялась ИМЕННО на живом пути, хотя сам гейн AST
    был нормирован правильно. Сектор — это модуль коры, значит он занимает
    блок каналов, а внутри блока приоритет постоянен: контраст профиля
    сохраняется, а не растворяется.
    """
    n = int(vector.numel())
    if n <= 0:
        return torch.zeros(width, dtype=torch.float32, device=vector.device)
    idx = (torch.arange(width, dtype=torch.long, device=vector.device) * n) // max(1, width)
    return vector.detach().float().reshape(-1).index_select(0, idx.clamp_(0, n - 1))


class TornOrganismTickError(RuntimeError):
    """A tick failed mid-update; the organism refuses service until recovery.

    The latch is fail-stop, never silent: the report records which owners
    advanced (chemistry clock, cortical clock, phase) so the partial tick
    stays diagnosable. Recovery is either an explicit snapshot restore
    (`restore_tick_snapshot`) or an acknowledged reset (`clear_torn_state`).
    """

    def __init__(self, api: str, report: dict):
        self.report = dict(report)
        cause = (f"{self.report.get('error_type', 'Unknown')}: "
                 f"{self.report.get('error_message', '')}")
        super().__init__(
            f"{api} refused: the organism tick is torn ({cause}). Recover with "
            "a suitable snapshot restore (full boundary if an external callback "
            "was installed) or clear_torn_state() before driving the organism again.")


class IntegratedOrganism:
    # Runtime-only experimental switch. Class default keeps legacy behavior and
    # adds no serialized checkpoint field; tests may opt in on one instance.
    dwell_refractory_continuation_enabled = False
    # Fail-stop latch for a tick that raised mid-update (Phase 1, 2026-12-20).
    # Class defaults keep restored legacy checkpoints migration-free
    # (AGENTS.md §8.2): the instance attributes appear only when a tick
    # actually starts mutating or fails.
    _torn_tick = None
    _tick_mutating = False
    # Derived runtime cache. It is intentionally not checkpoint state and is
    # invalidated after restoring a runtime snapshot.
    _spatial_contract_cache = None
    _criticality_window_cache = None

    def __init__(self, n_zones: int, n_input: int, n_neurons: int,
                 seed: int = 20, cfg: IntegrationConfig | None = None,
                 collect_telemetry: bool = False):
        self.cfg = cfg or IntegrationConfig()
        self.collect_telemetry = bool(collect_telemetry)
        self.n_zones, self.n_input, self.n_neurons = n_zones, n_input, n_neurons
        self.fo = ThalamusFO(n_input)
        self.trn = TRN(n_input)
        # Retain ceil(n_neurons / 3) cells for HO; this is algebraically
        # n - floor(2*n/3), despite the visually ambiguous legacy expression.
        ho_n_in = max(1, (n_neurons + 2) // 3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 200)
            self.ho = ThalamicHO(ho_n_in, n_input)
        self.actions = ContextualActionGate(n_actions=7, context_dim=n_input, seed=seed + 201)
        self.previous_load = torch.full(
            (n_zones,), self.cfg.baseline_load, dtype=torch.float64)
        self.previous_ca = 0.0
        self.previous_ca_by_zone = torch.zeros(n_zones, dtype=torch.float64)
        self.previous_load_tick = 0
        self.previous_error = 0.0
        self.previous_attention = 0.0
        self.l6_feedback = torch.zeros(n_input)
        self.l5_feedback = torch.zeros(self.ho.n_in)
        # Last observed deep output from explicitly named PFC experts only.
        # It is one cortical tick old at the limbic consumer, which runs before
        # the current MoE step; never substitute the pooled all-expert signal.
        self.pfc_feedback = torch.zeros(self.ho.n_in)
        self.broadcast = torch.zeros(n_input)
        self.ast_priority = torch.full((n_input,), 0.5)
        self.confidence = 0.5
        self.replay = []
        self._meta_replay_priority_pending = 0.0
        self._meta_replay_priority_for_credit = 0.0
        self._last_meta_replay_priority_output = 0.0
        self._last_meta_replay_priority_applied = 0.0
        self.meta_replay_priority_credit_count = 0
        self.replay_evictions = 0
        self.replay_events = 0
        self.replay_synapses = 0
        self.last_replay_ms = 0.0
        self.last_replay_scan_ms = 0.0
        self.learning_enabled = True
        self.training_active = False
        self.reward_baseline = 0.0
        self.reward_events = 0
        # Context is refreshed from the current sensory input in `tick`.
        # Candidate evidence remains an explicit upstream input: the seven
        # action indices have no agreed mapping to cortical experts yet.
        self.action_context = torch.zeros(n_input)
        self.action_evidence = torch.zeros(7)
        self.action_result = {"action": -1, "committed": False, "decision_id": None, "bg_release": 0.0}
        self.last_relay_norm = 0.0
        self.last_broadcast_norm = 0.0
        self.last_tick = {}
        self.criticality = {"available": False, "estimate": None, "reason": "insufficient_window"}
        self.criticality_gain = 1.0
        # ЕДИНЫЙ ВЛАДЕЛЕЦ σ̂ (13.11): `core/criticality.py`. Инлайн-регрессия,
        # которая жила здесь раньше, клампила σ̂ к «~1» — «σ̂≈1» было
        # свойством формулы, а не измерением.
        from ..core.criticality import CriticalityMonitor
        from ..config import HomeostasisCfg
        from ..homeostasis.controller import HomeostaticController
        self._criticality_monitor = CriticalityMonitor(
            target_sigma=self.cfg.criticality_target,
            window_size=self.cfg.criticality_window)
        self._last_spike_total = 0.0
        self._prev_spike_total = 0.0
        # Организменный гомеостаз: измерение (монитор) отдельно от управления
        # (контроллер). Контроллер больше не затирает измерение.
        self.homeostatic = HomeostaticController(
            # Keep the regulator's reference interval fixed at its calibrated
            # 32 ms default. The actual interval is passed to regulate(); tying
            # both values together would cancel dt scaling when cadence changes.
            HomeostasisCfg(target_sigma=self.cfg.criticality_target),
            monitor=self._criticality_monitor)
        self.homeostatic_status = {
            "connected": False,
            "reason": "measurement_unavailable",
            "report": {},
        }
        self.phase_events = []
        self.xchem = None
        self.volume = None
        if self.cfg.volume_chemistry_enabled:
            from ..chemistry.agents import ExtendedChemistry
            from ..chemistry.volume import VolumeTransmission
            self.xchem = ExtendedChemistry()
            self.volume = VolumeTransmission(n_zones * n_neurons)
        self.intero = None
        self.limbic = None
        self._limbic_fe_ema = None
        self._last_intero = None
        self._last_limbic = None
        if self.cfg.interoception_enabled:
            from ..core.interoception import InteroceptiveField
            self.intero = InteroceptiveField([f"z{i}" for i in range(n_zones)],
                                             n_int=16, seed=seed + 202)
        if self.cfg.limbic_enabled:
            from ..emotion.limbic import LimbicSystem
            self.limbic = LimbicSystem(n_input, self.ho.n_in, n_bla=16, seed=seed + 203)
        self.hippo = None
        self._last_hippo = None
        if self.cfg.dual_hippocampus_enabled:
            from ..config import HippocampusCfg
            from ..memory.dual_hippocampus import DualHippocampus
            self.hippo = DualHippocampus(
                HippocampusCfg(n_ec=self.cfg.hippo_n_ec), input_dim=n_input,
                seed=seed + 204, theta_mode=self.cfg.hippo_theta_mode,
                theta_cycle_steps=self.cfg.hippo_theta_cycle_steps)

    def present(self, core, x: torch.Tensor,
                concepts: Optional[List[str]] = None,
                plastic_override: Optional[bool] = None,
                hippocampal_learning_override: Optional[bool] = None,
                route_lock_ids: Optional[List[int]] = None,
                tick_diagnostics: Optional[List[dict]] = None,
                dwell_value_signal: Optional[float] = None,
                dwell_min_ticks: int = 1,
                token_event_at_start: bool = True,
                dwell_refractory_continuation: Optional[bool] = None,
                capture_refractory_dwell: Optional[bool] = None,
                stop_on_zonal_event: bool = False):
        """Run the local-rule inference/training loop.

        The downstream ``tick`` is under ``torch.no_grad()``; plasticity comes
        from the organism's local update rules, not autograd through this path.
        """
        self._assert_tick_consistent("present")
        self.cfg.validate_controls()
        previous_training_active = self.training_active
        spike_sum = l5_sum = gate_sum = None
        formal_l5_sum = None
        zone_event_frames = []
        counts = []
        experts = {}
        # Training and generation must expose the same dwell policy to the
        # temporal mesh decoder. Plasticity stays controlled by training_active;
        # dwell length is a compute policy and must not silently change the
        # feature distribution used by the token readout.
        inference_dwell = (
            self.cfg.ticks_per_token > 1
            and str(getattr(core.chemistry, "phase", "awake")) == "awake"
        )
        route_lock = (validate_route_lock_ids(route_lock_ids, int(core.moe_cortex.n_columns))
                      if route_lock_ids is not None else None)
        # A lock inferred for one token window is a temporary routing policy,
        # valid only while the organism remains in the phase where it was
        # selected. Caller-supplied locks remain explicit and phase-agnostic.
        auto_route_lock = inference_dwell and route_lock_ids is None
        auto_route_lock_phase = "awake" if auto_route_lock else None
        if dwell_value_signal is not None and inference_dwell:
            dwell_report = self.allocate_dwell_budget(
                core, dwell_value_signal, min_ticks=dwell_min_ticks)
            duration = int(dwell_report["allocated_ticks"])
            dwell_report["status"] = "adaptive"
        else:
            duration = int(self.cfg.ticks_per_token)
            dwell_report = {
                "status": "fixed", "value_signal": None,
                "min_ticks": int(duration), "max_ticks": int(duration),
                "allocated_ticks": int(duration), "actual_ticks": 0,
                "path": "life_present_fixed",
            }
        planned_duration = int(duration)
        continuation_requested = bool(
            getattr(self, "dwell_refractory_continuation_enabled", False)
            if dwell_refractory_continuation is None
            else dwell_refractory_continuation)
        if not isinstance(stop_on_zonal_event, bool):
            raise TypeError("stop_on_zonal_event must be a bool")
        if stop_on_zonal_event and (continuation_requested or plastic_override is not False):
            raise ValueError("First-event dwell requires nonplastic steps without refractory retries")
        candidate_capture = bool(
            continuation_requested and token_event_at_start
            and duration < int(self.cfg.ticks_per_token))
        capture_refractory_dwell = bool(
            (candidate_capture if capture_refractory_dwell is None
             else capture_refractory_dwell) and inference_dwell)
        continuation_summary = None
        first_valid_event_tick = None
        # Planning can reject its inputs. Keep it outside the temporary
        # learning-mode mutation so every exception before the first physical
        # tick is state-neutral.
        if plastic_override is not None:
            self.training_active = bool(plastic_override)
        try:
            for tick_index in range(duration):
                result = self.tick(core, x, concepts=concepts,
                                   hippocampal_learning_override=hippocampal_learning_override,
                                   token_event=(token_event_at_start and tick_index == 0),
                                   capture_refractory_dwell=capture_refractory_dwell,
                                   _auto_route_lock_phase=auto_route_lock_phase,
                                   route_lock_ids=route_lock if (
                                       route_lock is not None and (
                                           not auto_route_lock
                                           or core.chemistry.phase == auto_route_lock_phase)
                                   ) else None)
                if auto_route_lock and core.chemistry.phase != auto_route_lock_phase:
                    route_lock = None
                    auto_route_lock = False
                    auto_route_lock_phase = None
                zone_event_frames.extend(getattr(result, "zone_event_frames", ()))
                if (continuation_requested or stop_on_zonal_event) and inference_dwell and first_valid_event_tick is None:
                    for frame in getattr(result, "zone_event_frames", ()):
                        if self._frame_has_valid_zonal_event(core, frame):
                            first_valid_event_tick = int(getattr(frame, "tick_id", -1))
                            break
                if tick_diagnostics is not None:
                    phase1_fields = (
                        "spike_fraction", "threshold_eff_mean",
                        "soma_voltage_pre_reset_mean", "soma_threshold_gap_mean",
                        "soma_threshold_near_fraction", "basal_input_mean",
                        "excitatory_synaptic_conductance_mean",
                        "inhibitory_synaptic_conductance_mean", "ei_conductance_ratio",
                    )
                    column_rows = []
                    for column_id in result.active_expert_ids:
                        stats = getattr(core.moe_cortex.columns[int(column_id)],
                                        "last_phase1_stats", {})
                        column_rows.append({
                            "column_id": int(column_id),
                            **{key: stats.get(key) for key in phase1_fields},
                        })
                    spike_values = result.combined_spikes.detach().float()
                    l5_values = result.combined_l5_drive.detach().float()
                    tick_diagnostics.append({
                        "tick_index": int(tick_index),
                        "active_expert_ids": [int(i) for i in result.active_expert_ids],
                        "combined_spike_nonzero_count": int(torch.count_nonzero(spike_values)),
                        "combined_spike_fraction": float((spike_values != 0).float().mean()),
                        "l5_norm": float(l5_values.norm()),
                        "columns": column_rows,
                    })
                if auto_route_lock and route_lock is None:
                    route_lock = list(result.active_expert_ids)
                if spike_sum is None:
                    spike_sum = torch.zeros_like(result.combined_spikes)
                    l5_sum = torch.zeros_like(result.combined_l5_drive)
                    gate_sum = torch.zeros_like(result.gating_weights)
                formal_l5 = getattr(result, "combined_formal_l5_drive", None)
                if isinstance(formal_l5, torch.Tensor):
                    if formal_l5_sum is None:
                        formal_l5_sum = torch.zeros_like(formal_l5)
                    formal_l5_sum.add_(formal_l5)
                spike_sum.add_(result.combined_spikes)
                l5_sum.add_(result.combined_l5_drive)
                for cid, name in zip(result.active_expert_ids, result.active_expert_names):
                    experts[cid] = name
                    gate_sum[cid] += result.gating_weights[cid]
                counts.append(result.spike_count_window)
                if stop_on_zonal_event and first_valid_event_tick is not None:
                    break
        finally:
            if plastic_override is not None:
                self.training_active = previous_training_active
        if continuation_requested and inference_dwell:
            decision = self._refractory_dwell_decision(
                frames=tuple(zone_event_frames),
                enabled=True,
                adaptive_path=dwell_report.get("status") == "adaptive",
                token_event=bool(token_event_at_start),
                planned_ticks=planned_duration,
                max_ticks=int(self.cfg.ticks_per_token),
                stop_reason=dwell_report.get("stop_reason"),
                phase=str(getattr(core.chemistry, "phase", "unknown")),
            )
            continuation_summary = decision
            if decision["allow"]:
                # This is the one ordinary physical tick immediately following
                # the soft stop. It reuses the same input/context and never
                # repeats the logical token-onset event.
                continuation_training_active = self.training_active
                if plastic_override is not None:
                    self.training_active = bool(plastic_override)
                try:
                    result = self.tick(
                        core, x, concepts=concepts,
                        hippocampal_learning_override=hippocampal_learning_override,
                        token_event=False,
                        capture_refractory_dwell=True,
                        _auto_route_lock_phase=auto_route_lock_phase,
                        route_lock_ids=route_lock if (
                            route_lock is not None and (
                                not auto_route_lock
                                or core.chemistry.phase == auto_route_lock_phase)
                        ) else None)
                finally:
                    if plastic_override is not None:
                        self.training_active = continuation_training_active
                if auto_route_lock and core.chemistry.phase != auto_route_lock_phase:
                    route_lock = None
                    auto_route_lock = False
                    auto_route_lock_phase = None
                extra_frames = tuple(getattr(result, "zone_event_frames", ()))
                zone_event_frames.extend(extra_frames)
                if first_valid_event_tick is None:
                    for frame in extra_frames:
                        if self._frame_has_valid_zonal_event(core, frame):
                            first_valid_event_tick = int(getattr(frame, "tick_id", -1))
                            break
                if tick_diagnostics is not None:
                    phase1_fields = (
                        "spike_fraction", "threshold_eff_mean",
                        "soma_voltage_pre_reset_mean", "soma_threshold_gap_mean",
                        "soma_threshold_near_fraction", "basal_input_mean",
                        "excitatory_synaptic_conductance_mean",
                        "inhibitory_synaptic_conductance_mean", "ei_conductance_ratio",
                    )
                    column_rows = []
                    for column_id in result.active_expert_ids:
                        stats = getattr(core.moe_cortex.columns[int(column_id)],
                                        "last_phase1_stats", {})
                        column_rows.append({
                            "column_id": int(column_id),
                            **{key: stats.get(key) for key in phase1_fields},
                        })
                    spike_values = result.combined_spikes.detach().float()
                    l5_values = result.combined_l5_drive.detach().float()
                    tick_diagnostics.append({
                        "tick_index": int(planned_duration),
                        "active_expert_ids": [int(i) for i in result.active_expert_ids],
                        "combined_spike_nonzero_count": int(torch.count_nonzero(spike_values)),
                        "combined_spike_fraction": float((spike_values != 0).float().mean()),
                        "l5_norm": float(l5_values.norm()),
                        "columns": column_rows,
                        "refractory_continuation": True,
                    })
                if spike_sum is None:
                    raise RuntimeError("refractory continuation has no original dwell tick")
                formal_l5 = getattr(result, "combined_formal_l5_drive", None)
                if isinstance(formal_l5, torch.Tensor):
                    if formal_l5_sum is None:
                        formal_l5_sum = torch.zeros_like(formal_l5)
                    formal_l5_sum.add_(formal_l5)
                spike_sum.add_(result.combined_spikes)
                l5_sum.add_(result.combined_l5_drive)
                for cid, name in zip(result.active_expert_ids, result.active_expert_names):
                    experts[cid] = name
                    gate_sum[cid] += result.gating_weights[cid]
                counts.append(result.spike_count_window)
                continuation_summary["continuation_ticks"] = 1
                continuation_summary["continuation_tick_id"] = (
                    int(extra_frames[0].tick_id) if extra_frames else None)
            else:
                continuation_summary["continuation_ticks"] = 0
        actual_duration = len(counts)
        if stop_on_zonal_event:
            dwell_report.update(planned_ticks=planned_duration, first_valid_event_tick=first_valid_event_tick,
                                stopped_on_event=first_valid_event_tick is not None)
        if continuation_requested and inference_dwell:
            dwell_report.update({
                "planned_ticks": planned_duration,
                "actual_ticks": actual_duration,
                "continuation_ticks": int(
                    (continuation_summary or {}).get("continuation_ticks", 0)),
                "continuation_reason": (continuation_summary or {}).get("reason"),
                "continuation_evidence": continuation_summary,
                "first_valid_event_tick": first_valid_event_tick,
            })
        ids = sorted(experts)
        # A silent final millisecond must not erase earlier evidence or its contributing experts.
        dwell_report["actual_ticks"] = int(actual_duration)
        dwell_report["path"] = "life_present_adaptive" if dwell_report["status"] == "adaptive" \
            else "life_present_fixed"
        dwell_report["error_after"] = float(min(
            1.0, max(0.0, result.mean_somatic_fep_error + result.mean_apical_fep_error)))
        return replace(
            result,
            combined_spikes=spike_sum / actual_duration,
            combined_l5_drive=l5_sum / actual_duration,
            combined_formal_l5_drive=(formal_l5_sum / actual_duration
                                      if formal_l5_sum is not None else
                                      getattr(result, "combined_formal_l5_drive", None)),
            gating_weights=gate_sum / actual_duration,
            active_expert_ids=ids,
            active_expert_names=[experts[i] for i in ids],
            spike_count_window=torch.cat(counts, dim=0),
            dwell_telemetry=dwell_report,
            zone_event_frames=tuple(zone_event_frames))

    @staticmethod
    def _frame_has_valid_zonal_event(core, frame) -> bool:
        mask_fn = getattr(getattr(core, "spiking_language_loop", None),
                          "_final_zonal_source_mask", None)
        if not callable(mask_fn):
            return False
        mask = mask_fn(frame)
        return bool(isinstance(mask, torch.Tensor) and mask.numel() and mask.any())

    @staticmethod
    def _refractory_dwell_decision(*, frames, enabled: bool,
                                    adaptive_path: bool, token_event: bool,
                                    planned_ticks: int, max_ticks: int,
                                    stop_reason: Optional[str], phase: str) -> dict:
        """Fail-closed gate for one bounded continuation of the current window."""
        result = {"allow": False, "reason": "unknown", "qualifying_count": 0,
                  "other_supra_blocker_count": 0, "metabolic_blocked_supra_count": 0,
                  "active_zone_ids": [], "evidence_tick_id": None,
                  "batch_size": None}
        if not enabled:
            result["reason"] = "disabled"
            return result
        if not adaptive_path:
            result["reason"] = "not_adaptive_language_path"
            return result
        if not token_event:
            result["reason"] = "not_new_logical_decision"
            return result
        if planned_ticks >= max_ticks:
            result["reason"] = "hard_max_exhausted"
            return result
        if stop_reason != "marginal_value_below_cost":
            result["reason"] = "original_stop_not_marginal_cost"
            return result
        if phase != "awake":
            result["reason"] = "awake_gate_closed"
            return result
        if not frames:
            result["reason"] = "missing_current_tick_frame"
            return result
        stamps = [getattr(frame, "tick_id", None) for frame in frames]
        if (len(stamps) != planned_ticks
                or any(type(t) is not int or t < 0 for t in stamps)
                or any(b != a + 1 for a, b in zip(stamps, stamps[1:]))):
            result["reason"] = "incomplete_or_nonconsecutive_tick_evidence"
            return result
        geometry = None
        for frame in frames:
            mask = getattr(frame, "mesh_final_source", None)
            if not isinstance(mask, torch.Tensor):
                mask = getattr(frame, "mesh_winner_zones", None)
            if (not isinstance(mask, torch.Tensor) or mask.numel() == 0
                    or mask.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)):
                result["reason"] = "missing_or_stale_mesh_event_mask"
                return result
            spikes = getattr(frame, "spikes_by_zone", None)
            if (not isinstance(spikes, torch.Tensor) or spikes.ndim != 3
                    or any(dim == 0 for dim in spikes.shape)
                    or tuple(mask.shape) != tuple(spikes.shape[1:])
                    or not bool(torch.isfinite(spikes).all())):
                result["reason"] = "missing_or_invalid_zonal_spikes"
                return result
            if geometry is None:
                geometry = tuple(spikes.shape)
            elif tuple(spikes.shape) != geometry:
                result["reason"] = "inconsistent_window_geometry"
                return result
            # Native final-source tags: -2 is recurrent, -1 absent,
            # 0..Z-1 are actual zonal sources. Neither malformed physical
            # geometry nor an unknown sentinel can authorize an extra tick.
            if bool(((mask < -2) | (mask >= spikes.shape[0])).any()):
                result["reason"] = "missing_or_stale_mesh_event_mask"
                return result
            if bool((mask >= 0).any()):
                result["reason"] = "already_eventful_window"
                return result
            if bool((spikes != 0).any()):
                result["reason"] = "zonal_spike_already_emitted"
                return result
        current = frames[-1]
        active = tuple(getattr(current, "active_zone_ids", ()))
        if (any(type(cid) is not int or not 0 <= cid < current.spikes_by_zone.shape[0]
                for cid in active) or len(set(active)) != len(active)):
            result["reason"] = "invalid_active_zone_identity"
            return result
        zone_rows = getattr(current, "refractory_dwell_by_zone", None)
        if not active or not isinstance(zone_rows, dict):
            result["reason"] = "missing_active_zone_evidence"
            return result
        result["active_zone_ids"] = list(active)
        tick_id = int(getattr(current, "tick_id", -1))
        qualifying = 0
        other = 0
        metabolic = 0
        batch_sizes = set()
        for cid in active:
            row = zone_rows.get(cid, zone_rows.get(str(cid)))
            if not isinstance(row, dict):
                result["reason"] = "missing_active_zone_evidence"
                return result
            if (type(row.get("tick_id")) is not int or row["tick_id"] != tick_id
                    or row.get("valid") is not True):
                result["reason"] = "stale_or_invalid_comparator_evidence"
                return result
            if type(row.get("nonfinite_count")) is not int or row["nonfinite_count"] != 0:
                result["reason"] = "nonfinite_comparator_evidence"
                return result
            names = ("batch_size", "qualifying_count", "other_supra_blocker_count",
                     "metabolic_blocked_supra_count", "supra_count")
            values = [row.get(k) for k in names]
            if any(type(v) is not int or v < 0 for v in values):
                result["reason"] = "invalid_comparator_counts"
                return result
            batch_size, q, o, m, supra = values
            # This gate already required every observed zone to be silent.
            # The native summary partitions supra-threshold cells into
            # qualifying and other blockers when no spike was emitted.
            cell_count = row.get("cell_count")
            if (q + o != supra or m > supra
                    or supra > current.spikes_by_zone.shape[1] * current.spikes_by_zone.shape[2]
                    or (cell_count is not None and
                        (type(cell_count) is not int or
                         cell_count != current.spikes_by_zone.shape[1] * current.spikes_by_zone.shape[2]))):
                result["reason"] = "inconsistent_comparator_counts"
                return result
            batch_sizes.add(batch_size)
            qualifying += q
            other += o
            metabolic += m
        result.update({"qualifying_count": qualifying,
                       "other_supra_blocker_count": other,
                       "metabolic_blocked_supra_count": metabolic,
                       "evidence_tick_id": tick_id,
                       "batch_size": sorted(batch_sizes)})
        if batch_sizes != {1} or current.spikes_by_zone.shape[1] != 1:
            result["reason"] = "batch_not_isolated"
            return result
        if metabolic:
            result["reason"] = "metabolic_gate_blocker"
            return result
        if qualifying <= 0:
            result["reason"] = "no_refractory_expiry_candidate"
            return result
        if other:
            result["reason"] = "other_supra_threshold_blocker"
            return result
        result["allow"] = True
        result["reason"] = "refractory_expiry_is_only_blocker"
        return result

    def allocate_dwell_budget(self, core, value_signal: float, *,
                              min_ticks: int = 1, max_ticks: Optional[int] = None) -> dict:
        """Price each extra cortical tick against expected value and ATP.

        ``value_signal`` is normalized predictive entropy in [0, 1]. Dopamine
        supplies a bounded value/vigor modulation (tonic level plus signed
        phasic RPE); ATP raises the price of further computation. The expected
        information gain has diminishing returns across extra ticks. This is a
        transparent generation policy, not a learned value function.
        """
        cfg = self.cfg
        value_signal = float(value_signal)
        if not math.isfinite(value_signal) or not 0.0 <= value_signal <= 1.0:
            raise ValueError("value_signal must be finite and lie in [0, 1]")
        if max_ticks is None:
            max_ticks = cfg.ticks_per_token
        if (isinstance(min_ticks, bool) or not isinstance(min_ticks, int)
                or isinstance(max_ticks, bool) or not isinstance(max_ticks, int)
                or not 1 <= min_ticks <= max_ticks <= cfg.ticks_per_token):
            raise ValueError("dwell tick bounds must satisfy 1 <= min <= max <= ticks_per_token")

        chemistry = core.chemistry
        try:
            atp = chemistry._validated_fraction_pool("zone_atp")
        except ValueError as exc:
            raise ValueError(f"invalid dwell ATP evidence: {exc}") from exc
        energy = float(atp.mean())
        # Match the established canonical +0.0 at zero energy.
        energy = max(0.0, energy)
        da_enabled = bool(getattr(core, "chemistry_actuation_enabled", True))
        physiology_cfg = chemistry.physiology_cfg
        da_target = float(physiology_cfg.da_tonic_target)
        phasic_limit = float(physiology_cfg.phasic_limit)
        if not math.isfinite(da_target) or not math.isfinite(phasic_limit) or phasic_limit <= 0.0:
            raise ValueError("dwell dopamine calibration must be finite and positive where required")
        for key in ("dwell_atp_reference", "dwell_atp_floor", "dwell_value_gain",
                    "dwell_cost_per_tick", "dwell_da_tonic_gain", "dwell_da_phasic_gain",
                    "dwell_discount"):
            v = getattr(cfg, key)
            if (not math.isfinite(v) or v < 0
                    or (key in ("dwell_atp_reference", "dwell_atp_floor") and v <= 0)
                    or (key == "dwell_discount" and not 0 < v <= 1)):
                raise ValueError(f"invalid dwell policy {key}")
        if da_enabled:
            try:
                chemical = chemistry.bundle()
            except ValueError as exc:
                # The chemistry owner may now reject before returning a
                # bundle; retain the dwell API's diagnostic boundary.
                raise ValueError(f"invalid dwell chemical evidence: {exc}") from exc
            # Dwell is planned before the next cortical tick. Read the current
            # physiology owner so a reward issued since the previous tick is
            # visible immediately. last_tick.da_phasic is an effective,
            # previous-tick aggregate (reward trace + limbic/hippocampal
            # transients) and must not shadow a newer reward trace.
            da = float(chemical["da"])
            da_phasic = float(chemical["da_phasic"])
        else:
            # Chemistry-off removes receptor actuation, not physical owner
            # admission. A malformed current transmitter/phase cannot price
            # an upcoming tick that is guaranteed to reject its state.
            try:
                chemistry._validate_live_scalar_state()
            except (ValueError, TypeError) as exc:
                raise ValueError(f"invalid dwell chemical evidence: {exc}") from exc
            da, da_phasic = da_target, 0.0
        if not math.isfinite(da) or not math.isfinite(da_phasic):
            raise ValueError("dwell dopamine evidence must be finite")
        tonic_deviation = (da - da_target) / max(1.0, da_target)
        phasic_scale = max(0.25, phasic_limit * 0.5)
        phasic_value = math.tanh(da_phasic / phasic_scale)
        raw_gain = (1.0 + cfg.dwell_da_tonic_gain * tonic_deviation
                    + cfg.dwell_da_phasic_gain * phasic_value)
        if not math.isfinite(raw_gain):
            raise ValueError("dwell dopamine gain overflow")
        dopamine_multiplier = max(0.25, min(2.0, raw_gain))
        energy_cost = (cfg.dwell_cost_per_tick * cfg.dwell_atp_reference
                       / max(cfg.dwell_atp_floor, energy))

        if not math.isfinite(energy_cost):
            raise ValueError("dwell energy cost overflow")
        allocated = min_ticks
        decisions = []
        for extra_index in range(max_ticks - min_ticks):
            expected_gain = (value_signal * cfg.dwell_value_gain
                             * (cfg.dwell_discount ** extra_index))
            valued_gain = expected_gain * dopamine_multiplier
            net_value = valued_gain - energy_cost
            if not math.isfinite(net_value):
                raise ValueError("dwell marginal value overflow")
            continue_compute = net_value > 0.0
            decisions.append({
                "next_tick": int(allocated + 1),
                "expected_information_gain": expected_gain,
                "dopamine_valued_gain": valued_gain,
                "atp_cost_estimate": energy_cost,
                "net_expected_value": net_value,
                "continue": continue_compute,
            })
            if not continue_compute:
                break
            allocated += 1
        reason = "maximum_budget" if allocated == max_ticks else "marginal_value_below_cost"
        return {
            "status": "planned", "path": "adaptive_dwell_planner",
            "value_signal": value_signal,
            "value_signal_source": "normalized_pre_cortical_candidate_entropy",
            "dopamine_enabled": da_enabled, "da_tonic": da,
            "da_phasic": da_phasic, "da_tonic_target": da_target,
            "da_source": "current_physiology_state",
            "da_phasic_source": "current_reward_trace_before_cortical_tick",
            "dopamine_value_multiplier": dopamine_multiplier,
            "atp_mean": energy, "atp_cost_estimate_per_tick": energy_cost,
            "min_ticks": min_ticks, "max_ticks": max_ticks,
            "allocated_ticks": allocated, "actual_ticks": 0,
            "stop_reason": reason, "marginal_decisions": decisions,
            "policy": {
                "value_gain": cfg.dwell_value_gain,
                "diminishing_return": cfg.dwell_discount,
                "atp_reference": cfg.dwell_atp_reference,
                "atp_floor": cfg.dwell_atp_floor,
                "da_tonic_gain": cfg.dwell_da_tonic_gain,
                "da_phasic_gain": cfg.dwell_da_phasic_gain,
            },
        }

    @torch.no_grad()
    def present_fast(self, core, x: torch.Tensor,
                     concepts: Optional[List[str]] = None,
                     hippocampal_learning_override: Optional[bool] = None):
        """Run one complete organism tick with plasticity closed.

        "Fast" now means a one-tick compute budget. It no longer skips action,
        thalamic, limbic, hippocampal, workspace, meta-control or chemistry
        updates; those remain the same pathway used by ``present``.
        """
        self._assert_tick_consistent("present_fast")
        previous_training_active = self.training_active
        self.training_active = False
        try:
            out = self.tick(core, x, concepts=concepts,
                            token_event=True,
                            hippocampal_learning_override=hippocampal_learning_override)
        finally:
            self.training_active = previous_training_active
        out.dwell_telemetry = {
            "status": "single_tick_full_path", "min_ticks": 1,
            "max_ticks": 1, "allocated_ticks": 1, "actual_ticks": 1,
            "path": "life_tick_full_organism",
        }
        return out

    # ── Tick transaction contract (Phase 1, 2026-12-20) ─────────────────────
    # Direct ticks are fail-stop: a mid-tick exception latches a torn-state
    # report and the organism refuses further driving until it is restored or
    # the reset is acknowledged. `atomic_tick` is the opt-in all-or-nothing
    # form. The generation decoder keeps its own wider transaction; this
    # closes the uncovered direct-tick/training-wave gap from the Phase 1
    # registry (TECHNICAL_DEBT_PLAN, раздел A).
    _TICK_SNAPSHOT_RUNTIME_VERSION = 2

    def _assert_tick_consistent(self, api: str) -> None:
        report = self._torn_tick
        if report is not None:
            raise TornOrganismTickError(api, report)

    def _build_torn_report(self, exc: BaseException, core) -> dict:
        chem = getattr(core, "chemistry", None)
        cortex = getattr(core, "moe_cortex", None)
        def scalar(owner, name, cast, default):
            try:
                return cast(getattr(owner, name, default))
            except (TypeError, ValueError, OverflowError, RuntimeError):
                return default
        return {
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "chemistry_tick": scalar(chem, "tick", int, -1),
            "chemistry_time_ms": scalar(chem, "time_ms", float, float("nan")),
            "chemistry_phase": scalar(chem, "phase", str, "unknown"),
            "cortex_global_clock_tick": scalar(cortex, "global_clock_tick", int, -1),
            "contract": "fail_stop",
        }

    @property
    def torn_tick_report(self) -> Optional[dict]:
        """Diagnostics of a mid-tick failure, or None while consistent."""
        report = self._torn_tick
        return dict(report) if report is not None else None

    def clear_torn_state(self) -> None:
        """Acknowledge a torn tick and resume service without a state restore."""
        self._torn_tick = None

    @staticmethod
    def _admit_tick_chemistry_structure(roots: dict) -> None:
        """Same-version chemistry images must contain all native owner fields.

        Exact rollback may deliberately preserve malformed *values*, just as
        it preserves an invalid replay queue. Missing serialized fields are
        different: loading one would erase an owner attribute or silently
        inherit the dataclass default. Do not perform migration in this API.
        """
        from dataclasses import fields
        from ..config import ChemistryCfg
        from .physiology import PhysiologyConfig, V20ChemState
        from ..cortex.moe_cortex import _resolve_runtime_class

        entry = roots["chemistry"]
        attrs = entry.get("attributes") if isinstance(entry, dict) else None
        required = {"cfg", "physiology_cfg", "s", "n_zones", "tick", "time_ms",
                    "phase", "is_awake", "phase_elapsed_ms", "zone_atp",
                    "zone_ado", "zone_load", "vlpo", "phase_events",
                    "ticks_awake", "ticks_asleep", "reward_events",
                    "last_reward", "last_inputs"}
        if not isinstance(attrs, dict) or not required.issubset(attrs):
            raise ValueError("tick snapshot incomplete chemistry owner attributes")

        def dereference(node):
            # Native chemistry normally owns these dataclasses directly.
            # Preserve supported shared-object topology when already emitted
            # through another root, without a second tree walk on normal inputs.
            if isinstance(node, dict) and "__object_ref__" in node:
                reference = node["__object_ref__"]
                pending = [roots]
                while pending:
                    candidate = pending.pop()
                    if isinstance(candidate, dict):
                        if candidate.get("__object_id__") == reference and "__object__" in candidate:
                            return candidate
                        pending.extend(candidate.values())
                    elif isinstance(candidate, (list, tuple)):
                        pending.extend(candidate)
                raise ValueError("tick snapshot missing referenced chemistry owner")
            return node

        for name, cls in (("cfg", ChemistryCfg),
                          ("physiology_cfg", PhysiologyConfig),
                          ("s", V20ChemState)):
            node = dereference(attrs[name])
            tag = node.get("__object__") if isinstance(node, dict) else None
            expected = f"{cls.__module__}:{cls.__name__}"
            if tag != expected:
                try:
                    module, class_name = tag.split(":", 1)
                    compatible = issubclass(_resolve_runtime_class(module, class_name), cls)
                except (TypeError, ValueError, AttributeError, ImportError):
                    compatible = False
                if not compatible:
                    raise ValueError(f"tick snapshot chemistry {name} has wrong owner type")
            contents = node.get("attributes")
            if (not isinstance(contents, dict)
                    or not {field.name for field in fields(cls)}.issubset(contents)):
                raise ValueError(f"tick snapshot incomplete chemistry {name} attributes")

    def export_tick_snapshot(self, core) -> dict:
        """Capture the full dynamic state one tick can mutate.

        The four roots are exactly the tick-mutating owners: the integrated
        driver, physiology (clocks, phase, zones, extended chemistry), the SON
        column and the cortical columns (including eligibility and u_syn,
        which a plastic tick mutates). One shared export memo keeps tensors
        shared across roots shared in the snapshot; RNG states make a
        rollback replay deterministic. External callbacks are not part of
        these roots and cannot be made transactional by this local snapshot.
        """
        import numpy as np
        from ..cortex.moe_cortex import export_runtime_tree
        from ..cortex.spiking_language import require_quiescent_prediction_credit
        require_quiescent_prediction_credit(core.spiking_language_loop, "tick snapshot export")
        if getattr(core, "external_sleep_phase_fn", None) is not None:
            raise RuntimeError("tick snapshot cannot include a nontransactional external sleep callback")
        roots = {"life": self, "chemistry": core.chemistry,
                 "son_column": core.son_column, "moe_cortex": core.moe_cortex}
        numpy_state = np.random.get_state()
        encoded_roots = export_runtime_tree(roots)
        self._admit_tick_chemistry_structure(encoded_roots)
        return {
            "runtime_version": self._TICK_SNAPSHOT_RUNTIME_VERSION,
            "roots": encoded_roots,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "numpy_rng": {"name": numpy_state[0],
                          "keys": torch.from_numpy(numpy_state[1].astype(np.int64)),
                          "pos": numpy_state[2], "has_gauss": numpy_state[3],
                          "cached_gaussian": numpy_state[4]},
            # Never initialize CUDA merely to snapshot a CPU organism.
            "cuda_rng": (torch.cuda.get_rng_state_all()
                         if torch.cuda.is_initialized() else None),
        }

    def restore_tick_snapshot(self, core, state: dict) -> None:
        """Restore an exact same-process tick snapshot, or fail closed.

        Check complete data-only roots and random-state receipts before any
        owner is written. Structural preflight is not a general semantic or
        device-allocation guarantee: an exceptional failure during commit
        latches a torn restore rather than silently permitting more writes.
        """
        import numpy as np
        from ..cortex.moe_cortex import load_runtime_tree, validate_runtime_tree_data
        from ..cortex.spiking_language import require_quiescent_prediction_credit
        if (not isinstance(state, dict)
                or type(state.get("runtime_version")) is not int
                or state.get("runtime_version") != self._TICK_SNAPSHOT_RUNTIME_VERSION):
            raise ValueError("Unsupported organism tick snapshot (complete RNG state required)")
        require_quiescent_prediction_credit(core.spiking_language_loop, "tick snapshot restore")
        if getattr(core, "external_sleep_phase_fn", None) is not None:
            raise RuntimeError("tick snapshot cannot restore a nontransactional external sleep callback")
        roots = {"life": self, "chemistry": core.chemistry,
                 "son_column": core.son_column, "moe_cortex": core.moe_cortex}
        required = {"runtime_version", "roots", "torch_rng", "python_rng", "numpy_rng", "cuda_rng"}
        if not required.issubset(state) or not isinstance(state["roots"], dict) or set(state["roots"]) != set(roots):
            raise ValueError("tick snapshot is missing a complete owner or RNG receipt")
        ordered = {name: state["roots"][name] for name in roots}
        # Same-process snapshots must carry essential root fields and match
        # native geometry. A correctly tagged empty object must not erase a
        # physical owner. Nested semantic admission is still module-specific.
        essential = {
            "life": {"cfg", "actions", "n_zones", "n_input", "n_neurons", "previous_load", "previous_ca", "previous_ca_by_zone", "replay", "training_active"},
            "chemistry": {"cfg", "physiology_cfg", "s", "n_zones", "tick", "time_ms", "phase", "zone_atp", "zone_ado", "zone_load"},
            "son_column": {"gw", "ast", "meta_head", "n_cols", "n_son", "d_vec", "v_son"},
            "moe_cortex": {"columns", "synaptic_mesh", "global_clock_tick", "n_columns", "neurons_per_column", "n_in", "w_router"},
        }
        dimensions = {"life": ("n_zones", "n_input", "n_neurons"),
                      "chemistry": ("n_zones",), "son_column": ("n_cols", "n_son", "d_vec"),
                      "moe_cortex": ("n_columns", "neurons_per_column", "n_in")}
        for name, current in roots.items():
            entry = ordered[name]
            expected = f"{type(current).__module__}:{type(current).__name__}"
            if not isinstance(entry, dict) or entry.get("__object__") != expected:
                raise ValueError(f"tick snapshot owner identity mismatch: {name}")
            attrs = entry.get("attributes")
            if not isinstance(attrs, dict) or not essential[name].issubset(attrs):
                raise ValueError(f"tick snapshot incomplete owner attributes: {name}")
            if any(type(attrs[field]) is not int or attrs[field] != getattr(current, field)
                   for field in dimensions[name]):
                raise ValueError(f"tick snapshot geometry mismatch: {name}")
        # Shared-object references are validated across the four roots in the
        # same order as export. No clone or live state write is needed.
        validate_runtime_tree_data(ordered)
        self._admit_tick_chemistry_structure(ordered)
        try:
            cpu_rng = state["torch_rng"]
            if (not isinstance(cpu_rng, torch.Tensor) or cpu_rng.dtype != torch.uint8
                    or cpu_rng.device.type != "cpu" or cpu_rng.ndim != 1):
                raise ValueError("invalid torch CPU RNG receipt")
            torch.Generator(device="cpu").set_state(cpu_rng)
            python_state = load_runtime_tree(None, state["python_rng"])
            random.Random(0).setstate(python_state)
            ns = state["numpy_rng"]
            keys = ns["keys"]
            if (ns["name"] != "MT19937" or not isinstance(keys, torch.Tensor)
                    or keys.dtype != torch.int64 or keys.device.type != "cpu"
                    or tuple(keys.shape) != (624,) or bool((keys < 0).any())
                    or bool((keys > 2**32-1).any()) or type(ns["pos"]) is not int
                    or not 0 <= ns["pos"] <= 624 or type(ns["has_gauss"]) is not int
                    or ns["has_gauss"] not in (0, 1) or not math.isfinite(float(ns["cached_gaussian"]))):
                raise ValueError("invalid NumPy RNG receipt")
            numpy_state = (ns["name"], keys.numpy().astype(np.uint32), ns["pos"],
                           ns["has_gauss"], ns["cached_gaussian"])
            np.random.RandomState(0).set_state(numpy_state)
        except (ValueError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError) as exc:
            raise ValueError("invalid tick snapshot RNG receipt") from exc
        cuda_rng = state["cuda_rng"]
        cuda_initialized = torch.cuda.is_initialized()
        if cuda_rng is None and cuda_initialized:
            raise RuntimeError("Cannot exactly restore a tick snapshot predating CUDA initialization")
        if cuda_rng is not None:
            if not cuda_initialized or not isinstance(cuda_rng, (list, tuple)):
                raise ValueError("tick snapshot CUDA RNG requires the original initialized devices")
            current_cuda_rng = torch.cuda.get_rng_state_all()
            if (len(cuda_rng) != len(current_cuda_rng)
                    or any(not isinstance(x, torch.Tensor) or x.dtype != y.dtype
                           or x.shape != y.shape or x.device.type != "cpu"
                           for x, y in zip(cuda_rng, current_cuda_rng))):
                raise ValueError("tick snapshot CUDA RNG receipt geometry mismatch")
        memo = {}
        try:
            for name, current in roots.items():
                # Same-version, same-process snapshots describe complete roots.
                restored = load_runtime_tree(current, ordered[name], memo,
                                             _remove_missing_attributes=True)
                if restored is not current:
                    raise RuntimeError(f"tick snapshot replaced owner {name}")
            torch.set_rng_state(cpu_rng)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            # Neither process-local derived cache may survive restoration.
            self.__dict__.pop("_spatial_contract_cache", None)
            self.__dict__.pop("_criticality_window_cache", None)
        except BaseException as exc:
            # This can still occur on a semantic nested owner or device
            # failure not covered by structural validation. Do not lie about
            # atomicity, and block subsequent reward/credit/tick writes.
            self._torn_tick = {**self._build_torn_report(exc, core),
                               "contract": "fail_stop_restore_failed"}
            raise

    def atomic_tick(self, core, x: torch.Tensor, **tick_kwargs):
        """Run one organism tick as an all-or-nothing transaction.

        This local transaction excludes externally owned hooks. An installed
        sleep callback may update a readout or outer REM owner beyond the saved
        roots; such a tick must use ordinary fail-stop or a wider transaction.
        The pre-tick dynamic state is exported first; if the tick raises after
        mutating state, the snapshot is restored and the torn latch cleared,
        so the organism stays exactly at its pre-tick state and the original
        error propagates. If the rollback itself fails, the latch stays set
        with rollback diagnostics. The snapshot cost is deliberate: this is
        the opt-in contract for callers needing single-tick atomicity; the
        default `tick` remains fail-stop with zero happy-path overhead.
        """
        self._assert_tick_consistent("atomic_tick")
        from ..cortex.spiking_language import require_quiescent_prediction_credit
        require_quiescent_prediction_credit(core.spiking_language_loop, "atomic tick")
        if getattr(core, "external_sleep_phase_fn", None) is not None:
            raise RuntimeError("atomic_tick cannot include a nontransactional external sleep callback")
        snapshot = self.export_tick_snapshot(core)
        try:
            return self.tick(core, x, **tick_kwargs)
        except BaseException as tick_error:
            if self.torn_tick_report is None:
                # State-neutral rejection (input validation): nothing to undo.
                raise
            try:
                self.restore_tick_snapshot(core, snapshot)
                # The healthy pre-tick snapshot owns the latch too. Explicitly
                # setting None here would invent an absent serialized field.
                if self.torn_tick_report is not None:
                    raise RuntimeError("tick snapshot restored a torn-state latch")
            except BaseException as rollback_error:
                self._torn_tick = {
                    **self._build_torn_report(tick_error, core),
                    "rollback_error": f"{type(rollback_error).__name__}: {rollback_error}",
                    "contract": "fail_stop_rollback_failed",
                }
                raise RuntimeError(
                    "organism tick failed and rollback was incomplete: "
                    f"{type(rollback_error).__name__}: {rollback_error}"
                ) from rollback_error
            raise

    @torch.no_grad()
    def tick(self, core, x: torch.Tensor,
             concepts: Optional[List[str]] = None,
             route_lock_ids: Optional[List[int]] = None,
             hippocampal_learning_override: Optional[bool] = None,
             token_event: bool = False,
             _auto_route_lock_phase: Optional[str] = None,
             capture_refractory_dwell: bool = False):
        """Run one local-rule organism tick (fail-stop contract).

        On success every subsystem update commits. If the tick raises after
        its first state mutation, the organism latches a torn-state report and
        every subsequent tick/present refuses service until
        `restore_tick_snapshot()` or `clear_torn_state()`; see `atomic_tick()`
        for the all-or-nothing single-tick form. Input validation stays
        state-neutral: a rejected input does not latch anything.
        """
        self._assert_tick_consistent("tick")
        self._tick_mutating = False
        try:
            return self._tick_impl(core, x, concepts=concepts,
                                   route_lock_ids=route_lock_ids,
                                   hippocampal_learning_override=hippocampal_learning_override,
                                   token_event=token_event,
                                   _auto_route_lock_phase=_auto_route_lock_phase,
                                   capture_refractory_dwell=capture_refractory_dwell)
        except BaseException as exc:
            if self._tick_mutating:
                self._torn_tick = self._build_torn_report(exc, core)
            raise
        finally:
            self.__dict__.pop("_tick_mutating", None)

    def _admit_selected_replay(self, core, item: dict) -> None:
        """Check native replay inputs before removing a durable queue record.

        Only the selected record gets tensor scans; all priorities are
        checked cheaply before selection. This is not a general guarantee
        against a later failure in a physical owner.
        """
        cue = item.get("cue")
        if (not isinstance(cue, torch.Tensor) or cue.layout != torch.strided
                or not cue.is_floating_point() or tuple(cue.shape) != (self.n_input,)):
            raise ValueError("replay cue has invalid native geometry")
        rows = item.get("columns")
        if not isinstance(rows, (list, tuple)):
            raise ValueError("replay columns must be an exposure sequence")
        evidence = [cue]
        ids = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("invalid replay column receipt")
            cid, pre = row.get("id"), row.get("pre")
            if (type(cid) is not int or not 0 <= cid < len(core.moe_cortex.columns)
                    or cid in ids):
                raise ValueError("replay contains invalid or repeated cortical exposure")
            ids.add(cid)
            width = core.moe_cortex.columns[cid].w_ff.n_pre
            if (not isinstance(pre, torch.Tensor) or pre.layout != torch.strided
                    or not pre.is_floating_point() or pre.numel() != width):
                raise ValueError("replay cortical afferent does not match the synaptic width")
            evidence.append(pre)
        pending = {}
        for tensor in evidence:
            valid = torch.isfinite(tensor).all()
            if tensor.device.type == "cpu":
                if not bool(valid):
                    raise ValueError("replay contains nonfinite sensory or afferent evidence")
            else:
                pending.setdefault(tensor.device, []).append(valid)
        for group in pending.values():
            if not bool(torch.stack(group).all().item()):
                raise ValueError("replay contains nonfinite sensory or afferent evidence")

    @torch.no_grad()
    def _tick_impl(self, core, x: torch.Tensor,
                   concepts: Optional[List[str]] = None,
                   route_lock_ids: Optional[List[int]] = None,
                   hippocampal_learning_override: Optional[bool] = None,
                   token_event: bool = False,
                   _auto_route_lock_phase: Optional[str] = None,
                   capture_refractory_dwell: bool = False):
        """Run one local-rule organism tick without building an autograd graph.

        This primitive mutates subsystem state in place and is not an atomic
        transaction by itself. Public read-only evaluation wraps it in the
        organism runtime transaction; the public `tick` wrapper adds the
        fail-stop latch, and `atomic_tick` provides the all-or-nothing
        single-tick form.
        """
        self.cfg.validate_controls()
        from ..scco.fresh_replay import current_fresh_replay
        fresh_scope = current_fresh_replay(core)
        from .token_balance import current_training_scope
        training_scope = current_training_scope(core, physical_tick=True)
        if training_scope is not None:
            training_scope.admit_tick()
            if training_scope.physiology is not None:
                capture_refractory_dwell = True
        from .recall_probe import current_probe
        recall_probe = current_probe(core)
        if recall_probe is not None:
            recall_probe.admit_tick()
            capture_refractory_dwell = True
        self._validate_spatial_contract_cached(core)
        if (not isinstance(x, torch.Tensor) or x.layout != torch.strided
                or x.is_complex()):
            raise ValueError("Sensory input must be a dense real tensor")
        x = x.detach().float().flatten()
        if x.numel() != self.n_input or not bool(torch.isfinite(x).all()):
            raise ValueError("Sensory input must be a finite vector of the configured width")
        if route_lock_ids is not None:
            route_lock_ids = validate_route_lock_ids(route_lock_ids, int(core.moe_cortex.n_columns))
        metabolic_mode = getattr(core, "scco_metabolic_mode", "off")
        if metabolic_mode != "off":
            from ..scco.metabolic import MODES
            if metabolic_mode not in MODES:
                raise ValueError("unknown metabolic mode")
        # Sample and validate the previous physical H2S field before any
        # physiology or control writes. Default-off introduces no reduction.
        h2s_occupancy = self._volume_h2s_preflight(core)
        # Previous physical measurements are an admission input, not a
        # post-mutation exception. Do not silently truncate or forge a source
        # clock and never publish new action context for malformed evidence.
        chem = core.chemistry
        old_phase = chem.phase
        applied_load_source_tick = getattr(self, "previous_load_tick", None)
        if (type(applied_load_source_tick) is not int or applied_load_source_tick < 0
                or type(chem.tick) is not int or applied_load_source_tick > chem.tick):
            raise ValueError("previous metabolic evidence has invalid source tick; use explicit restore migration")
        def measurement(value, name):
            if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                    or value.is_complex() or value.dtype == torch.bool
                    or tuple(value.shape) != (self.n_zones,)):
                raise ValueError(f"previous metabolic {name} has invalid geometry")
            result = value.detach().to(device="cpu", dtype=torch.float64, copy=True)
            if not bool(torch.isfinite(result).all()) or bool((result < 0).any()):
                raise ValueError(f"previous metabolic {name} must be finite and nonnegative")
            return result
        applied_load = measurement(self.previous_load, "load")
        applied_ca_by_zone = measurement(self.previous_ca_by_zone, "calcium")
        for name in ("previous_ca", "previous_error", "previous_attention"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0):
                raise ValueError(f"previous metabolic {name} must be finite and nonnegative")
        # Compatibility for callers which still set the legacy scalar directly.
        if not bool(applied_ca_by_zone.any()) and self.previous_ca > 0.0:
            applied_ca_by_zone.fill_(float(self.previous_ca))
        # Corticostriatal context is the current sensory state. Candidate
        # evidence remains an explicit upstream input until the seven action
        # indices have a verified mapping to internal proposals; its request
        # lifetime ends at commitment or an uncommitted bounded-selection exit.
        # Everything above this line is validation/planning: a failure there
        # is state-neutral and must not latch the fail-stop contract.
        self._tick_mutating = True
        self.action_context = x.detach().clone()
        self._begin_meta_replay_priority_tick()
        bundle = chem.advance(applied_load, ca_mean=self.previous_ca,
                              ca_by_zone=applied_ca_by_zone,
                              novelty=self.previous_error, attention=self.previous_attention,
                              stress=self.previous_error, drive=min(1.0, float(x.norm())))
        # The physiology update can change phase before this tick reaches the
        # cortex. Do not apply a dwell lock selected in the previous awake
        # tick to the transition tick itself.
        if (_auto_route_lock_phase is not None
                and chem.phase != _auto_route_lock_phase):
            route_lock_ids = None
        raw_plasticity_gate = float(bundle["f_mod"])
        bundle = self.modulator_bundle(core, bundle)
        if chem.phase != old_phase:
            self.phase_events.append({"time_ms": chem.time_ms, "from": old_phase, "to": chem.phase})
            self.phase_events = self.phase_events[-32:]
            callback = getattr(core, "external_sleep_phase_fn", None)
            if callback is not None:
                callback(old_phase, chem.phase)
        if chem.phase == "nrem":
            nrem_callback = getattr(core, "external_sleep_phase_fn", None)
            if nrem_callback is not None:
                nrem_callback("nrem", "nrem")
        plastic = bool(self.learning_enabled and core.learning_enabled and self.training_active
                       and bundle["f_mod"] > 0)
        replay_item = None
        qualified_replay = getattr(self.cfg, "replay_qualification_enabled", False)
        balanced_replay = self.cfg.replay_balanced_enabled
        resilient_replay = self.cfg.replay_resilience_enabled
        homeostatic_replay = self.cfg.replay_homeostasis_enabled
        replay_permitted = True
        if metabolic_mode in ("phase", "calcium", "calcium_costly") and chem.phase == "nrem":
            from ..scco.metabolic import replay_allowed
            release = chem.zone_atp / (1 + (chem.zone_ado / .35)**2)
            effective = torch.as_tensor(
                chem.last_inputs["effective_load"], dtype=chem.zone_load.dtype)
            replay_permitted = replay_allowed(metabolic_mode, chem.phase, float(release.min()), float(effective.max()))
        if chem.phase != "awake":
            x = torch.zeros_like(x)
            if (chem.phase == "nrem" and replay_permitted and self.replay and self.learning_enabled and core.learning_enabled
                    and chem.time_ms - self.last_replay_ms >= self.cfg.replay_interval_ms):
                index = None
                for candidate in self.replay:
                    priority = candidate.get("priority") if isinstance(candidate, dict) else None
                    if (isinstance(priority, bool) or not isinstance(priority, (int, float))
                            or not math.isfinite(priority) or priority < 0):
                        raise ValueError("replay priority must be finite and nonnegative")
                if qualified_replay:
                    scan_due = chem.time_ms - getattr(self, "last_replay_scan_ms", 0.0) >= self.cfg.replay_interval_ms
                    if scan_due and fresh_scope is not None:
                        scan_due = fresh_scope.admit(chem)
                    if scan_due and homeostatic_replay:
                        from ..scco.replay_homeostasis import plan_scan
                        # Post-advance physical measurements, paired by zone.
                        # Neither an energy/cadence hold nor an empty addressed
                        # queue consumes scan time, retry cooldown or quota.
                        elapsed = chem.time_ms - max(self.last_replay_ms, getattr(self, "last_replay_scan_ms", 0.0))
                        plan = plan_scan(
                            self.replay, self.cfg.replay_capacity,
                            chem.zone_atp.detach().cpu().tolist(),
                            chem.zone_ado.detach().cpu().tolist(),
                            float(chem.cfg.theta_energy), self.cfg.replay_interval_ms, elapsed)
                        scan_due = plan.permitted
                        homeostasis_report = getattr(self, "_replay_homeostasis", None)
                        if homeostasis_report is None:
                            homeostasis_report = self._replay_homeostasis = {"checks": 0, "reasons": {}}
                        homeostasis_report["checks"] += 1
                        reasons = homeostasis_report["reasons"]
                        reasons[plan.reason] = reasons.get(plan.reason, 0) + 1
                        homeostasis_report["last"] = {**asdict(plan), "tick": int(chem.tick)}
                        sleep_report = getattr(self, "sleep_report", None)
                        if isinstance(sleep_report, dict):
                            hr = sleep_report.setdefault("cortical_replay_homeostasis", {"checks": 0, "reasons": {}})
                            hr["checks"] += 1
                            hr["reasons"][plan.reason] = hr["reasons"].get(plan.reason, 0) + 1
                            hr["last"] = dict(homeostasis_report["last"])
                    if scan_due:
                        from ..scco.replay_qualification import select_capture
                        if balanced_replay:
                            from ..scco.replay_balance import nrem_bout_marker
                            from ..scco.replay_qualification import select_balanced_capture
                            marker = nrem_bout_marker(chem.phase_events)
                            if (not hasattr(self, "_balanced_replay_event_counts")
                                    or getattr(self, "_balanced_replay_bout", None) != marker):
                                self._balanced_replay_bout = marker
                                self._balanced_replay_event_counts = {}
                                if resilient_replay or hasattr(self, "_replay_retry_deferred_event"):
                                    self._replay_retry_deferred_event = None
                            if resilient_replay:
                                from ..scco.replay_qualification import select_resilient_capture
                                deferred = getattr(self, "_replay_retry_deferred_event", None)
                                index, scan = select_resilient_capture(
                                    core.moe_cortex.columns, self.replay, self.cfg.replay_transfer,
                                    self._balanced_replay_event_counts, deferred)
                                # Consume at the next actual scan, not elapsed
                                # time or a blocked metabolic/learning tick.
                                self._replay_retry_deferred_event = None
                            else:
                                index, scan = select_balanced_capture(
                                    core.moe_cortex.columns, self.replay, self.cfg.replay_transfer,
                                    self._balanced_replay_event_counts)
                        elif fresh_scope is not None:
                            index, scan = fresh_scope.select(core.moe_cortex.columns, self.replay,
                                self.cfg.replay_transfer, int(chem.tick))
                        else:
                            index, scan = select_capture(core.moe_cortex.columns, self.replay, self.cfg.replay_transfer)
                        self.last_replay_scan_ms = chem.time_ms
                        sleep_report = getattr(self, "sleep_report", None)
                        if isinstance(sleep_report, dict):
                            report = sleep_report.setdefault("cortical_replay_qualification", {"scans": 0, "empty_scans": 0})
                            report["scans"] += 1
                            report["empty_scans"] += int(index is None)
                            for key, value in scan.items():
                                report[key] = report.get(key, 0) + value
                else:
                    index = max(range(len(self.replay)), key=lambda i: self.replay[i]["priority"])
                if index is not None:
                    replay_item = self.replay[index]
                    self._admit_selected_replay(core, replay_item)
                    x = replay_item["cue"].clone()
                    self.replay.pop(index)
                    self.last_replay_ms = chem.time_ms

        chemistry_enabled = bool(getattr(core, "chemistry_actuation_enabled", True))
        if not chemistry_enabled:
            # VolumeTransmission state remains owned by the organism, but its
            # already-distributed fields are actuator inputs. Clear them before
            # the cortical forward so ON→OFF ablations cannot replay stale NO
            # or 2-AG commands into learning or recurrent resource state.
            for column in core.moe_cortex.columns:
                column._no_ltp_field = None
                column._vol_eject = None
        action_modulators = {key: bundle[key] for key in ("da", "ach", "ado", "ox", "ht", "awake")}
        self.action_result = self.actions.step(
            self.action_context, self.action_evidence, modulators=action_modulators,
            uncertainty=1.0 - self.confidence, dt_ms=1.0,
            learn=plastic)
        if self.action_result.get("new_commit", False):
            # Evidence proposes one decision. Once the gate has frozen its
            # ticket, it must not be replayed if that ticket later expires.
            self.action_evidence.zero_()
        gate = self.trn.step(
            self.l6_feedback.abs().clamp(0, 1), self.ast_priority,
            vigilance=bundle["ach"] + bundle["ne"],
            sensory_drive=x.abs(),
        )
        self.fo.gate = gate
        relay = self.fo.step(x.unsqueeze(0), ach=bundle["ach"], ne=bundle["ne"])[0]
        higher = self.ho.step(self.l5_feedback.unsqueeze(0),
                              bg_release=float(self.action_result["bg_release"]))[0]
        relay = relay + self.cfg.higher_order_gain * higher
        if self.cfg.criticality_control_enabled:
            relay = relay * self.criticality_gain
        self._update_limbic(bundle, relay, plastic, modulate_chemistry=chemistry_enabled)
        hippocampal_plastic = plastic if hippocampal_learning_override is None else bool(
            hippocampal_learning_override and self.learning_enabled
            and core.learning_enabled and bundle["f_mod"] > 0)
        role_probe = (recall_probe if recall_probe is not None and
                      recall_probe.capture_role_addressing and self.hippo is not None else None)
        if role_probe is not None:
            blocks = self.hippo.theta_gate_blocks
            recalls = self.hippo.theta_recalls
        self._update_hippocampus(bundle, relay, hippocampal_plastic, concepts=concepts,
                                 token_event=token_event,
                                 modulate_chemistry=chemistry_enabled)
        if role_probe is not None:
            h = self._last_hippo
            role_probe.hippo_rows.append({
                "tick": role_probe.executed_ticks, "theta": dict(h.theta),
                "gate_blocked": self.hippo.theta_gate_blocks > blocks,
                "retrieval_consumed": self.hippo.theta_recalls > recalls,
                "direct_ids": list(h.recalled_episode_ids),
                "direct_scores": [float(x) for x in h.recall_scores],
                "token_event": bool(token_event),
            })
        broadcast = resample(self.broadcast, self.n_neurons) * self.cfg.broadcast_gain
        self.last_relay_norm = float(relay.norm())
        self.last_broadcast_norm = float(broadcast.norm())
        zone_ado = chem.zone_ado if chemistry_enabled else torch.zeros_like(chem.zone_ado)
        mean_atp = float(chem.zone_atp.mean())
        if mean_atp > chem.cfg.theta_energy:
            zone_f_mod = torch.where(
                chem.zone_atp > chem.cfg.theta_energy,
                float(bundle["f_mod"]) * chem.zone_atp / mean_atp,
                torch.zeros_like(chem.zone_atp))
        else:
            zone_f_mod = torch.zeros_like(chem.zone_atp)
        zone_learning_enabled = (
            chem.zone_atp > chem.cfg.theta_energy if plastic
            else torch.zeros_like(chem.zone_atp, dtype=torch.bool))
        ctx = {**bundle, "zone_atp": chem.zone_atp, "zone_ado": zone_ado,
               "zone_load": chem.zone_load,
               "zone_f_mod": zone_f_mod,
               "zone_learning_enabled": zone_learning_enabled,
               # Receptor reference is metadata for baseline-centered NE gain
               # in the mesh, not an additional global chemical actuator.
               "ne_baseline": float(chem.physiology_cfg.ne_baseline),
               # Runtime-only fan control for matched chemistry ablations; it
               # introduces no checkpoint field or extra model state.
               "mesh_ne_surprise_gain_enabled": bool(
                   getattr(core, "mesh_ne_surprise_gain_enabled", True)),
               "mesh_phasic_da_enabled": bool(getattr(core, "mesh_phasic_da_enabled", True)),
               "column_alpha2a_enabled": bool(
                   getattr(core, "column_alpha2a_enabled", True)),
               "is_sleep_tick": chem.phase != "awake", "learning_enabled": plastic}
        if chemistry_enabled:
            ctx.update(self._update_extended_chemistry(
                bundle, x, ne_baseline=float(chem.physiology_cfg.ne_baseline)))
            ctx.update(self._volume_h2s_context(h2s_occupancy))
        if recall_probe is not None:
            recall_probe.apply(ctx, chem.phase, chem.tick)
        # Wave54 is an explicitly scoped training-only receptor intervention.
        # Read the same last committed measurements the native controller uses;
        # never mutate the chemical pools or predicted token distribution.
        if training_scope is not None and training_scope.physiology is not None:
            training_scope.physiology.apply(
                ctx, phase=chem.phase, tick=int(chem.tick), source_tick=applied_load_source_tick,
                calcium=float(self.previous_ca), spike_count=float(self._last_spike_total),
                cell_count=int(self.n_zones*self.n_neurons), atp_min=float(chem.zone_atp.min()),
                ado_max=float(chem.zone_ado.max()), energy_threshold=float(chem.cfg.theta_energy),
                plastic=plastic, chemistry_enabled=chemistry_enabled)
        # I-11 opt-in sleep receptor regulation; chemistry still receives the
        # unmodified measured currents, spikes and calcium on the next tick.
        if metabolic_mode != "off":
            from ..scco.metabolic import sleep_gains, phase_rate_scale, calcium_policy
            effective = torch.as_tensor(
                chem.last_inputs["effective_load"], dtype=chem.zone_load.dtype)
            # One transfer per measured vector rather than 3 host reads
            # per zone. The fields may have heterogeneous devices/dtypes.
            atp_values = chem.zone_atp.detach().cpu().tolist()
            ado_values = chem.zone_ado.detach().cpu().tolist()
            effective_values = effective.detach().cpu().tolist()
            ctx["scco_sleep_gains"] = tuple(sleep_gains(
                metabolic_mode, chem.phase, float(atp_values[i]),
                float(ado_values[i]), float(effective_values[i]),
                replay=replay_item is not None) for i in range(self.n_zones))
            if metabolic_mode in ("phase", "calcium", "calcium_costly"):
                ctx["scco_rate_scale"] = phase_rate_scale(metabolic_mode, chem.phase, replay=replay_item is not None)
            if metabolic_mode in ("calcium", "calcium_costly"):
                ctx["scco_ca_scale"], ctx["scco_ca_cost"] = calcium_policy(
                    metabolic_mode, chem.phase, replay=replay_item is not None)
        routing_bias = resample(self.ast_priority, self.n_zones) - 0.5
        # `learn=plastic`, а не `learn=False`: иначе вычисленный выше
        # `ctx["learning_enabled"]` остаётся мёртвым, и правило обучения
        # Bio-RWKV (w_v/w_k) вместе с блочно-разрежённой STDP не включаются
        # даже при открытом гейте пластичности.
        out = core.moe_cortex.step(relay, learn=plastic, organism_context=ctx,
                                   broadcast=broadcast, routing_bias=routing_bias,
                                   route_lock_ids=route_lock_ids,
                                   capture_mesh_eligibility=plastic,
                                   capture_refractory_dwell=capture_refractory_dwell)
        if not out.active_expert_ids:
            raise RuntimeError("MoE router returned no active expert for an organism tick")
        load, counts = self._observe_cortical_load(core, out)
        if training_scope is not None and training_scope.physiology is not None:
            training_scope.physiology.record_outcome(core, out, load)
        l6 = []
        for cid in out.active_expert_ids:
            column = core.moe_cortex.columns[cid]
            l6.append(resample(column._last_s[0, column.layer_slices["L6"]], self.n_input))
        self.previous_error = min(1.0, max(0.0, out.mean_apical_fep_error + out.mean_somatic_fep_error))
        self.previous_attention = float(out.gating_weights.max())
        self.l6_feedback = 0.95 * self.l6_feedback + 0.05 * torch.stack(l6).mean(0)
        self.l5_feedback = out.combined_l5_drive.detach().mean(0).clone()
        pfc_feedback = self._active_pfc_deep_activity(core, out)
        self.pfc_feedback = (pfc_feedback.detach().clone() if pfc_feedback is not None
                             else torch.zeros_like(self.pfc_feedback))
        if chemistry_enabled:
            self._distribute_volume_fields(core, out)
        intero_state_age_ms = self._update_interoception(
            core, out, plastic, pfc_feedback=pfc_feedback)
        son = core.son_column
        gw = son.gw.compete([
            compress_population_for_workspace(self.l5_feedback, self.n_input), x],
            ne=bundle["ne"])
        self.broadcast = (gw.broadcast.detach().clone() if gw.ignition > 0.5
                          else torch.zeros_like(self.broadcast))
        meta = son.meta_head.step(self.broadcast, gw.content, self.previous_error, learn=plastic)
        self._stage_meta_replay_priority(meta)
        self.confidence = meta.confidence
        # The cortical expert IDs have no verified bijection to AST's five
        # functional sectors. Do not invent a class with ``expert_id % 5``;
        # AST keeps observing and routing, but supervised focus learning waits
        # for an explicit subsystem-event target.
        ast = son.ast.step(self.previous_error, self.previous_error, float(bundle["ox"]),
                           self.previous_attention, actual_focus=None, learn=plastic)
        if ast.report["attention_state"]["supervision_available"]:
            ast_route_gain = ast.gain
        else:
            # Existing w_pred may have been trained with the invalid expert-ID
            # modulo labels. Keep its prediction in telemetry, but hold TRN at
            # the configured search-light floor until sector targets are real.
            ast_route_gain = torch.full_like(ast.gain, float(son.ast.cfg.alpha_ast))
        self.ast_priority = resample_sector_gain(ast_route_gain, self.n_input).clamp(0, 1)
        son.organism_reflection = {"gw": gw, "meta": meta, "ast": ast.report}
        if replay_item is not None:
            capture_factor = (fresh_scope.capture_factor(core.moe_cortex.columns, replay_item, self.cfg.replay_transfer)
                              if fresh_scope is not None and fresh_scope.mass_cap is not None
                              else self.cfg.replay_transfer)
            tagged_stats = {"matching_synapses": 0,
                            "requested_transfer_l1": 0.0,
                            "applied_transfer_l1": 0.0}
            capture_audit = {}
            for item in replay_item["columns"]:
                syn = core.moe_cortex.columns[item["id"]].w_ff
                if getattr(self.cfg, "replay_audit_enabled", False):
                    from ..scco.tagged_audit import audited_capture
                    if qualified_replay:
                        from ..scco.replay_qualification import qualified_capture
                        result, audit = audited_capture(syn, item["pre"], capture_factor,
                            capture_fn=fresh_scope.capture_function(replay_item) if fresh_scope is not None and fresh_scope.wave58 else qualified_capture)
                    else:
                        result, audit = audited_capture(syn, item["pre"], capture_factor)
                    for key, value in audit.items():
                        capture_audit[key] = (max(capture_audit.get(key, 0), value)
                                              if key == "sum_error_max" else capture_audit.get(key, 0) + value)
                elif qualified_replay:
                    from ..scco.replay_qualification import qualified_capture
                    result = qualified_capture(syn, item["pre"], capture_factor)
                else:
                    result = syn.consolidate_tagged(
                        item["pre"], factor=capture_factor,
                        return_stats=True)
                for key in tagged_stats:
                    tagged_stats[key] += result[key]
            if fresh_scope is not None:
                fresh_scope.captured(replay_item, tagged_stats, capture_audit, int(chem.tick))
            if balanced_replay:
                from ..scco.replay_balance import event_identity
                event = event_identity(replay_item)
                if event is None:
                    raise RuntimeError("balanced replay lost its admitted event")
                positive = tagged_stats["applied_transfer_l1"] > 0
                if positive:
                    event_captures = self._balanced_replay_event_counts
                    event_captures[event] = event_captures.get(event, 0) + 1
                else:
                    # Activity during the tick can invalidate the preview.
                    # Retain this record and its original priority/position.
                    self.replay.insert(index, replay_item)
                    if resilient_replay:
                        self._replay_retry_deferred_event = event
                balance_report = getattr(self, "sleep_report", None)
                if isinstance(balance_report, dict):
                    balance_report = balance_report.setdefault("cortical_replay_balance", {
                        "positive_captures": 0, "zero_transfer_requeued": 0,
                        "event_counts": {},
                    })
                    if positive:
                        balance_report["positive_captures"] += 1
                        totals = balance_report["event_counts"]
                        totals[event] = totals.get(event, 0) + 1
                    else:
                        balance_report["zero_transfer_requeued"] += 1
                        if resilient_replay:
                            balance_report["retry_cooldowns_scheduled"] = (
                                balance_report.get("retry_cooldowns_scheduled", 0) + 1)
            self.replay_events += 1
            self.replay_synapses += int(tagged_stats["matching_synapses"])
            sleep_report = getattr(self, "sleep_report", None)
            if isinstance(sleep_report, dict):
                report = sleep_report.setdefault("cortical_tagged_replay", {
                    "events": 0, "matching_synapses": 0,
                    "requested_transfer_l1": 0.0,
                    "applied_transfer_l1": 0.0,
                })
                report["events"] += 1
                from ..cognition.language.event_address import report_replay
                report_replay(report, replay_item.get("learning_receipt"), transfer=tagged_stats)
                for key in ("matching_synapses", "requested_transfer_l1",
                            "applied_transfer_l1"):
                    report[key] += tagged_stats[key]
                if capture_audit:
                    audit_report = sleep_report.setdefault("cortical_tagged_replay_audit", {"events": 0})
                    audit_report["events"] += 1
                    for key, value in capture_audit.items():
                        audit_report[key] = (max(audit_report.get(key, 0), value)
                                             if key == "sum_error_max" else audit_report.get(key, 0) + value)
        self._measure_criticality()
        if int(chem.tick) % self.cfg.homeostasis_interval_ms == 0:
            if not self.cfg.criticality_control_enabled:
                self.homeostatic_status = {
                    "connected": False, "reason": "disabled", "report": {},
                }
            elif self.criticality["available"]:
                report = self.homeostatic.regulate(
                    core.moe_cortex, sigma=float(self.criticality["estimate"]),
                    dt_ms=float(self.cfg.homeostasis_interval_ms),
                    # Inference temporarily closes training_active even when
                    # global learning flags remain open for a future train
                    # phase. Shared long-term weights must follow the local
                    # plasticity permission, not only organism capability.
                    allow_weight_updates=bool(
                        core.learning_enabled and self.learning_enabled
                        and self.training_active),
                    # Interoception is the sole met_gain actuator when enabled;
                    # SOC continues its other criticality regulation paths.
                    allow_met_gain_updates=self.intero is None)
                self.homeostatic_status = {
                    "connected": True, "reason": "measured", "report": dict(report),
                    "met_gain_owner": ("homeostatic_controller" if self.intero is None
                                       else "interoception"),
                }
            else:
                self.homeostatic_status = {
                    "connected": False,
                    "reason": self.criticality["reason"],
                    "report": {},
                }
            self._update_criticality_gain()
        self.homeostatic_status["met_gain_owner"] = (
            "homeostatic_controller" if self.intero is None else "interoception")
        # Preserve the three distinct temporal meanings. The raw value was
        # measured after physiology.advance(), `bundle["f_mod"]` admitted the
        # cortical work already completed, and these snapshots describe the
        # permission available to a writer that starts after this tick.
        post_tick_bundle = self.modulator_bundle(core)
        post_tick_global_plasticity_gate = float(post_tick_bundle["raw_f_mod"])
        post_tick_effective_plasticity_gate = float(post_tick_bundle["f_mod"])
        if self.collect_telemetry:
            self.last_tick = {"time_ms": chem.time_ms, "tick": chem.tick, "phase": chem.phase,
                              "load": load, "spikes": sum(counts), "plasticity_gate": bundle["f_mod"],
                              "load_applied": applied_load.tolist(),
                              "effective_load_applied": list(chem.last_inputs["effective_load"]),
                              "calcium_load_signal_applied_by_zone": list(
                                  chem.last_inputs["calcium_load_signal_by_zone"]),
                              "load_applied_source_tick": applied_load_source_tick,
                              "load_applied_at_tick": int(chem.tick),
                              "load_observed": list(load),
                              "calcium_observed_by_zone": self.previous_ca_by_zone.tolist(),
                              "zone_f_mod": zone_f_mod.tolist(),
                              "zone_learning_enabled": zone_learning_enabled.tolist(),
                              "load_observed_at_tick": int(chem.tick),
                              "intero_state_age_ms_by_zone": intero_state_age_ms,
                              "raw_plasticity_gate": raw_plasticity_gate,
                              "applied_plasticity_gate": float(bundle["f_mod"]),
                              "post_tick_global_plasticity_gate": post_tick_global_plasticity_gate,
                              "post_tick_effective_plasticity_gate": post_tick_effective_plasticity_gate,
                              "plasticity_gate_temporal_contract": {
                                  "raw": "after_physiology_advance_before_local_actuators",
                                  "applied": "admitted_current_cortical_tick",
                                  "post_tick": "after_feedback_interoception_and_homeostasis",
                              },
                              "chemistry_actuation_enabled": chemistry_enabled,
                              "da_tonic": float(bundle["da"]),
                              "da_phasic": float(bundle["da_phasic"]),
                              "atp_mean": float(chem.zone_atp.mean()),
                              "relay_norm": self.last_relay_norm, "broadcast_norm": self.last_broadcast_norm,
                              "gw_ignition": gw.ignition, "confidence": self.confidence,
                              # Энергия GW честно считается, но наружу НЕ отдавалась —
                              # ещё один «призрак»: значение было, а потребителя не было.
                              "gw_energy": float(gw.energy),
                              "meta_replay_priority": self._last_meta_replay_priority_output,
                              "meta_replay_priority_for_credit": self._meta_replay_priority_for_credit,
                              "replay": replay_item is not None, "action": dict(self.action_result)}
        else:
            # Keep the one field consumed by the sleep-to-SWS provenance path.
            self.last_tick = {"tick": int(chem.tick)}
        out.spike_count_window = torch.tensor(
            [counts], device=out.combined_spikes.device, dtype=out.combined_spikes.dtype)
        return out

    def modulator_bundle(self, core, bundle: Optional[dict] = None) -> dict:
        """Return current actuators or a state-neutral chemistry ablation.

        The ablation preserves measured ATP and actual sleep/awake gating, while
        holding transmitter axes at physiological reference values. It is used
        for causal controls, not as a production default.
        """
        if bundle is not None:
            # Supplied raw receipts must describe the current physical scalar
            # owner. Sleep requests and rewards can change it at the same
            # tick. Do not recompute tensor-derived gates on this hot seam:
            # the native producer is the immediately preceding advance().
            chem = core.chemistry
            chem._validate_live_scalar_state()
            scalar_state = {name: float(getattr(chem.s, name)) for name in (
                "ach", "ne", "da", "da_phasic", "ht", "ox", "ado",
                "cort", "ecb", "no", "lactate")}
            scalar_state.update(tick=int(chem.tick), phase=chem.phase,
                                awake=chem.is_awake, time_ms=chem.time_ms)
            if (not isinstance(bundle, dict)
                    or any(k not in bundle or type(bundle[k]) is not type(v)
                           or bundle[k] != v
                           or (type(v) is float and v == 0.0
                               and math.copysign(1.0, bundle[k]) != math.copysign(1.0, v))
                           for k, v in scalar_state.items())):
                raise ValueError("stale or inconsistent live chemical bundle")
        current = dict(core.chemistry.bundle() if bundle is None else bundle)
        current["raw_f_mod"] = float(current.get("f_mod", 0.0))
        current["chemistry_actuation_enabled"] = bool(
            getattr(core, "chemistry_actuation_enabled", True))
        if bool(getattr(core, "chemistry_actuation_enabled", True)):
            return current

        chem = core.chemistry
        p, c = chem.physiology_cfg, chem.cfg
        # Explicit bundle callers must not bypass ATP admission in the
        # chemistry-off control. Only transmitter actuation is ablated.
        energy = float(chem._validated_fraction_pool("zone_atp").mean())
        awake = bool(chem.is_awake and chem.phase == "awake")
        plasticity_open = bool(awake and energy > c.theta_energy
                               and chem.process_s < c.sleep_threshold)
        nominal_chemical_gate = c.alpha_da * p.da_tonic_target + c.beta_ne * p.ne_baseline
        current.update({
            "da": float(p.da_tonic_target), "da_phasic": 0.0,
            "ne": float(p.ne_baseline), "ach": float(p.ach_baseline),
            "ht": float(p.ht_target), "ox": float(p.ox_baseline),
            "cort": float(p.cort_baseline), "ecb": 0.0,
            "ado": 0.0, "no": 0.0, "p_release": 1.0,
            # Retain measured energy and natural sleep gates while removing
            # DA/NE/ECB/cortisol-dependent variability from the learning rate.
            "f_mod": nominal_chemical_gate * energy if plasticity_open else 0.0,
            "chemistry_actuation_enabled": False,
        })
        return current

    def _measure_criticality(self):
        """σ̂ — ИЗМЕРЕНИЕ, единственный источник: `core/criticality.py`.

        До 13.11 здесь была собственная инлайн-регрессия по автокорреляции —
        дубль измерения (и он клампил σ̂ к «~1», то есть «σ̂≈1» было
        свойством формулы, а не измерением). Теперь единственный владелец
        σ̂ — `CriticalityMonitor`; регулятор (`HomeostaticController`)
        сравнивает измеренное значение с ЯВНОЙ ЦЕЛЬЮ.
        """
        from ..core.criticality import CriticalityMonitor
        target = float(self.cfg.criticality_target)
        if not math.isfinite(target) or not 0.0 < target <= 1.5:
            raise ValueError("criticality_target must lie in (0, 1.5]")
        window_size = int(self.cfg.criticality_window)
        monitor = getattr(self, "_criticality_monitor", None)
        if monitor is None:
            # Older restored state may have kept only the controller's owner.
            # Recover its history rather than creating a second independent σ̂.
            candidate = getattr(self.homeostatic, "monitor", None)
            monitor = (candidate if isinstance(candidate, CriticalityMonitor)
                       else CriticalityMonitor(target_sigma=target, window_size=window_size))
            self._criticality_monitor = monitor
        if self.homeostatic.monitor is not monitor:
            self.homeostatic.monitor = monitor
        # All three consumers must see the same explicitly configured target;
        # changing a target does not manufacture a new measured sigma_hat.
        monitor.target = target
        self.homeostatic.cfg.target_sigma = target
        # Legacy snapshots or a replaced zonal history can carry an old
        # maxlen while the global window and owner marker remain unchanged.
        window_key = (id(monitor), window_size,
                      getattr(getattr(monitor, "activity", None), "maxlen", None))
        if (self._criticality_window_cache != window_key
                or any(history.maxlen != window_size for history in monitor.zone_activity.values())):
            monitor.configure_window(window_size)
            self._criticality_window_cache = (
                id(monitor), window_size,
                getattr(getattr(monitor, "activity", None), "maxlen", None))
        self._criticality_monitor.push(torch.tensor([float(self._last_spike_total)]),
                                       torch.tensor([float(self._prev_spike_total)]))
        est = self._criticality_monitor.sigma_hat
        ready = bool(self._criticality_monitor.sigma_hat_ready)
        self.criticality = {
            "available": ready,
            "estimate": float(est) if ready else None,
            "reason": "measured" if ready else "insufficient_window",
            "sigma_target": float(self.cfg.criticality_target),
            "sigma_error": (float(est - self.cfg.criticality_target)
                            if ready else None),
        }
        return self.criticality

    def _update_criticality_gain(self):
        # Организменный гомеостаз таламического гейна от измеренного σ̂.
        # Комплементарен колоночному HomeostaticController: тот правит пороги/веса
        # внутри колонки, этот — силу таламического релея на входе коры.
        # σ̂ < target → кора недокритична → гейн растёт (усиливаем реле);
        # σ̂ > target → перекритична → гейн падает. При выключенном флаге гейн ≡ 1;
        # в текущем IntegrationConfig управление включено.
        if not self.cfg.criticality_control_enabled:
            return
        est = self.criticality.get("estimate")
        if not self.criticality.get("available") or est is None:
            return
        c = self.cfg
        est = float(est)
        if (not all(math.isfinite(v) for v in (est, self.criticality_gain,
                c.criticality_gain_rate, c.criticality_target,
                c.criticality_gain_min, c.criticality_gain_max))
                or c.criticality_gain_rate < 0 or not 0 < c.criticality_target <= 1.5
                or not 0 < c.criticality_gain_min <= 1 <= c.criticality_gain_max
                or self.criticality_gain <= 0):
            raise ValueError("invalid criticality gain evidence or bounds")
        exponent = c.criticality_gain_rate * (c.criticality_target - est)
        if exponent > math.log(c.criticality_gain_max):
            g_target = c.criticality_gain_max
        elif exponent < math.log(c.criticality_gain_min):
            g_target = c.criticality_gain_min
        else:
            g_target = math.exp(exponent)
        g_target = max(c.criticality_gain_min, min(c.criticality_gain_max, g_target))
        self.criticality_gain = max(c.criticality_gain_min, min(c.criticality_gain_max,
                                    0.9 * self.criticality_gain + 0.1 * g_target))
        self.criticality["controller_enabled"] = True
        self.criticality["gain"] = self.criticality_gain

    def _observe_cortical_load(self, core, out):
        cfg = self.cfg
        if (not math.isfinite(cfg.baseline_load) or not 0 <= cfg.baseline_load <= 1
                or any(not math.isfinite(v) or v <= 0 for v in
                       (cfg.spike_reference_per_ms, cfg.current_reference))):
            raise ValueError("invalid cortical load calibration")
        active_ids = tuple(out.active_expert_ids)
        if (any(type(cid) is not int or not 0 <= cid < self.n_zones for cid in active_ids)
                or len(set(active_ids)) != len(active_ids)):
            raise ValueError("invalid cortical load zone identities")
        load = [self.cfg.baseline_load] * self.n_zones
        counts = [0.0] * self.n_zones
        calcium_by_zone = [0.0] * self.n_zones
        for cid in active_ids:
            col = core.moe_cortex.columns[cid]
            if col._last_s.device.type == "cpu":
                # Direct scalar reads avoid a temporary stack on the CPU path.
                spike_count = float(col._last_s.sum())
                i_ff = float(col.pyr.last_i_ff.abs().mean())
                i_fb = float(col.pyr.last_i_fb.abs().mean())
                i_inh = float(col.pyr.last_i_inh.abs().mean())
                noise_mean = float(col.pyr.noise.abs().mean())
                spike_mean = float(col._last_s.float().mean())
                calcium_mean = float(col.pyr.ca.mean())
            else:
                # Read all device-side observations together. Converting each
                # scalar to Python separately synchronizes once per value on CUDA.
                observations = torch.stack((
                    col._last_s.sum().float(),
                    col.pyr.last_i_ff.abs().mean(),
                    col.pyr.last_i_fb.abs().mean(),
                    col.pyr.last_i_inh.abs().mean(),
                    col.pyr.noise.abs().mean(),
                    col._last_s.float().mean(),
                    col.pyr.ca.mean(),
                )).detach().cpu().tolist()
                (spike_count, i_ff, i_fb, i_inh, noise_mean,
                 spike_mean, calcium_mean) = map(float, observations)
            if any(not math.isfinite(v) or v < 0 for v in
                   (spike_count, i_ff, i_fb, i_inh, noise_mean, spike_mean, calcium_mean)):
                raise ValueError("cortical load observations must be finite and nonnegative")
            counts[cid] = spike_count
            current = i_ff + i_fb + i_inh + 1.5 + noise_mean
            load[cid] += (spike_mean / self.cfg.spike_reference_per_ms
                          + current / self.cfg.current_reference)
            # Extra pump work is not free: charge actual removed trace units.
            pump_cost = float(col._mod_ctx.get("scco_ca_cost", 0.0))
            removed = float(getattr(col.pyr, "last_scco_ca_removed", 0.0))
            if any(not math.isfinite(v) or v < 0 for v in (pump_cost, removed)):
                raise ValueError("invalid cortical calcium-pump work")
            load[cid] += pump_cost * removed
            calcium_by_zone[cid] = max(0.0, calcium_mean)
        if not all(math.isfinite(v) for v in (*load, *counts, *calcium_by_zone)):
            raise ValueError("cortical load accumulation overflow")
        spike_total = sum(counts)
        active_ca = [calcium_by_zone[cid] for cid in active_ids]
        ca_total = sum(active_ca)
        if not math.isfinite(spike_total) or not math.isfinite(ca_total):
            raise ValueError("cortical physical total overflow")
        tick_id = int(core.chemistry.tick)
        self.previous_load = torch.tensor(load, dtype=torch.float64)
        self.previous_ca_by_zone = torch.tensor(calcium_by_zone, dtype=torch.float64)
        self.previous_ca = ca_total / max(1, len(active_ca))
        self.previous_load_tick = tick_id
        self._prev_spike_total = self._last_spike_total
        self._last_spike_total = spike_total
        # Report the stored observation, including its representational dtype,
        # so the value shown as "observed" is exactly what the next tick applies.
        return self.previous_load.tolist(), counts

    def _update_extended_chemistry(self, bundle, x, *, ne_baseline: float):
        # Pool из 37 агентов обновляется по измеренным сигналам прошлого такта,
        # когда включён volume_chemistry_enabled (текущий default=True).
        # Эффекторы попадают в organism_context → col._mod_ctx, где их уже читает
        # живая колонка (column.py: nmda_gain/histamine/vth_shift/gaba_tonic/
        # rate_ceiling/ahp_block/bdnf). При выключенном флаге xchem=None и ctx не меняется.
        if (self.xchem is None
                or not bool(getattr(self.cfg, "volume_chemistry_enabled", True))):
            return {}
        activity = self._last_spike_total / (self.n_neurons * self.n_zones)
        stress = self.previous_error
        arousal = min(1.0, 0.5 * float(bundle["ne"]) + 0.5 * float(bundle["ach"]))
        drive = min(1.0, float(x.norm()))
        damage = max(0.0, self.previous_error - 0.30)
        self.xchem.update(spikes=activity, stress=stress, arousal=arousal,
                          social=drive, threat=stress, damage=damage)
        da_profile = self.xchem.d1_d2_profile(float(bundle["da"]))
        ne_profile = self.xchem.ne_receptor_profile(float(bundle["ne"]),
                                                    surprise=stress)
        ne_reference = self.xchem.ne_receptor_profile(float(ne_baseline), surprise=0.0)
        return {"histamine": self.xchem.l.histamine,
                "nmda_gain": self.xchem.nmda_gain(),
                "d1_nmda_boost": da_profile["d1_nmda_boost"],
                "d2_flexibility": da_profile["d2_flexibility"],
                "alpha2a_tonus": ne_profile["alpha2a_tonus"],
                "alpha2a_reference_tonus": ne_reference["alpha2a_tonus"],
                "network_reset": ne_profile["network_reset"],
                "snr_boost": self.xchem.snr_boost(),
                "disinhibition": self.xchem.disinhibition(),
                "vth_shift": self.xchem.vth_shift(),
                "gaba_tonic": self.xchem.gaba_tonic(),
                "ahp_block": self.xchem.ahp_block(),
                "rate_ceiling": self.xchem.rate_ceiling(),
                "bdnf": self.xchem.l.bdnf,
                "theta_ltp_shift": self.xchem.theta_ltp_shift(),
                "p_release": float(bundle["p_release"]) * self.xchem.p_release_scale()}

    def _volume_h2s_preflight(self, core):
        enabled = getattr(self.cfg, "volume_h2s_nmda_enabled", False)
        if type(enabled) is not bool:
            raise ValueError("volume_h2s_nmda_enabled must be a bool")
        if (not enabled or not bool(getattr(core, "chemistry_actuation_enabled", True))
                or not bool(getattr(self.cfg, "volume_chemistry_enabled", True))
                or self.volume is None or self.xchem is None):
            return None
        for name in ("d_serine", "glycine", "zn", "dhea"):
            level = getattr(self.xchem.l, name)
            if (type(level) not in (int, float) or
                    not math.isfinite(level) or not 0.0 <= level <= 2.0):
                raise ValueError(f"invalid H2S coagonist level {name}")
        return self.volume.cortical_h2s_occupancies(self.n_zones, self.n_neurons)

    def _volume_h2s_context(self, occupancy):
        """Apply validated t-1 H2S through the current global coagonist pool.

        The bounded +0.2 model units are an experimental hypothesis, not a
        biological fit. No global pool writes.
        """
        if occupancy is None:
            return {}
        dser = self.xchem.l.d_serine
        if not math.isfinite(dser) or not 0.0 <= dser <= 2.0:
            raise ValueError("invalid post-update D-serine")
        gains = tuple(self.xchem.nmda_gain(d_serine_override=min(2.0, dser + 0.2 * v))
                      for v in occupancy)
        return {"zone_h2s_occupancy": occupancy, "zone_nmda_gain": gains}

    def _distribute_volume_fields(self, core, out):
        # Opt-in (М-4): объёмная передача NO/2-AG/H2S. Источники — ТОЛЬКО активные
        # колонки (неактивные не шагают в moe_cortex.step, их Ca/spikes устарели).
        # Поле гетеро-LTP раздаётся колонкам в _no_ltp_field, который читает
        # column.py при learn. При выключенной volume chemistry поля не создаются.
        volume_enabled = bool(getattr(self.cfg, "volume_chemistry_enabled", True))
        if self.volume is None or not volume_enabled:
            # Config can be changed on a live organism. Never leave a field
            # already copied into a column as an orphaned actuator after OFF.
            for column in core.moe_cortex.columns:
                if hasattr(column, "_no_ltp_field"):
                    column._no_ltp_field = None
                if hasattr(column, "_vol_eject"):
                    column._vol_eject = None
            return
        n_pc = self.n_neurons
        first_column = core.moe_cortex.columns[0]
        ca_all = torch.zeros(
            1, self.n_zones * n_pc, device=first_column.pyr.ca.device,
            dtype=first_column.pyr.ca.dtype)
        sp_all = torch.zeros(
            1, self.n_zones * n_pc, device=first_column._last_s.device,
            dtype=first_column._last_s.dtype)
        for cid in out.active_expert_ids:
            col = core.moe_cortex.columns[cid]
            off = cid * n_pc
            ca_all[:, off:off + n_pc] = col.pyr.ca.detach()
            sp_all[:, off:off + n_pc] = col._last_s.detach()
        self.volume.step(ca_all, sp_all)
        # Reuse the already adopted Wave30 whole-field normalization, now
        # through a single layout-validated helper. NO remains independently
        # owned and ejection remains a view of the committed field.
        fields = self.volume.cortical_actuator_fields(self.n_zones, n_pc)
        for col, (no_ltp, eject) in zip(core.moe_cortex.columns, fields):
            col._no_ltp_field = no_ltp
            col._vol_eject = eject

    def _volume_telemetry(self, core=None):
        if not bool(getattr(self.cfg, "volume_chemistry_enabled", True)):
            if self.xchem is None and self.volume is None:
                # Preserve the compact report for organisms born with the
                # pathway disabled; distinguish only a runtime shutoff that
                # leaves the owned reservoir in place.
                return {"enabled": False}
            return {"enabled": False, "reason": "disabled_by_config",
                    "volume_state_retained": self.volume is not None}
        if self.xchem is None:
            return {"enabled": False}
        if self.volume is None:
            return {"enabled": False, "reason": "volume_transmission_missing",
                    "extended_chemistry_enabled": True}
        h2s_enabled = (bool(getattr(self.cfg, "volume_h2s_nmda_enabled", False))
                       and bool(getattr(core, "chemistry_actuation_enabled", True)))
        h2s_consumer = {"connected": h2s_enabled,
                        "reason": "experimental local NMDA coupling enabled" if h2s_enabled
                                  else ("local H2S coupling disabled or chemistry ablated"
                                        if getattr(self.cfg, "volume_h2s_nmda_enabled", False)
                                        else "VolumeTransmission.h2s has no live cortical consumer")}
        if h2s_enabled:
            h2s_consumer["path"] = ("previous VolumeTransmission.h2s -> zonal occupancy -> "
                                    "effective D-serine -> existing NMDA gain -> apical current")
            if core is not None:
                contexts = [getattr(col, "_mod_ctx", {}) for col in core.moe_cortex.columns]
                applied = all(ctx.get("clock_tick") == core.chemistry.tick
                              and "h2s_receptor_occupancy" in ctx for ctx in contexts)
                h2s_consumer["applied_context_available"] = applied
                if applied:
                    h2s_consumer["applied_occupancy_by_zone"] = [ctx["h2s_receptor_occupancy"] for ctx in contexts]
                    h2s_consumer["applied_nmda_gain_by_zone"] = [ctx["nmda_gain"] for ctx in contexts]
        return {"enabled": True, "nmda_gain": self.xchem.nmda_gain(),
                "p_release_scale": self.xchem.p_release_scale(),
                "agents": asdict(self.xchem.l),
                "no_mean": float(self.volume.no.mean()),
                "h2s_mean": float(self.volume.h2s.mean()),
                "ecb_mean": float(self.volume.ecb_field.mean()),
                "field_consumers": {
                    "volume_no_ltp": {
                        "connected": True,
                        "coordinate_axis": "postsynaptic_neuron",
                        "path": "VolumeTransmission.zone_fields.no_ltp -> "
                                "column._no_ltp_field -> GenesisSynapse.learn",
                    },
                    "volume_ecb": {
                        "connected": True,
                        "path": "VolumeTransmission.last_eject -> column._vol_eject "
                                "-> recurrent synapse resource u_syn",
                        "limitation": "does not directly scale presynaptic release",
                    },
                    "volume_h2s": h2s_consumer,
                }}

    def _active_pfc_deep_activity(self, core, out):
        """Return current lower-third spikes from active, explicitly named PFC zones.

        ``l5_idx`` is the legacy deep-output span (L5+L6) and matches the
        existing PFC consumer width. Other expert families are never pooled
        into this signal. None means no PFC expert contributed this tick.
        """
        signals = []
        columns = core.moe_cortex.columns
        for cid in out.active_expert_ids:
            column = columns[int(cid)]
            if not str(getattr(column, "name", "")).endswith("_PFC"):
                continue
            spikes = getattr(column, "_last_s", None)
            indices = getattr(column, "l5_idx", None)
            if (not isinstance(spikes, torch.Tensor) or spikes.ndim != 2
                    or not isinstance(indices, torch.Tensor) or indices.ndim != 1):
                raise ValueError(f"PFC column {cid} is missing its deep spike population")
            indices = indices.to(device=spikes.device, dtype=torch.long)
            if (indices.numel() != self.ho.n_in
                    or bool((indices < 0).any())
                    or bool((indices >= spikes.shape[1]).any())):
                raise ValueError(f"PFC column {cid} deep population does not match the HO/PFC width")
            signals.append(spikes.detach().float().mean(0).index_select(0, indices))
        return torch.stack(signals).mean(0) if signals else None

    @staticmethod
    def _spatial_tensor_stamp(value, *, include_version: bool = False):
        """Return a synchronization-free stamp for a tensor contract owner."""
        if not isinstance(value, torch.Tensor):
            return (type(value).__qualname__, id(value))
        version = None
        if include_version:
            try:
                version = int(value._version)
            except RuntimeError:
                # Some inference tensors do not expose a version counter. In
                # that case the caller disables caching for this signature.
                return None
        return (id(value), tuple(value.shape), value.dtype, str(value.device), version)

    @staticmethod
    def _spatial_slices_stamp(value):
        if not isinstance(value, dict):
            return None
        stamp = []
        for name, span in value.items():
            if not isinstance(span, slice):
                return None
            stamp.append((str(name), span.start, span.stop, span.step))
        return tuple(sorted(stamp))

    def _spatial_contract_signature(self, core):
        """Cheaply fingerprint fields read by validate_spatial_contract().

        Tensor target values use their in-place version counter, so ordinary
        target rewrites invalidate the cache without scanning target arrays or
        synchronizing the device. Dynamic weight/eligibility values are not
        part of this geometry contract; their identity and shape are enough.
        """
        cortex = getattr(core, "moe_cortex", None)
        columns = getattr(cortex, "columns", None)
        if not isinstance(columns, list) or not columns:
            return None
        mesh = getattr(cortex, "synaptic_mesh", None)
        chemistry = getattr(core, "chemistry", None)

        def int_stamp(value):
            # Truncation/equality must not make a malformed restored geometry
            # indistinguishable from an already cached integer dimension.
            return ("int", value) if type(value) is int else ("invalid", type(value).__name__, id(value))

        column_stamps = []
        for column in columns:
            pyr = getattr(column, "pyr", None)
            lfp = getattr(column, "lfp", None)
            try:
                gradient = float(column.zcfg.g)
            except (AttributeError, TypeError, ValueError, OverflowError, RuntimeError):
                gradient = None
            l5_stamp = self._spatial_tensor_stamp(
                getattr(column, "l5_idx", None), include_version=True)
            if l5_stamp is None:
                return None
            column_stamps.append((
                id(column), getattr(column, "name", None),
                int_stamp(getattr(pyr, "n", None)), gradient,
                self._spatial_slices_stamp(getattr(column, "layer_slices", None)),
                l5_stamp, id(lfp), int_stamp(getattr(lfp, "n", None)),
                self._spatial_slices_stamp(getattr(lfp, "slices", None)),
                self._spatial_tensor_stamp(getattr(column, "ff_layer_gain", None)),
                self._spatial_tensor_stamp(getattr(column, "fb_layer_gain", None)),
            ))
        target_stamps = (
            self._spatial_tensor_stamp(getattr(mesh, "zone_targets", None), include_version=True),
            self._spatial_tensor_stamp(getattr(mesh, "zone_connection_weights", None)),
            self._spatial_tensor_stamp(getattr(mesh, "eligibility", None)),
            self._spatial_tensor_stamp(getattr(mesh, "recurrent_targets", None), include_version=True),
            self._spatial_tensor_stamp(getattr(mesh, "recurrent_connection_weights", None)),
            self._spatial_tensor_stamp(getattr(mesh, "recurrent_eligibility", None)),
        )
        if any(stamp is None for stamp in target_stamps):
            return None
        chemistry_stamps = tuple(
            self._spatial_tensor_stamp(getattr(chemistry, name, None))
            for name in ("zone_atp", "zone_ado", "zone_load"))
        return (
            id(core), id(cortex), id(columns), int_stamp(getattr(cortex, "n_columns", -1)),
            int_stamp(getattr(cortex, "neurons_per_column", -1)),
            int_stamp(getattr(cortex, "n_in", -1)),
            int_stamp(self.n_zones), int_stamp(self.n_neurons), int_stamp(self.n_input),
            id(mesh), int_stamp(getattr(mesh, "n_zones", -1)),
            int_stamp(getattr(mesh, "n_population", -1)),
            int_stamp(getattr(mesh, "connections_per_source", -1)),
            id(chemistry), chemistry_stamps, target_stamps, tuple(column_stamps),
            self._spatial_tensor_stamp(getattr(self, "pfc_feedback", None)),
            int_stamp(getattr(getattr(self, "ho", None), "n_in", -1)),
        )

    def invalidate_spatial_contract(self) -> None:
        """Invalidate the derived validation cache after explicit geometry edits."""
        self.__dict__.pop("_spatial_contract_cache", None)

    def _validate_spatial_contract_cached(self, core) -> Dict[str, object]:
        signature = self._spatial_contract_signature(core)
        if signature is None:
            return self.validate_spatial_contract(core)
        cached = self._spatial_contract_cache
        if cached is not None and cached[0] == signature:
            return dict(cached[1])
        result = self.validate_spatial_contract(core)
        # Keep the stamped owners alive until the next validation so Python
        # cannot recycle an id for a replacement tensor/topology in between
        # calls. This only retains references to objects already owned by the
        # live organism; the cache is replaced on the next structural change.
        cortex = getattr(core, "moe_cortex", None)
        columns = getattr(cortex, "columns", ()) or ()
        mesh = getattr(cortex, "synaptic_mesh", None)
        chemistry = getattr(core, "chemistry", None)
        owner_refs = (
            cortex, getattr(cortex, "columns", None), mesh, chemistry,
            tuple(columns),
            tuple(getattr(chemistry, name, None)
                  for name in ("zone_atp", "zone_ado", "zone_load")),
            tuple(getattr(mesh, name, None)
                  for name in ("zone_targets", "zone_connection_weights", "eligibility",
                               "recurrent_targets", "recurrent_connection_weights",
                               "recurrent_eligibility")),
            tuple(tuple(getattr(column, name, None) for name in
                        ("l5_idx", "ff_layer_gain", "fb_layer_gain", "lfp"))
                  for column in columns),
            getattr(self, "pfc_feedback", None),
        )
        self._spatial_contract_cache = (signature, dict(result), owner_refs)
        return dict(result)

    def validate_spatial_contract(self, core) -> Dict[str, object]:
        """Read-only pre-forward validation of live spatial owners and projections."""
        cortex = getattr(core, "moe_cortex", None)
        columns = getattr(cortex, "columns", None)
        if not isinstance(columns, list) or not columns:
            raise ValueError("spatial contract: MoE columns are missing")
        n_zones = len(columns)
        def dimension(owner, field):
            value = getattr(owner, field, None)
            if type(value) is not int or value < 1:
                raise ValueError(f"spatial contract: {field} must be a positive integer")
            return value
        n_population = dimension(cortex, "neurons_per_column")
        if (dimension(cortex, "n_columns") != n_zones
                or dimension(self, "n_zones") != n_zones
                or dimension(cortex, "n_in") != dimension(self, "n_input")
                or n_population != dimension(self, "n_neurons")):
            raise ValueError("spatial contract: MoE, IntegratedOrganism and population dimensions disagree")
        mesh = getattr(cortex, "synaptic_mesh", None)
        if (mesh is None or dimension(mesh, "n_zones") != n_zones
                or dimension(mesh, "n_population") != n_population):
            raise ValueError("spatial contract: synaptic mesh source/population dimensions disagree with MoE")
        fanout = dimension(mesh, "connections_per_source")
        if fanout > n_population:
            raise ValueError("spatial contract: mesh fanout exceeds population")
        chemistry = getattr(core, "chemistry", None)
        for field_name in ("zone_atp", "zone_ado", "zone_load"):
            value = getattr(chemistry, field_name, None)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != (n_zones,):
                raise ValueError(f"spatial contract: chemistry.{field_name} must have shape ({n_zones},)")
        targets = getattr(mesh, "zone_targets", None)
        weights = getattr(mesh, "zone_connection_weights", None)
        eligibility = getattr(mesh, "eligibility", None)
        target_shape = (n_zones, n_population, fanout)
        if (not isinstance(targets, torch.Tensor) or targets.dtype != torch.long
                or tuple(targets.shape) != target_shape
                or not isinstance(weights, torch.Tensor) or not weights.is_floating_point()
                or tuple(weights.shape) != target_shape
                or not isinstance(eligibility, torch.Tensor) or not eligibility.is_floating_point()
                or tuple(eligibility.shape) != target_shape):
            raise ValueError("spatial contract: mesh zonal targets, weights and eligibility are not aligned")
        if bool((targets < 0).any()) or bool((targets >= n_population).any()):
            raise ValueError("spatial contract: mesh contains out-of-range population targets")
        recurrent_targets = getattr(mesh, "recurrent_targets", None)
        recurrent_weights = getattr(mesh, "recurrent_connection_weights", None)
        recurrent_eligibility = getattr(mesh, "recurrent_eligibility", None)
        recurrent_shape = (n_population, fanout)
        if (not isinstance(recurrent_targets, torch.Tensor) or recurrent_targets.dtype != torch.long
                or tuple(recurrent_targets.shape) != recurrent_shape
                or not isinstance(recurrent_weights, torch.Tensor) or not recurrent_weights.is_floating_point()
                or tuple(recurrent_weights.shape) != recurrent_shape
                or not isinstance(recurrent_eligibility, torch.Tensor) or not recurrent_eligibility.is_floating_point()
                or tuple(recurrent_eligibility.shape) != recurrent_shape
                or bool((recurrent_targets < 0).any())
                or bool((recurrent_targets >= n_population).any())):
            raise ValueError("spatial contract: recurrent mesh targets, weights and eligibility are not aligned")
        from ..cortex.column import barbas_layer_slices
        from ..cortex.moe_cortex import EXPERT_COLUMN_SPECS
        for index, column in enumerate(columns):
            if dimension(getattr(column, "pyr", None), "n") != n_population:
                raise ValueError(f"spatial contract: column {index} pyramid population has a different width")
            expected_name = EXPERT_COLUMN_SPECS[index % len(EXPERT_COLUMN_SPECS)][0]
            if str(getattr(column, "name", "")) != expected_name:
                raise ValueError(f"spatial contract: column {index} identity does not match the configured expert order")
            layer_slices = getattr(column, "layer_slices", None)
            l5_idx = getattr(column, "l5_idx", None)
            if not isinstance(layer_slices, dict) or not isinstance(l5_idx, torch.Tensor):
                raise ValueError(f"spatial contract: column {index} lacks laminar coordinates")
            # The actual deep population is the constructor's contiguous
            # lower-third span. Interior duplicates can retain all shapes and
            # first-index checks while silently redirecting deep output.
            expected_idx = torch.arange(2 * n_population // 3, n_population,
                                        device=l5_idx.device, dtype=torch.long)
            if l5_idx.ndim != 1 or l5_idx.dtype != torch.long or not torch.equal(l5_idx, expected_idx):
                raise ValueError(f"spatial contract: column {index} has invalid deep population indices")
            gradient = float(column.zcfg.g)
            if not math.isfinite(gradient):
                raise ValueError(f"spatial contract: column {index} gradient must be finite")
            expected_layers = barbas_layer_slices(n_population, gradient, l5_idx)
            if layer_slices != expected_layers:
                raise ValueError(f"spatial contract: column {index} laminar slices disagree with its gradient/output span")
            lfp = getattr(column, "lfp", None)
            if (lfp is None or dimension(lfp, "n") != n_population
                    or getattr(lfp, "slices", None) != layer_slices):
                raise ValueError(f"spatial contract: column {index} LFP geometry disagrees with laminar slices")
            for gain_name in ("ff_layer_gain", "fb_layer_gain"):
                gain = getattr(column, gain_name, None)
                if not isinstance(gain, torch.Tensor) or tuple(gain.shape) != (1, n_population):
                    raise ValueError(f"spatial contract: column {index} {gain_name} has an invalid shape")
        if (not isinstance(self.pfc_feedback, torch.Tensor)
                or tuple(self.pfc_feedback.shape) != (dimension(self.ho, "n_in"),)):
            raise ValueError("spatial contract: retained PFC feedback width does not match its consumer")
        return {"status": "valid", "zones": n_zones,
                "neurons_per_zone": n_population, "mesh_targets": "in_range",
                "laminar_geometry": "consistent"}

    def _update_limbic(self, bundle, relay, plastic, modulate_chemistry: bool = True):
        # Opt-in (М-8): BLA/CeA валентность → фазический DA (3-й фактор пластичности).
        # Измерено: da_phasic причинен и знаковый в v20 (synapse.py:502, external clock):
        # da 0→1.06e-5, +1→1.92e-5, -0.5→6.3e-6 dW. Arousal→NE НЕ оживлён: в свежем
        # v20-режиме ne инвариантен на реле (тоническое насыщение) и нейроне (stochastic
        # off) — мёртвый провод по AGENTS.md §7, не добавляется.
        if self.limbic is None:
            return
        fe = float(self.previous_error)
        if self._limbic_fe_ema is None:
            self._limbic_fe_ema = fe
            intrinsic_rpe = 0.0
        else:
            prev = self._limbic_fe_ema
            # Positive progress is allowed a wider range than negative surprise
            # so useful learning can reinforce DA without unbounded reward.
            intrinsic_rpe = max(-0.5, min(0.8, (prev - fe) * 5.0))
            self._limbic_fe_ema = 0.70 * prev + 0.30 * fe
        # relay/FE/PFC credit describe the preceding cortical event: this BLA
        # call runs before the current MoE tick. Current relay still drives
        # present emotional activity, while plastic association uses the
        # preceding relay stored by LimbicSystem.xt_prev.
        prior_relay = self.limbic.xt_prev
        out = self.limbic.step(relay, self.pfc_feedback, free_energy=fe,
                               intrinsic_rpe=intrinsic_rpe,
                               atp_mean=float(bundle["atp_mean"] if "atp_mean" in bundle
                                              else bundle["lactate"]), ext_reward=0.0,
                               learn=bool(plastic and prior_relay is not None),
                               learning_context=prior_relay)
        self._last_limbic = out
        if modulate_chemistry:
            bundle["da_phasic"] = (float(bundle["da_phasic"])
                                   + self.cfg.limbic_da_valence_gain * out.valence)

    def _update_hippocampus(self, bundle, relay, plastic,
                            concepts: Optional[List[str]] = None,
                            token_event: bool = False,
                            modulate_chemistry: bool = True):
        # Opt-in (§8.1): merged dual-system гиппокамп. EC-вход — текущий
        # таламо-корковый relay (восприятие); CA1-компаратор сравнивает его с
        # реконструкцией из памяти → новизна. Причинный актуатор: novelty DA
        # (VTA burst) → da_phasic (3-й фактор пластичности, synapse.py:502,
        # измерен причинным в М-8). NE-burst НЕ проводится в ne: в свежем v20
        # ne инвариантен (тоническое насыщение реле + stochastic off нейрона) —
        # мёртвый провод по AGENTS.md §7, тот же отрицательный результат, что в
        # лимбике (М-8). При dual_hippocampus_enabled=False hippo=None; текущий default=True.
        if self.hippo is None:
            return
        # DualHippocampus owns CPU state and its encoder is CPU-resident. The
        # cortical relay may be CUDA-resident after Flat.to(); cross the device
        # boundary explicitly once here rather than moving the memory owner.
        hippo_relay = (relay.detach().to(device="cpu")
                       if isinstance(relay, torch.Tensor) else relay)
        out = self.hippo.tick(
            hippo_relay, ach=float(bundle["ach"]), adenosine=float(bundle["ado"]),
            learn=plastic, valence=0.0, salience_boost=0.0,
            concepts=concepts, entropy=None, token_event=token_event)
        self._last_hippo = out
        if modulate_chemistry:
            bundle["da_phasic"] = (float(bundle["da_phasic"])
                                   + self.cfg.hippo_novelty_da_gain * out.hippo.vta_da_burst)

    def _update_interoception(self, core, out, plastic, pfc_feedback=None):
        # Opt-in (М-8): виртуальная интероцепция Insula–ACC (без физической арены и
        # слогового декодирования). Читает висцеральное состояние колонк (v_s/energy/
        # ca/rate) и регулирует два причинных актуатора (измерено на живой коре):
        #   allostatic_drive → met_gain (метаболический тормоз, neuron.py:180, v_s);
        #   allostatic_drive → process_s (давление сна, physiology.py:179, f_mod).
        # met_gain — recoverable EMA к 1+scale*drive. При включённой
        # интероцепции она является единственным владельцем этого актуатора;
        # SOC остаётся активным на остальных путях, но не пишет met_gain.
        # EMA возвращается к 1 при drive→0 и не превращается в Genesis-ratchet.
        if self.intero is None:
            return {}
        active = set(out.active_expert_ids)
        zone_states = {}
        state_age_ms_by_zone = {}
        calcium_half_saturation = float(
            getattr(getattr(core.chemistry, "physiology_cfg", None),
                    "calcium_half_saturation", 0.5))
        for cid, col in enumerate(core.moe_cortex.columns):
            p = col.pyr
            if cid in active:
                state_v_s, state_ca = p.v_s, p.ca
                rate_tensor = col._last_s.float().mean()
                state_age_ms_by_zone[f"z{cid}"] = 0.0
            else:
                last_active = getattr(core.moe_cortex, "column_last_active_tick", None)
                now_tick = int(getattr(core.moe_cortex, "global_clock_tick", 0))
                last_tick = int(last_active[cid]) if last_active is not None else now_tick
                elapsed_ticks = max(0, now_tick - last_tick)
                dt_ms = elapsed_ticks * float(p.cfg.dt)
                col_mod_ctx = getattr(col, "_mod_ctx", None)
                col_clearance_scale = (float(col_mod_ctx.get("scco_ca_scale", 1.0))
                                       if isinstance(col_mod_ctx, dict) else 1.0)
                projected = p.project_idle_state(
                    dt_ms, calcium_clearance_scale=col_clearance_scale)
                state_v_s, state_ca = projected["v_s"], projected["ca"]
                rate_tensor = p.v_s.new_zeros(())
                state_age_ms_by_zone[f"z{cid}"] = dt_ms
            # Keep the Python aggregation below while retrieving the device
            # reductions together, avoiding one host synchronization per
            # feature when a column is placed on CUDA.
            if state_v_s.device.type == "cpu":
                v_s_mean = float(state_v_s.mean())
                calcium = float(state_ca.mean())
                energy_mean = float(p.energy.mean())
                rate = float(rate_tensor)
            else:
                v_s_mean, calcium, energy_mean, rate = map(float, torch.stack((
                    state_v_s.mean(), state_ca.mean(), p.energy.mean(), rate_tensor,
                )).detach().cpu().tolist())
            # Calcium is a slowly accumulating trace, unlike ATP/rate features.
            # Saturate it on the same configured half-response scale used by
            # physiology so sustained firing cannot dominate the interoceptive
            # projection merely by increasing the trace magnitude.
            calcium_signal = calcium / (calcium + calcium_half_saturation)
            zone_states[f"z{cid}"] = torch.tensor([
                v_s_mean / 100.0 + 0.5, energy_mean,
                calcium_signal, rate], device=state_v_s.device)
        io = self.intero.read(zone_states, pfc_spikes=pfc_feedback, learn=plastic)
        self._last_intero = io
        target = 1.0 + self.cfg.intero_met_gain_scale * io.allostatic_drive
        for col in core.moe_cortex.columns:
            mg = float(getattr(col.pyr, "met_gain", 1.0))
            col.pyr.met_gain = min(2.0, 0.95 * mg + 0.05 * target)
        chem = core.chemistry
        # Allostatic demand accumulates sleep pressure while the organism is
        # awake. During NREM/REM the physiology owner must be able to release
        # process S; adding the same demand here can pin it at 1.0 and prevent
        # `_recovered()` from ever allowing the sleep cycle to finish.
        if (io.allostatic_drive > self.cfg.intero_allostatic_threshold
                and chem.phase == "awake" and chem.is_awake):
            chem.process_s = min(1.0, chem.process_s
                                 + self.cfg.intero_sleep_gain * io.allostatic_drive)
        return state_age_ms_by_zone

    def _intero_telemetry(self):
        if self.intero is None:
            return {"enabled": False}
        io = self._last_intero
        if io is None:
            return {"enabled": True, "allostatic_drive": 0.0, "intero_error": 0.0,
                    "self_state": {}, "state_mean": 0.0}
        return {"enabled": True, "allostatic_drive": io.allostatic_drive,
                "intero_error": io.intero_error, "self_state": io.summary,
                "state_mean": float(io.state_vec.mean())}

    def _limbic_telemetry(self):
        if self.limbic is None:
            return {"enabled": False}
        out = self._last_limbic
        if out is None:
            return {"enabled": True}
        return {"enabled": True, "valence": out.valence, "arousal": out.arousal,
                "d_energy": out.d_energy, "d_safety": out.d_safety,
                "d_novelty": out.d_novelty, "appetitive": out.appetitive,
                "aversive": out.aversive}

    def _hippo_telemetry(self):
        if self.hippo is None:
            return {"enabled": False}
        rep = self.hippo.report()
        out = self._last_hippo
        base = {"enabled": True, "tick_n": rep["tick_n"], "n_ec": self.cfg.hippo_n_ec,
                "novelty_da_gain": self.cfg.hippo_novelty_da_gain,
                "theta_mode": rep["theta_mode"], "theta_cycle_steps": rep["theta_cycle_steps"],
                "episodes": rep["episodes"], "vsa_episodes": rep["vsa_episodes"],
                "vsa_capacity": rep["vsa_capacity"],
                "compositional_traces": rep["compositional_traces"]}
        if out is None:
            return {**base, "resonance": 0.0, "ec_similarity": 0.0,
                    "similarity_semantics": "max_cosine_similarity_over_stored_ec",
                    "decision": None}
        return {**base, "resonance": out.resonance,
                "ec_similarity": out.arbiter.ec_similarity,
                "similarity_semantics": out.arbiter.similarity_semantics,
                "mismatch": out.hippo.mismatch,
                "decision": out.arbiter.decision, "reason": out.arbiter.reason,
                "novelty_da": out.hippo.vta_da_burst, "novelty_ne": out.hippo.lc_ne_burst,
                "recalled_episode_ids": out.recalled_episode_ids,
                "concept_chain": out.concept_chain, "elapsed_time": out.elapsed_time}

    def record_credit(self, core, cue, cortical_out, loss, *,
                      concepts: Optional[List[str]] = None,
                      language_episode: Optional[Dict[str, object]] = None,
                      learning_receipt: Optional[Dict[str, object]] = None,
                      store_hippocampus: bool = False) -> bool:
        self._assert_tick_consistent("record_credit")
        if not self.learning_enabled or not core.learning_enabled or not core.chemistry.is_awake:
            return False
        resilient_admission = getattr(self.cfg, "replay_resilience_enabled", False)
        if type(resilient_admission) is not bool:
            raise ValueError("replay_resilience_enabled must be a bool")
        homeostatic_admission = getattr(self.cfg, "replay_homeostasis_enabled", False)
        if type(homeostatic_admission) is not bool:
            raise ValueError("replay_homeostasis_enabled must be a bool")
        allocation_admission = getattr(self.cfg, "replay_allocation_enabled", False)
        if type(allocation_admission) is not bool:
            raise ValueError("replay_allocation_enabled must be a bool")
        if resilient_admission or homeostatic_admission or allocation_admission:
            self.cfg.validate_controls()
        has_current_loss = loss is not None
        loss_value = None if loss is None else float(loss)
        if isinstance(loss, bool) or (loss_value is not None and
                (not math.isfinite(loss_value) or loss_value < 0.0)):
            raise ValueError("Current token loss must be finite and nonnegative")
        # A queued receipt is durable evidence, not a shallow reference to
        # the caller's mutable training report. Validate explicit native
        # score/target provenance before either replay or episodic writes.
        if learning_receipt is not None and not isinstance(learning_receipt, dict):
            raise ValueError("learning_receipt must be a mapping")
        receipt = deepcopy(learning_receipt) if learning_receipt is not None else {}
        if "loss_status" in receipt:
            status = receipt["loss_status"]
            recorded_loss = receipt.get("loss")
            position = receipt.get("target_position")
            target = receipt.get("target_token_id")
            prefix = receipt.get("prefix_ids")
            if (status not in ("scored", "eventless", "not_computed_by_scope", "not_updated")
                    or (status == "scored") != has_current_loss
                    or (has_current_loss and (isinstance(recorded_loss, bool)
                        or not isinstance(recorded_loss, (int, float))
                        or float(recorded_loss) != loss_value))
                    or (not has_current_loss and recorded_loss is not None)
                    or type(position) is not int or position < 0
                    or type(target) is not int or target < 0
                    or not isinstance(prefix, (tuple, list)) or len(prefix) != position
                    or any(type(t) is not int or t < 0 for t in prefix)):
                raise ValueError("learning_receipt contradicts current credit target or loss")
            if "event_position" in receipt:
                offset = receipt.get("window_offset")
                event_position = receipt["event_position"]
                event_id = receipt.get("event_id")
                if (type(offset) is not int or offset < 0 or type(event_position) is not int
                        or event_position != offset + position or not isinstance(event_id, str)
                        or not event_id.strip()):
                    raise ValueError("learning_receipt has inconsistent event locator")
        # A presentation can outlive the mutable column/hippocampal buffers.
        # record_credit below reads _last_x_ff, _last_s and _last_hippo; it is
        # not a historical-replay importer. A delayed native output must not
        # silently attach a previous token's loss to a newer physical tick.
        # Legacy fixture outputs without frames retain the compatibility path.
        frames = tuple(getattr(cortical_out, "zone_event_frames", ()))
        captured_afferents, captured_spikes = {}, {}
        stores_episode = (store_hippocampus and self.hippo is not None
                          and self._last_hippo is not None)
        stores_language_trace = stores_episode and language_episode is not None
        if frames and (has_current_loss or stores_episode):
            tick_ids = tuple(getattr(frame, "tick_id", None) for frame in frames)
            if (any(type(t) is not int or t < 0 for t in tick_ids)
                    or any(right != left + 1 for left, right in zip(tick_ids, tick_ids[1:]))
                    or tick_ids[-1] != getattr(core.moe_cortex, "global_clock_tick", None)):
                raise ValueError("replay credit requires a current contiguous physical presentation")
            captured_ids = set()
            for frame in frames:
                ids = tuple(frame.active_zone_ids)
                if (any(type(cid) is not int or not 0 <= cid < len(core.moe_cortex.columns)
                        for cid in ids) or len(set(ids)) != len(ids)):
                    raise ValueError("invalid replay physical zone identities")
                captured_ids.update(ids)
                if has_current_loss:
                    captured = getattr(frame, "zone_afferents", None)
                    if captured is not None and (
                            not isinstance(captured, torch.Tensor)
                            or captured.layout != torch.strided
                            or not captured.is_floating_point()
                            or captured.ndim != 3
                            or captured.shape[0] != len(core.moe_cortex.columns)):
                        raise ValueError("invalid captured physical afferent geometry")
                    # An earlier-only zone belongs to its own last exposure.
                    # Never fall back to an older captured row if its final
                    # active frame explicitly lacked optional capture.
                    for cid in ids:
                        captured_afferents[cid] = (
                            None if captured is None else captured[cid])
                if stores_language_trace:
                    spikes = getattr(frame, "spikes_by_zone", None)
                    if (not isinstance(spikes, torch.Tensor)
                            or spikes.layout != torch.strided
                            or not spikes.is_floating_point()
                            or spikes.ndim != 3
                            or spikes.shape[0] != len(core.moe_cortex.columns)):
                        raise ValueError("invalid captured physical spike geometry")
                    for cid in ids:
                        captured_spikes[cid] = spikes[cid]
            reported_ids = tuple(cortical_out.active_expert_ids)
            if (any(type(cid) is not int or not 0 <= cid < len(core.moe_cortex.columns)
                    for cid in reported_ids) or len(set(reported_ids)) != len(reported_ids)
                    or captured_ids != set(reported_ids)):
                raise ValueError("replay exposure does not match the physical presentation")
        replay_entry = None
        resilience_plan = None
        meta_priority = 0.0
        evidence, comparisons = [], []

        def same_bytes(a, b):
            return (a.detach().contiguous().view(torch.uint8)
                    == b.detach().contiguous().view(torch.uint8)).all()

        def compare_capture(current, observed, message, *, capture_cast=False):
            if (not isinstance(current, torch.Tensor)
                    or current.layout != torch.strided
                    or not current.is_floating_point()
                    or not isinstance(observed, torch.Tensor)
                    or observed.layout != torch.strided
                    or not observed.is_floating_point()
                    or observed.shape != current.shape
                    or observed.device != current.device
                    or (not capture_cast and observed.dtype != current.dtype)):
                raise ValueError(message)
            if observed is current:
                return
            # Frame copy_ may have changed dtype under AMP. Do not compare
            # a narrowed version of the live value: two different live
            # vectors can have the same low-precision representation.
            # Require a lossless observed round trip, and exact live bytes.
            converted = observed.detach().to(current.dtype)
            if observed.dtype != current.dtype:
                comparisons.append((same_bytes(converted.to(observed.dtype), observed), message))
            comparisons.append((same_bytes(current, converted), message))

        def validate_credit_evidence():
            pending = {}
            checks = [(torch.isfinite(tensor).all(), message) for tensor, message in evidence]
            checks.extend(comparisons)
            for valid, message in checks:
                if valid.device.type == "cpu":
                    if not bool(valid):
                        raise ValueError(message)
                else:
                    pending.setdefault(valid.device, []).append((valid, message))
            for group in pending.values():
                flags = torch.stack([f for f, _ in group]).detach().cpu().tolist()
                for ok, (_, message) in zip(flags, group):
                    if not ok:
                        raise ValueError(message)

        if has_current_loss:
            capacity = self.cfg.replay_capacity
            if type(capacity) is not int or capacity < 1:
                raise ValueError("replay_capacity must be positive")
            if (not isinstance(cue, torch.Tensor) or not cue.is_floating_point()
                    or cue.layout != torch.strided
                    or cue.ndim != 1 or cue.numel() != getattr(self, "n_input", cue.numel())):
                raise ValueError("replay cue must be a finite vector of the input width")
            confidence = float(self.confidence)
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("replay confidence must lie in [0, 1]")
            base_priority = float(loss_value) + 1.0 - confidence
            meta_priority = (self._meta_replay_priority_for_credit
                             if self.cfg.meta_replay_priority_enabled else 0.0)
            priority = base_priority + meta_priority
            if any(not math.isfinite(v) or v < 0 for v in (base_priority, meta_priority, priority)):
                raise ValueError("replay priorities must be finite and nonnegative")
            ids = tuple(cortical_out.active_expert_ids)
            columns = core.moe_cortex.columns
            if (any(type(cid) is not int or not 0 <= cid < len(columns) for cid in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("invalid replay cortical zone identities")
            pre_rows = []
            evidence.append((cue, "replay cue must be finite"))
            presented = getattr(cortical_out, "presented_input", None)
            if presented is not None or receipt.get("cue_source") == "mesh_presented_input":
                compare_capture(cue, presented, "replay cue disagrees with the presented input")
            for cid in ids:
                column = columns[cid]
                pre = column._last_x_ff
                width = getattr(getattr(column, "w_ff", None), "n_pre", None)
                if (not isinstance(pre, torch.Tensor) or pre.layout != torch.strided
                        or not pre.is_floating_point() or not pre.numel()
                        or (width is not None and pre.numel() != width)):
                    raise ValueError("replay cortical afferent must be finite and match its synaptic width")
                captured = captured_afferents.get(cid)
                if captured is not None:
                    compare_capture(pre, captured,
                                    "replay credit disagrees with captured physical afferent",
                                    capture_cast=True)
                evidence.append((pre, "replay cortical afferent must be finite"))
                pre_rows.append((cid, pre))
            pre_rows = [{"id": cid, "pre": pre.detach().clone().flatten()}
                        for cid, pre in pre_rows]
            replay_entry = {
                "cue": cue.detach().clone(), "priority": priority,
                "base_priority": base_priority, "meta_replay_priority": meta_priority,
                "learning_receipt": receipt, "columns": pre_rows,
            }
            if resilient_admission:
                # Prepare purely before any episodic storage. A failed
                # native presentation or store must not rewrite the queue.
                if allocation_admission:
                    from ..scco.replay_allocation import awake_epoch, plan_allocation
                    epoch = awake_epoch(core.chemistry.phase_events)
                    replay_entry["allocation_awake_epoch"] = epoch
                    resilience_plan = plan_allocation(self.replay, replay_entry, capacity, epoch)
                else:
                    from ..scco.replay_resilience import plan_admission
                    resilience_plan = plan_admission(self.replay, replay_entry, capacity)
        stored = False
        if stores_episode:
            h = self._last_hippo.hippo
            stored_language_episode = None
            episode_ec, episode_dg, episode_ca3 = h.ec, h.dg, h.ca3
            episode_context = None
            episode_da_tag = float(self._last_hippo.arbiter.novelty_da)
            if language_episode is not None:
                stored_language_episode = dict(language_episode)
                if learning_receipt is not None:
                    stored_language_episode["learning_receipt"] = receipt
                query_ca3 = stored_language_episode.get("query_ca3_prediction")
                if isinstance(query_ca3, torch.Tensor):
                    stored_language_episode["query_ca3_prediction"] = (
                        query_ca3.detach().float().clone())
                traces = {}
                for cid in cortical_out.active_expert_ids:
                    if not 0 <= int(cid) < len(core.moe_cortex.columns):
                        continue
                    spikes = getattr(core.moe_cortex.columns[int(cid)], "_last_s", None)
                    captured = captured_spikes.get(cid)
                    if captured is not None:
                        compare_capture(spikes, captured,
                                        "episode credit disagrees with captured physical spikes",
                                        capture_cast=True)
                    if not isinstance(spikes, torch.Tensor):
                        continue
                    post = spikes.detach().float()
                    if post.dim() > 1:
                        post = post.mean(dim=0)
                    traces[int(cid)] = post.flatten().clone()
                stored_language_episode["cortical_traces"] = traces
                address_state = stored_language_episode.get("hippocampal_address_state")
                if address_state is not None:
                    if not isinstance(address_state, dict):
                        raise ValueError("hippocampal_address_state must be a mapping")
                    address_tensors = {}
                    for field_name in ("ec", "dg", "ca3"):
                        value = address_state.get(field_name)
                        current = getattr(h, field_name)
                        if (not isinstance(value, torch.Tensor)
                                or tuple(value.shape) != tuple(current.shape)
                                or not bool(torch.isfinite(value).all())):
                            raise ValueError(
                                f"hippocampal_address_state.{field_name} must be finite "
                                "and match the live hippocampal width")
                        address_tensors[field_name] = value.detach().float().clone()
                    episode_ec = address_tensors["ec"]
                    episode_dg = address_tensors["dg"]
                    episode_ca3 = address_tensors["ca3"]
                    raw_context = address_state.get("context")
                    if raw_context is not None:
                        current_context = self.hippo.episodic._context_ema
                        if (not isinstance(raw_context, torch.Tensor)
                                or tuple(raw_context.shape) != tuple(current_context.shape)
                                or not bool(torch.isfinite(raw_context).all())):
                            raise ValueError(
                                "hippocampal_address_state.context must be finite "
                                "and match the live context width")
                        episode_context = raw_context.detach().float().clone()
                    episode_da_tag = float(stored_language_episode.get(
                        "query_da_tag", episode_da_tag))
            validate_credit_evidence()
            stored = bool(self.hippo.store_episode(
                episode_ec, episode_dg, episode_ca3,
                error=float(loss_value) if loss_value is not None else 0.0,
                uncertainty=1.0 - self.confidence,
                da_tag=episode_da_tag,
                concepts=concepts, language_payload=stored_language_episode,
                context=episode_context))
        else:
            validate_credit_evidence()
        # Invalid cues, addresses or downstream episodic admission exceptions
        # must not evict an existing replay entry or publish a local receipt.
        # A normal store rejection still admits the ordinary cortical credit.
        if replay_entry is not None:
            admitted = True
            if resilient_admission:
                kept, admission = resilience_plan
                pool = [*self.replay, replay_entry]
                self.replay[:] = [pool[i] for i in kept]
                self.replay_evictions += admission["evicted_existing"]
                admitted = admission["incoming_admitted"]
                totals = getattr(self, "_replay_resilience_admission", None)
                if totals is None:
                    totals = self._replay_resilience_admission = {
                        "attempts": 0, "admitted": 0, "rejected": 0,
                        "evicted_existing": 0, "evicted_legacy": 0,
                        "lost_preexisting_events": 0,
                    }
                totals["attempts"] += 1
                totals["admitted"] += int(admitted)
                totals["rejected"] += int(not admitted)
                for name in ("evicted_existing", "evicted_legacy", "lost_preexisting_events"):
                    totals[name] += admission[name]
                if allocation_admission:
                    a = admission["allocation"]
                    for counter, flag in (("allocation_reservations", "reservation_applied"),
                                          ("allocation_infeasible", "both_cohorts_infeasible")):
                        totals[counter] = totals.get(counter, 0) + int(a[flag])
                totals["last"] = admission
            else:
                excess = max(0, len(self.replay) - capacity + 1)
                if excess:
                    del self.replay[:excess]
                    self.replay_evictions += excess
                self.replay.append(replay_entry)
            self._last_meta_replay_priority_applied = meta_priority if admitted else 0.0
            if admitted and self.cfg.meta_replay_priority_enabled:
                self.meta_replay_priority_credit_count += 1
        else:
            self._last_meta_replay_priority_applied = 0.0
        return stored

    def training_reward(self, core, quality: float):
        self._assert_tick_consistent("training_reward")
        if isinstance(quality, bool):
            raise ValueError("training quality must be finite and nonnegative")
        quality = float(quality)
        baseline = float(self.reward_baseline)
        if not all(math.isfinite(v) and v >= 0 for v in (quality, baseline)):
            raise ValueError("training quality and baseline must be finite and nonnegative")
        rpe = quality - baseline
        updated_baseline = baseline + 0.05 * rpe
        if not math.isfinite(rpe) or not math.isfinite(updated_baseline):
            raise ValueError("training reward overflow")
        # Chemistry owns the physical DA/5HT receipt. Publish the local
        # baseline and count only after its admission succeeds.
        core.chemistry.reward(rpe)
        self.reward_baseline = updated_baseline
        self.reward_events += 1
        return rpe

    def settle(self, core, decision_id: int, reward: float, learn=True):
        self._assert_tick_consistent("settle")
        # Do not consume a decision or write contextual credit before its
        # physical reward owner accepts the RPE. The action gate prepares all
        # candidate writes before invoking this admission hook.
        if type(learn) is not bool:
            raise TypeError("learn must be a bool")
        if type(self.learning_enabled) is not bool or type(core.learning_enabled) is not bool:
            raise TypeError("learning_enabled must be a bool")
        result = self.actions.settle(decision_id, reward,
                                     learn=learn and self.learning_enabled and core.learning_enabled,
                                     _admit_rpe=core.chemistry.reward)
        if result["consumed"]:
            self.action_evidence.zero_()
        return result

    def telemetry(self, core):
        reflection = getattr(core.son_column, "organism_reflection", {})
        recent_meta = reflection.get("meta") if isinstance(reflection, dict) else None
        resilience = {}
        if self.cfg.replay_resilience_enabled:
            from ..scco.replay_resilience import queue_coverage
            resilience["replay_resilience"] = {
                "admission": deepcopy(getattr(self, "_replay_resilience_admission", {})),
                "queue_coverage": queue_coverage(self.replay),
                "retry_deferred_event": getattr(self, "_replay_retry_deferred_event", None),
            }
        if self.cfg.replay_homeostasis_enabled:
            resilience["replay_homeostasis"] = deepcopy(getattr(self, "_replay_homeostasis", {}))
        if self.cfg.replay_allocation_enabled:
            from ..scco.replay_allocation import awake_epoch, allocation_coverage
            resilience["replay_allocation"] = allocation_coverage(
                self.replay, awake_epoch(core.chemistry.phase_events))
        return {"config": {k: v for k, v in asdict(self.cfg).items()
                           if k not in ("volume_h2s_nmda_enabled", "replay_resilience_enabled",
                                        "replay_homeostasis_enabled", "replay_allocation_enabled") or v},
                **resilience,
                "physiology": core.chemistry.telemetry(),
                "last_tick": deepcopy(self.last_tick), "action": self.actions.telemetry(),
                "replay_pending": len(self.replay), "replay_events": self.replay_events,
                "replay_synapses": self.replay_synapses, "replay_evictions": self.replay_evictions,
                "meta_replay_priority": {
                    "enabled": self.cfg.meta_replay_priority_enabled,
                    "consumer": "IntegratedOrganism.record_credit",
                    "delay_ticks": 1,
                    "pending_for_next_tick": self._meta_replay_priority_pending,
                    "applied_to_credit": self._last_meta_replay_priority_applied,
                    "credit_count": self.meta_replay_priority_credit_count,
                },
                "meta_head": core.son_column.meta_head.telemetry(
                    recent=recent_meta,
                    replay_priority_connected=self.cfg.meta_replay_priority_enabled),
                "global_workspace": deepcopy(core.son_column.gw.telemetry),
                "reward_events": self.reward_events, "criticality": dict(self.criticality),
                "homeostasis": {"enabled": self.cfg.criticality_control_enabled,
                                **self.homeostatic_status},
                "criticality_gain": self.criticality_gain,
                "volume_chemistry": self._volume_telemetry(core),
                "interoception": self._intero_telemetry(),
                "limbic": self._limbic_telemetry(),
                "dual_hippocampus": self._hippo_telemetry(),
                "phase_events": deepcopy(self.phase_events),
                "energy_accounting": "normalized cortical currents, spikes and somatic drive; not biochemical ATP units"}

    def _begin_meta_replay_priority_tick(self):
        """Latch the previous tick's MetaHead output for the next credit."""
        self._meta_replay_priority_for_credit = (
            self._meta_replay_priority_pending
            if self.cfg.meta_replay_priority_enabled else 0.0
        )

    def _stage_meta_replay_priority(self, meta):
        """Stage only replay_priority; other MetaHead gates remain unconsumed."""
        if not self.cfg.meta_replay_priority_enabled:
            self._meta_replay_priority_pending = 0.0
            self._last_meta_replay_priority_output = 0.0
            return
        priority = float(meta.gates["replay_priority"])
        if not math.isfinite(priority) or priority < 0.0:
            raise ValueError("MetaHead replay_priority must be finite and non-negative")
        self._meta_replay_priority_pending = priority
        self._last_meta_replay_priority_output = priority
