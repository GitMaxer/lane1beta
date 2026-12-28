"""Гомеостатический контроллер (§1.5): регуляция по измеренной критичности.

Механизмы:
  MR-оценщик σ̂ → если σ>1: синаптическая депрессия (Levina),
                 ↓весов; σ<1: потенциация/нейрогенез;
  Intrinsic plasticity измеряется здесь, но единственный владелец ΔΘ — `USNeuronPool.step()`;
  Vogels 2011 iSTDP: ингибиторные веса следят за пост-частотой ρ₀;
  SORN-нормировка: Σw_in ≈ const (синаптическое масштабирование).

ВЛАДЕНИЕ ИЗМЕРЕНИЕМ (трек A, v22):
  * ИЗМЕРЕНИЕ σ̂ принадлежит `ziwago/core/criticality.py` (`CriticalityMonitor`).
    Этот модуль — её ПОТРЕБИТЕЛЬ: он ничего не «оценивает» сам и не подменяет
    измерение априором.
  * «Цель σ≈1» — отдельная величина (`HomeostasisCfg.target_sigma` /
    `CriticalityMonitor.target`), а не кламп внутри оценки.
  * Управляющая переменная регулятора (`zone_effective_sigma`) хранится ЗДЕСЬ и
    не затирает измерение в мониторе.

ПЕРЕНОСИМОСТЬ (трек A, v22):
  `regulate()` принимает любые реальные структуры проекта:
    * объект с `.columns` — `moe_cortex.SparselyGatedCorticalMoE` (production);
    * объект с `.cols`    — старая `cortex/hierarchy.py` (в production не импортируется);
    * сам список колонок  — `CorticalColumn` (`cortex/column.py`), у каждой есть
      `.name`, `.pyr` (`USNeuronPool`), `.w_ff/.w_fb/.w_rec` (`GenesisSynapse`),
      `.w_pv_in`, `.zcfg`.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch

from ..config import HomeostasisCfg
from ..core.criticality import CriticalityMonitor
from ..core.zone_identity import stable_zone_state_keys


class HomeostaticController:
    """Регуляция критичности по всем зонам.

    Единственный владелец σ̂-регуляции: измерение — `CriticalityMonitor`
    (`ziwago/core/criticality.py`), регуляция — здесь.
    """

    def __init__(self, cfg: HomeostasisCfg,
                 monitor: Optional[CriticalityMonitor] = None):
        self.cfg = cfg
        self.monitor = monitor if monitor is not None else CriticalityMonitor(
            cfg.mr_kmax, target_sigma=cfg.target_sigma)
        self._tick = 0
        # Низкочастотная входная оценка регулятора, отдельно от сырого измерения.
        self.zone_effective_sigma: Dict[str, float] = {}
        # Отчёт по зонам (измерение / управление / цель)
        self.zone_report: Dict[str, Dict[str, object]] = {}
        self.last_report: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # ИЗМЕРЕНИЕ (единственный источник истины — core/criticality.py)
    # ------------------------------------------------------------------
    @property
    def sigma_hat(self) -> float:
        """Измеренное σ̂ (MR-оценка) из монитора."""
        return float(self.monitor.sigma_hat)

    @property
    def target_sigma(self) -> float:
        """Целевой режим (явная величина, а не кламп оценки)."""
        return float(self.cfg.target_sigma)

    def observe(self, spikes_now: torch.Tensor,
                spikes_prev: Optional[torch.Tensor] = None) -> float:
        """Скормить монитору активность (глобальная σ̂). Возвращает измеренную σ̂."""
        if spikes_prev is None:
            spikes_prev = torch.zeros_like(spikes_now)
        return float(self.monitor.push(spikes_now, spikes_prev))

    def observe_zones(self, zone_spikes: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Скормить монитору зональную активность. Возвращает измеренные σ̂ зон."""
        return self.monitor.push_zones(zone_spikes)

    # ------------------------------------------------------------------
    # РЕГУЛЯЦИЯ
    # ------------------------------------------------------------------
    @staticmethod
    def resolve_columns(source) -> List:
        """Достаёт список колонок из любой реальной структуры проекта.

        Поддерживаются: `.columns` (moe_cortex), `.cols` (старая иерархия),
        а также готовый список/кортеж колонок.
        """
        if source is None:
            raise TypeError("regulate(): source cannot be None; pass columns or a cortex")
        if isinstance(source, (list, tuple)):
            return list(source)
        for attr in ("columns", "cols"):
            cols = getattr(source, attr, None)
            if cols is not None:
                return list(cols)
        raise TypeError(
            "regulate(): ожидался объект с .columns (moe_cortex), .cols (иерархия) "
            f"или список колонок, получено {type(source).__name__}")

    def regulate(self, source, sigma: Optional[float] = None,
                 dt_ms: float = 1.0,
                 allow_weight_updates: bool = True,
                 allow_met_gain_updates: bool = True) -> Dict[str, object]:
        """Применить регуляцию по разделённым шкалам времени (Menesse et al. 2024; §1.5):
          1. Быстрая шкала (каждый такт, ~10-50 мс): ресурс везикул u_syn (Levina 2007),
             а синапс-специфичный iSTDP Вогельса работает локально в CorticalColumn.step().
          2. Intrinsic plasticity принадлежит `USNeuronPool.step()` и регулирует
             индивидуальный порог по общей цели `target_spike_rate`; контроллер
             измеряет её EMA, но не пишет второй раз в `pool.theta`.
          3. Медленная шкала (раз в wnorm_every вызовов): ограниченное по шагу
             синаптическое масштабирование строк `w_slow` с телеметрией норм.
          4. `met_gain` — отдельный актуатор SOC; вызывающий контур может передать
             управление другому явно заданному владельцу (например, интероцепции).

        `source` — колонки (`.columns` / `.cols` / список). `sigma=None` ⇒ берётся
        только готовая измеренная σ̂; при неготовом мониторе вызов завершается
        до изменения состояния. `allow_met_gain_updates=False` сохраняет
        измерение и остальные регулировки, но запрещает SOC записывать этот актуатор.
        """
        c = self.cfg
        # Config is mutable and can be restored. Validate the entire actuator
        # configuration before consuming a tick or touching physical zones.
        c.__post_init__()
        if not math.isfinite(c.inh_stdp_rate) or c.inh_stdp_rate < 0:
            raise ValueError("inh_stdp_rate must be finite and nonnegative")
        columns = self.resolve_columns(source)
        dt_ms = float(dt_ms)
        if not math.isfinite(dt_ms) or dt_ms <= 0.0:
            raise ValueError("dt_ms must be positive and finite")
        if not isinstance(allow_weight_updates, bool):
            raise TypeError("allow_weight_updates must be bool")
        if not isinstance(allow_met_gain_updates, bool):
            raise TypeError("allow_met_gain_updates must be bool")
        if sigma is None:
            if not bool(self.monitor.sigma_hat_ready):
                raise ValueError("sigma measurement is not ready")
            measured_sigma = self.sigma_hat
        else:
            measured_sigma = float(sigma)
        if not math.isfinite(measured_sigma) or not 0.0 <= measured_sigma <= 3.0:
            raise ValueError("sigma measurement must be finite and lie in [0, 3]")
        previous_tick = int(self._tick)
        labels = [str(col.name) for col in columns]
        zone_keys = stable_zone_state_keys(labels)
        if len({id(col) for col in columns}) != len(columns):
            raise ValueError("duplicate physical column")
        for key in set(labels) | set(zone_keys):
            for value in (self.monitor.zone_measurement(key),
                          self.zone_effective_sigma.get(key)):
                if value is not None and (not math.isfinite(float(value))
                                          or not 0.0 <= float(value) <= 3.0):
                    raise ValueError("zone sigma must be finite and lie in [0, 3]")
        elapsed_scale = dt_ms / float(c.regulation_reference_dt_ms)
        if not math.isfinite(elapsed_scale) or elapsed_scale <= 0.0:
            raise ValueError("elapsed scale must be positive and finite")
        sigma_alpha = 1.0 - (1.0 - float(c.sigma_control_smoothing)) ** elapsed_scale
        wnorm_period_ms = 0.0
        if c.wnorm_every > 0:
            wnorm_period_ms = float(c.wnorm_every) * float(c.regulation_reference_dt_ms)
            if not math.isfinite(wnorm_period_ms) or wnorm_period_ms <= 0.0:
                raise ValueError("scaling period must be positive and finite")
            initial_elapsed_ms = getattr(self, "_wnorm_elapsed_ms", None)
            if initial_elapsed_ms is None:
                # Migrate the phase of a legacy call-count timer under its
                # documented reference cadence. New snapshots preserve the
                # elapsed millisecond remainder directly.
                initial_elapsed_ms = (
                    previous_tick % int(c.wnorm_every)
                ) * float(c.regulation_reference_dt_ms)
            candidate_elapsed_ms = float(initial_elapsed_ms) + dt_ms
            if not math.isfinite(float(initial_elapsed_ms)) or float(initial_elapsed_ms) < 0.0 or not math.isfinite(candidate_elapsed_ms):
                raise ValueError("invalid scaling timer")
            # Snap the same numerical tolerance used for due detection at the
            # phase boundary. A due event just below the period previously
            # retained an almost-full remainder and fired again next call.
            tolerance = min(1e-9, 1e-9 * wnorm_period_ms)
            do_wnorm = candidate_elapsed_ms + tolerance >= wnorm_period_ms
            if allow_weight_updates:
                remainder = candidate_elapsed_ms % wnorm_period_ms if do_wnorm else candidate_elapsed_ms
                if do_wnorm and wnorm_period_ms - remainder <= tolerance:
                    remainder = 0.0
                next_elapsed_ms = remainder
            else:
                # Read-only regulation may update transient resources, but it
                # must not consume the next durable scaling opportunity.
                next_elapsed_ms = float(initial_elapsed_ms)
        else:
            do_wnorm = False
            next_elapsed_ms = 0.0
        # Materialize scalar factors before any actuator writes. A very large
        # finite dt can overflow exponentiation; never leave an earlier zone
        # partially regulated on that failure.
        try:
            factors = {
                name: float(getattr(c, name)) ** elapsed_scale
                for name in ("u_syn_depression_factor", "pv_in_depression_factor",
                             "pv_in_potentiation_factor", "met_gain_depression_factor",
                             "met_gain_potentiation_factor")
            }
        except OverflowError as exc:
            raise ValueError("homeostatic elapsed factor overflow") from exc
        u_pot = float(c.u_syn_potentiation_rate) * elapsed_scale
        if not all(math.isfinite(v) for v in (*factors.values(), u_pot)):
            raise ValueError("homeostatic elapsed factors must be finite")
        # Gather the same telemetry the loop formerly read after actuator
        # writes, but validate every column first. A nonfinite late-zone rate
        # or metabolic gain cannot leave earlier zones partially regulated.
        intrinsic_inputs = []
        for col in columns:
            pool = col.pyr
            rate_trace = getattr(pool, "r_ip", None)
            local_target = float(getattr(getattr(pool, "cfg", None),
                                         "target_spike_rate", c.target_spike_rate))
            rate_mean = (float(rate_trace.detach().float().mean().item())
                         if isinstance(rate_trace, torch.Tensor) and rate_trace.numel() else None)
            if not math.isfinite(local_target) or not 0.0 <= local_target <= 1.0:
                raise ValueError("local target_spike_rate must be finite in [0, 1]")
            if rate_mean is not None and (not math.isfinite(rate_mean)
                                          or not 0.0 <= rate_mean <= 1.0):
                raise ValueError("local rate EMA must be finite in [0, 1]")
            met_gain = float(getattr(pool, "met_gain", 1.0))
            if not math.isfinite(met_gain) or met_gain <= 0.0:
                raise ValueError("local met_gain must be positive and finite")
            intrinsic_inputs.append((local_target, rate_mean))
        # A due scaling pass previously validated each column's pathology
        # thresholds only when its synapse writer ran, after the controller
        # clock and earlier physical columns had already advanced. Stage all
        # scalar arguments before publishing any zone or elapsed-clock update.
        scaling_thresholds = []
        if do_wnorm and allow_weight_updates:
            for col in columns:
                pathology_cfg = getattr(col, "pathology_cfg", None)
                weight_explode = float(getattr(pathology_cfg, "w_explode", 1e3))
                weight_collapse = float(getattr(pathology_cfg, "w_collapse", 1e-6))
                # Preserve the scaling writer's disabled-learning admission:
                # it reports blocked without consuming numeric thresholds.
                if any(bool(getattr(w, "learning_enabled", True))
                       for w in (col.w_ff, col.w_fb, col.w_rec)):
                    if not math.isfinite(weight_explode) or weight_explode <= 0.0:
                        raise ValueError("weight_explode must be positive and finite")
                    if not math.isfinite(weight_collapse) or weight_collapse < 0.0:
                        raise ValueError("weight_collapse must be finite and non-negative")
                scaling_thresholds.append((weight_explode, weight_collapse))
        self._tick += 1
        legacy_to_zone_ids: Dict[str, List[str]] = {}
        for label, key in zip(labels, zone_keys):
            if label != key:
                legacy_to_zone_ids.setdefault(label, []).append(key)
        migrated_control = 0
        for legacy_name, zone_ids in legacy_to_zone_ids.items():
            if legacy_name not in self.zone_effective_sigma:
                continue
            old_value = self.zone_effective_sigma.pop(legacy_name)
            for zone_id in zone_ids:
                if zone_id not in self.zone_effective_sigma:
                    self.zone_effective_sigma[zone_id] = old_value
                    migrated_control += 1
        migrated_measurements = self.monitor.migrate_duplicate_zone_keys(
            legacy_to_zone_ids)
        active_names = set(zone_keys)
        self.zone_report = {}
        self.zone_effective_sigma = {
            name: value for name, value in self.zone_effective_sigma.items()
            if name in active_names
        }
        self._wnorm_elapsed_ms = next_elapsed_ms
        report: Dict[str, object] = {"sigma": measured_sigma,
                                     "sigma_target": float(c.target_sigma),
                                     "sigma_error": measured_sigma - float(c.target_sigma),
                                     "allow_weight_updates": allow_weight_updates,
                                     "allow_met_gain_updates": allow_met_gain_updates,
                                     "zone_identity_migrations": {
                                         "controller_values_copied": migrated_control,
                                         "monitor_values_copied": migrated_measurements,
                                     },
                                     "wnorm_period_ms": wnorm_period_ms,
                                     "wnorm_elapsed_ms": float(self._wnorm_elapsed_ms),
                                     "depression": 0.0,
                                     "potentiation": 0.0,
                                     "istdp_rate_error_proxy": 0.0,
                                     "met_gain_by_column": {}}
        intrinsic_by_column: Dict[str, Dict[str, object]] = {}
        scaling_by_column: Dict[str, Dict[str, object]] = {}
        weight_pathology_by_column: Dict[str, Dict[str, object]] = {}
        scale_rows: List[Dict[str, object]] = []
        for column_index, (col, zone_key) in enumerate(zip(columns, zone_keys)):
            pool = col.pyr
            # Измеренная σ̂ зоны (только если это реальное измерение, а не априор!)
            zone_measured = self.monitor.zone_measurement(zone_key)
            observed_sigma = (float(zone_measured) if zone_measured is not None
                              else measured_sigma)
            # First-order blend follows new global/local measurements without
            # mutating the monitor's source value or freezing the first sample.
            if zone_key not in self.zone_effective_sigma:
                self.zone_effective_sigma[zone_key] = observed_sigma
            else:
                prior_control = float(self.zone_effective_sigma[zone_key])
                self.zone_effective_sigma[zone_key] = (
                    prior_control + sigma_alpha * (observed_sigma - prior_control))
            eff_sigma = float(self.zone_effective_sigma[zone_key])
            # 1) Быстрая шкала (Levina et al. 2007): модуляция кратковременного ресурса u_syn
            #    при отклонении σ от критичности (без ежетактового стирания w_slow!)
            if eff_sigma > c.target_sigma + c.sigma_tol:
                for w in (col.w_ff, col.w_fb, col.w_rec):
                    w.u_syn.mul_(factors["u_syn_depression_factor"]).clamp_(
                        0.05, 1.0)
                if allow_weight_updates:
                    col.w_pv_in = (col.w_pv_in *
                                   (factors["pv_in_depression_factor"])).clamp(
                                       float(c.pv_in_min), float(c.pv_in_max))
                report["depression"] += 1.0
            elif eff_sigma < c.target_sigma - c.sigma_tol:
                for w in (col.w_ff, col.w_fb, col.w_rec):
                    w.u_syn = (w.u_syn + u_pot).clamp(
                        max=1.0)
                # A decreasing update must not be reversed by the lower clamp
                # when legacy/restored weights are already below the configured
                # floor. The upper bound is directionally safe here.
                if allow_weight_updates:
                    col.w_pv_in = (col.w_pv_in *
                                   (factors["pv_in_potentiation_factor"])).clamp(
                                       max=float(c.pv_in_max))
                report["potentiation"] += 1.0

            # Local intrinsic plasticity owns the only threshold update. Measure
            # its rate EMA here to make target mismatch and silent/clamped pools visible.
            local_target, rate_mean = intrinsic_inputs[column_index]
            intrinsic_by_column[zone_key] = {
                "zone_index": int(column_index),
                "zone_name": str(col.name),
                "owner": "USNeuronPool.step",
                "target_spike_rate": local_target,
                "controller_target_spike_rate": float(c.target_spike_rate),
                "target_matches": math.isclose(
                    local_target, float(c.target_spike_rate), rel_tol=0.0,
                    abs_tol=float(c.target_match_abs_tol)),
                "rate_ema_mean": rate_mean,
                "rate_error": (None if rate_mean is None else rate_mean - local_target),
                "within_healthy_rate_band": (
                    None if rate_mean is None else
                    float(c.healthy_rate_band[0]) <= rate_mean <= float(c.healthy_rate_band[1])),
                "healthy_rate_band": tuple(float(x) for x in c.healthy_rate_band),
                "controller_wrote_theta": False,
            }

            # 3) Отчёт по тормозному балансу iSTDP (сам матричный iSTDP выполняется
            #    локально в CorticalColumn.step() без дублирующего скалярного сдвига!)
            if rate_mean is not None:
                d_inh = c.inh_stdp_rate * (rate_mean - float(c.target_spike_rate))
                report["istdp_rate_error_proxy"] = (
                    float(report["istdp_rate_error_proxy"]) + abs(d_inh))

            # 4) Медленная шкала (раз в wnorm_every тактов) — мультипликативное
            #    синаптическое масштабирование Тёрриджано (сохраняет пропорции w_slow)
            if do_wnorm and allow_weight_updates:
                if eff_sigma > c.target_sigma + c.sigma_tol:
                    sigma_factor = float(c.sigma_scaling_depression_factor)
                elif eff_sigma < c.target_sigma - c.sigma_tol:
                    sigma_factor = float(c.sigma_scaling_potentiation_factor)
                else:
                    sigma_factor = 1.0
                scaling_by_column[zone_key] = {}
                weight_pathology_by_column[zone_key] = {}
                weight_explode, weight_collapse = scaling_thresholds[column_index]
                for synapse_name, w in (("ff", col.w_ff), ("fb", col.w_fb), ("rec", col.w_rec)):
                    scale_stats = w.homeostatic_scale(
                        sigma_factor=sigma_factor,
                        rate=1.0,
                        weight_explode=weight_explode,
                        weight_collapse=weight_collapse,
                    )
                    scaling_by_column[zone_key][synapse_name] = scale_stats
                    weight_pathology_by_column[zone_key][synapse_name] = {
                        "weight_explosion": bool(scale_stats.get("weight_explosion", False)),
                        "collapsed_active_rows": int(
                            scale_stats.get("rows_below_collapse_threshold", 0)),
                        "max_abs_weight": scale_stats.get("max_abs_weight_before"),
                        "nonfinite_weight_count": int(
                            scale_stats.get("nonfinite_weight_count", 0)),
                        "explode_threshold": float(
                            scale_stats.get("weight_explode_threshold", 1e3)),
                        "collapse_threshold": float(
                            scale_stats.get("weight_collapse_threshold", 1e-6)),
                    }
                    scale_rows.append(scale_stats)

            # 5) Гомеостаз критичности → метаболический тормоз KATP/GIRK:
            if allow_met_gain_updates and eff_sigma < c.target_sigma - c.sigma_tol:
                pool.met_gain = max(
                    float(c.met_gain_min), getattr(pool, "met_gain", 1.0)
                    * (factors["met_gain_depression_factor"]))
            elif allow_met_gain_updates and eff_sigma > c.target_sigma + c.sigma_tol:
                pool.met_gain = min(
                    float(c.met_gain_max), getattr(pool, "met_gain", 1.0)
                    * (factors["met_gain_potentiation_factor"]))
            report["met_gain_by_column"][zone_key] = float(getattr(pool, "met_gain", 1.0))
            self.zone_report[zone_key] = {
                "zone_index": int(column_index),
                "zone_name": str(col.name),
                "sigma_measured": (float(zone_measured) if zone_measured is not None
                                   else float(measured_sigma)),
                "sigma_control": eff_sigma,
                "sigma_target": float(c.target_sigma),
                "measured_ready": 1.0 if zone_measured is not None else 0.0,
                "target_spike_rate": float(c.target_spike_rate),
                "rate_ema_mean": rate_mean,
            }
        eligible_rows = sum(int(x.get("rows_eligible", 0)) for x in scale_rows)
        scale_mean_keys = (
            "pre_row_norm_mean", "target_row_norm_mean", "post_row_norm_mean",
            "relative_error_before", "relative_error_after", "applied_factor_mean",
        )
        scale_weighted_sums = {key: 0.0 for key in scale_mean_keys}
        for stats in scale_rows:
            row_weight = int(stats.get("rows_eligible", 0))
            for key in scale_mean_keys:
                value = stats.get(key)
                if value is not None:
                    scale_weighted_sums[key] += float(value) * row_weight

        def scale_weighted_mean(key: str) -> Optional[float]:
            if eligible_rows <= 0:
                return None
            return scale_weighted_sums[key] / eligible_rows

        rate_values = [float(item["rate_ema_mean"])
                       for item in intrinsic_by_column.values()
                       if item["rate_ema_mean"] is not None]
        met_gain_values = list(report["met_gain_by_column"].values())
        report["met_gain"] = (sum(met_gain_values) / len(met_gain_values)
                              if met_gain_values else None)
        scaling_status = ("blocked_weight_updates_disabled" if do_wnorm and not allow_weight_updates else
                          "applied" if do_wnorm and eligible_rows else
                          "no_valid_rows" if do_wnorm else "not_due")
        pathology_status = ("blocked_weight_updates_disabled" if do_wnorm and not allow_weight_updates else
                            "measured" if do_wnorm and eligible_rows else
                            "no_valid_rows" if do_wnorm else "not_due")
        report["intrinsic_plasticity"] = {
            "owner": "USNeuronPool.step",
            "target_spike_rate": float(c.target_spike_rate),
            "healthy_rate_band": tuple(float(x) for x in c.healthy_rate_band),
            "columns_measured": sum(x["rate_ema_mean"] is not None
                                     for x in intrinsic_by_column.values()),
            "target_mismatch_columns": sum(not bool(x["target_matches"])
                                             for x in intrinsic_by_column.values()),
            "rate_ema_mean": (sum(rate_values) / len(rate_values) if rate_values else None),
            "within_healthy_rate_band_columns": sum(
                bool(x["within_healthy_rate_band"])
                for x in intrinsic_by_column.values()
                if x["within_healthy_rate_band"] is not None),
            "by_column": intrinsic_by_column,
        }
        report["synaptic_scaling"] = {
            "status": scaling_status,
            "due": bool(do_wnorm),
            "synapses_updated": sum(x.get("status") == "applied" for x in scale_rows),
            "rows_eligible": eligible_rows,
            "rows_scaled": sum(int(x.get("rows_scaled", 0)) for x in scale_rows),
            "rows_clipped": sum(int(x.get("rows_clipped", 0)) for x in scale_rows),
            "rows_without_edges": sum(int(x.get("rows_without_edges", 0)) for x in scale_rows),
            "rows_zero_norm": sum(int(x.get("rows_zero_norm", 0)) for x in scale_rows),
            "pre_row_norm_mean": scale_weighted_mean("pre_row_norm_mean"),
            "target_row_norm_mean": scale_weighted_mean("target_row_norm_mean"),
            "post_row_norm_mean": scale_weighted_mean("post_row_norm_mean"),
            "relative_error_before": scale_weighted_mean("relative_error_before"),
            "relative_error_after": scale_weighted_mean("relative_error_after"),
            "applied_factor_mean": scale_weighted_mean("applied_factor_mean"),
            "max_step_fraction": 0.02,
            "by_column": scaling_by_column,
        }
        explosion_events = 0
        collapse_events = 0
        collapsed_active_rows = 0
        for synapses in weight_pathology_by_column.values():
            for metrics in synapses.values():
                explosion_events += int(bool(metrics["weight_explosion"]))
                collapsed_rows = int(metrics["collapsed_active_rows"])
                collapsed_active_rows += collapsed_rows
                collapse_events += int(collapsed_rows > 0)
        report["synaptic_weight_pathology"] = {
            "status": pathology_status,
            "events": explosion_events + collapse_events,
            "explosion_events": explosion_events,
            "collapse_events": collapse_events,
            "collapsed_active_rows": collapsed_active_rows,
            "by_column": weight_pathology_by_column,
            "sampling_interval_controller_ticks": int(c.wnorm_every),
            "sampling_interval_ms": float(wnorm_period_ms),
            "note": "weight extrema and collapsed active rows are sampled on the slow scaling cadence",
        }
        self.last_report = report
        return report
