"""Мониторинг критичности и лавин (§1.5, §II.1.5; math.md §5).

MR-оценщик σ̂ (Wilting & Priesemann 2018): автокорреляции
r_k = m^k → фит log r_k = k·log m̂ по истории активности
(устойчив к субсэмплингу). Целевой режим по in-vivo данным:
σ̂ ≈ 0.95-0.99 («ревербирующий», слегка субкритичный), τ_int=Δt/(1−m̂)
конечен и перестраиваем — не σ=1.

Лавины: эпизод A(t)>θ_aval между тихими кадрами; P(S)~S^{-3/2},
P(T)~T^{-2}; новизна — лавина выше скользящего квантиля.
Динамический диапазон: Δ = 10·log10(I_90/I_10) для ответов на 10%/90%
измеренного диапазона выходного отклика (Kinouchi-Copelli).

ЧЕСТНОСТЬ ОЦЕНКИ (трек A, v22):
  * σ̂ — ИЗМЕРЕНИЕ (MR-оценка по суррогатной автокорреляции). Никакого клампа
    к «~1»: оценка может быть и 0.6, и 1.4, и это её честное значение.
  * «Цель σ≈1» — ОТДЕЛЬНАЯ величина (`target` / `HomeostasisCfg.target_sigma`),
    с которой сравнивается измеренное σ̂ (см. `ziwago/homeostasis/controller.py`).
  * Единица активности во всей очереди автокорреляции — СУММА спайков зоны за тик
    (то же, что кладётся в `zone_activity`); статистика `zone_activity_mean`
    использует ту же единицу, а не среднее по нейронам.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional

import torch


@dataclass
class Avalanche:
    size: float
    duration_ms: int
    novel: bool


class CriticalityMonitor:
    """σ̂ по автокорреляционной регрессии + статистика лавин."""

    def __init__(self, k_max: int = 20, novel_quantile: float = 0.95,
                 target_sigma: float = 0.97, window_size: int = 2000):
        if (not isinstance(k_max, int) or isinstance(k_max, bool)
                or k_max < 1):
            raise ValueError("k_max must be a positive integer")
        if (not isinstance(window_size, int) or isinstance(window_size, bool)
                or window_size <= k_max + 2):
            raise ValueError("window_size must exceed k_max + 2")
        if not math.isfinite(float(novel_quantile)) or not 0.0 <= float(novel_quantile) <= 1.0:
            raise ValueError("novel_quantile must lie in [0, 1]")
        if not math.isfinite(float(target_sigma)) or float(target_sigma) <= 0.0:
            raise ValueError("target_sigma must be positive and finite")
        self.k_max = k_max
        self.novel_q = novel_quantile
        self.target = target_sigma
        self.activity: Deque[float] = deque(maxlen=window_size)
        self.aval_sizes: Deque[float] = deque(maxlen=512)
        self.aval_durs: Deque[int] = deque(maxlen=512)
        self._cur_size, self._cur_dur = 0.0, 0
        self._in_avalanche = False
        # Априорная инициализация (НЕ измерение): реальная оценка появляется после
        # накопления достаточной истории активности.
        self.sigma_hat = target_sigma
        self.sigma_hat_ready: bool = False
        self.theta_aval = 1.0
        self.zone_activity: Dict[str, Deque[float]] = {}
        self.zone_sigmas: Dict[str, float] = {}
        # Готовность измерения по зонам (False — пока данных мало)
        self.zone_sigma_ready: Dict[str, bool] = {}
        # Средняя активность зоны в той же единице, что и очередь (СУММА спайков за тик)
        self.zone_activity_mean: Dict[str, float] = {}

    def configure_window(self, window_size: int) -> None:
        """Set global and zonal history lengths, retaining the newest samples.

        Older runtime snapshots may contain deques created before
        ``criticality_window`` was wired to this monitor.
        """
        if (not isinstance(window_size, int) or isinstance(window_size, bool)
                or window_size <= self.k_max + 2):
            raise ValueError("window_size must exceed k_max + 2")
        if self.activity.maxlen != window_size:
            self.activity = deque(self.activity, maxlen=window_size)
            # The retained window owns measurement readiness, not a result
            # from samples that may just have been dropped by the resize.
            estimate = (self._mr_estimate(self.activity)
                        if len(self.activity) > self.k_max + 2 else None)
            self.sigma_hat_ready = estimate is not None
            if estimate is not None:
                self.sigma_hat = estimate
        for name, history in list(self.zone_activity.items()):
            if history.maxlen != window_size:
                retained = deque(history, maxlen=window_size)
                self.zone_activity[name] = retained
                self.zone_activity_mean[name] = sum(retained) / max(1, len(retained))
                estimate = (self._mr_estimate(retained)
                            if len(retained) > self.k_max + 2 else None)
                self.zone_sigma_ready[name] = estimate is not None
                if estimate is not None:
                    self.zone_sigmas[name] = estimate

    def migrate_duplicate_zone_keys(self, legacy_to_zone_ids: Dict[str, List[str]]) -> int:
        """Split legacy name-keyed measurements when labels identify multiple zones.

        Older checkpoints can contain one shared entry for several physical
        columns with the same semantic label. Copy that starting measurement
        into each new stable zone key, then let subsequent observations evolve
        independently. The migration is idempotent and reports copied values.
        """
        migrated = 0
        for legacy_name, zone_ids in legacy_to_zone_ids.items():
            if not zone_ids:
                continue
            for state_name in ("zone_sigmas", "zone_sigma_ready",
                               "zone_activity_mean", "zone_activity"):
                state = getattr(self, state_name, None)
                if not isinstance(state, dict) or legacy_name not in state:
                    continue
                legacy_value = state.pop(legacy_name)
                for zone_id in zone_ids:
                    if zone_id in state:
                        continue
                    if state_name == "zone_activity":
                        state[zone_id] = deque(
                            legacy_value,
                            maxlen=getattr(legacy_value, "maxlen", self.activity.maxlen),
                        )
                    else:
                        state[zone_id] = legacy_value
                    migrated += 1
        return migrated

    def push(self, spikes_now: torch.Tensor,
             spikes_prev: torch.Tensor) -> float:
        # Validate both inputs before the history or avalanche state is touched.
        a_t1 = self._validated_activity_total(spikes_now, "spikes_now")
        self._validated_activity_total(spikes_prev, "spikes_prev")
        self.activity.append(a_t1)
        if len(self.activity) > self.k_max + 2:
            estimate = self._mr_estimate(self.activity)
            self.sigma_hat_ready = estimate is not None
            if estimate is not None:
                self.sigma_hat = estimate
        else:
            self.sigma_hat_ready = False
        if a_t1 > self.theta_aval:
            if not self._in_avalanche:
                self._in_avalanche, self._cur_size, self._cur_dur = True, 0.0, 0
            self._cur_size += a_t1
            self._cur_dur += 1
        elif self._in_avalanche:
            self._in_avalanche = False
            self.aval_sizes.append(self._cur_size)
            self.aval_durs.append(self._cur_dur)
        return self.sigma_hat

    def push_zones(self, zone_spikes: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Зональный мониторинг критичности (SENS, ASSOC, PFC отдельно).

        σ̂ зоны — МЕРКА: MR-оценка по суррогатной автокорреляции активности зоны.
        Раньше оценка смешивалась с «энергетическим тонусом» (`act_ratio` ∈ [0.92, 1.08])
        и клампилась в [0.88, 1.06], из-за чего любая зона «притягивалась» к ~1 и
        переставала быть измерением. Теперь:
          * единица активности — СУММА спайков зоны за тик (та же, что в очереди);
          * до накопления достаточной истории σ̂ остаётся априорным (target) и
            помечается как НЕ измеренное (`zone_sigma_ready[zone] == False`);
          * после — σ̂ зоны равна MR-оценке без клампа к цели.
        """
        if not isinstance(zone_spikes, dict):
            raise TypeError("zone_spikes must be a mapping of zone names to tensors")
        # Validate the complete batch first so one bad zone cannot partially
        # advance the histories of earlier zones in mapping order.
        activity_by_zone = {}
        for name, sp in zone_spikes.items():
            if not isinstance(name, str) or not name:
                raise ValueError("zone names must be non-empty strings")
            activity_by_zone[name] = self._validated_activity_total(
                sp, f"zone_spikes[{name!r}]")
        window_size = self.activity.maxlen or 2000
        for name, act_total in activity_by_zone.items():
            if name not in self.zone_activity:
                self.zone_activity[name] = deque(maxlen=window_size)
                self.zone_sigmas[name] = self.target          # априор, не измерение
                self.zone_sigma_ready[name] = False
                self.zone_activity_mean[name] = 0.0
            q = self.zone_activity[name]
            # ЕДИНИЦА: сумма спайков зоны за тик (не среднее по нейронам!)
            q.append(act_total)
            self.zone_activity_mean[name] = sum(q) / max(1, len(q))
            if len(q) > self.k_max + 2:
                # МЕРКА: MR-оценка автокорреляции, без клампа к «~1»
                estimate = self._mr_estimate(q)
                self.zone_sigma_ready[name] = estimate is not None
                if estimate is not None:
                    self.zone_sigmas[name] = estimate
            else:
                self.zone_sigma_ready[name] = False
            # При недостатке данных значение остаётся априорным (target):
            # подменять измерение «тонусом» нельзя — это была бы выдумка.
        return dict(self.zone_sigmas)

    def push_local_columns(self, local_sigmas: Dict[str, float]) -> float:
        """D3 (archnext.txt): Вычисление критичности без глобального readout спайков!
        Каждая колонка передаёт только одно скалярное число local_sigma (O(1) на колонку),
        а общемозговая критичность получается усреднением без синхронизации спайковых массивов."""
        if not isinstance(local_sigmas, dict):
            raise TypeError("local_sigmas must be a mapping of zone names to scalars")
        if not local_sigmas:
            return self.sigma_hat
        validated = {}
        for zname, value in local_sigmas.items():
            if not isinstance(zname, str) or not zname:
                raise ValueError("zone names must be non-empty strings")
            try:
                sigma = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"local sigma for {zname!r} must be finite in [0, 3]") from exc
            if not math.isfinite(sigma) or not 0.0 <= sigma <= 3.0:
                raise ValueError(f"local sigma for {zname!r} must be finite in [0, 3]")
            validated[zname] = sigma
        for zname, lsig in validated.items():
            self.zone_sigmas[zname] = lsig
            # локальные σ̂ приходят из колонок как ИЗМЕРЕНИЕ (а не априор)
            self.zone_sigma_ready[zname] = True
        mean_loc = float(sum(validated.values()) / len(validated))
        self.sigma_hat = float(0.85 * self.sigma_hat + 0.15 * mean_loc)
        self.sigma_hat_ready = True
        return mean_loc

    @staticmethod
    def _validated_activity_total(activity: torch.Tensor, name: str) -> float:
        if not isinstance(activity, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if activity.numel() == 0:
            return 0.0
        # On ordinary CPU floating tensors a single extrema reduction proves
        # both properties (aminmax propagates NaN). The original sum and
        # error ordering are retained; uncommon dtypes/layouts/devices stay
        # on the explicit reference validation path.
        if (type(activity) is torch.Tensor and activity.device.type == "cpu"
                and activity.layout == torch.strided and activity.is_contiguous()
                and activity.dtype in (torch.float32, torch.float64)):
            lo, hi = torch.aminmax(activity.detach())
            lo, hi = float(lo.item()), float(hi.item())
            finite, negative = math.isfinite(lo) and math.isfinite(hi), lo < 0.0
        else:
            finite = bool(torch.isfinite(activity).all())
            negative = bool((activity < 0).any()) if finite else False
        if not finite:
            raise ValueError(f"{name} must contain only finite values")
        if negative:
            raise ValueError(f"{name} must contain non-negative spike counts")
        total = float(activity.detach().sum().item())
        if not math.isfinite(total) or total < 0.0:
            raise ValueError(f"{name} total must be finite and non-negative")
        return total

    # ------------------------------------------------------------------
    # Явная ЦЕЛЬ σ̂ (отделена от измерения)
    # ------------------------------------------------------------------
    @property
    def target_sigma(self) -> float:
        """Целевой режим по in-vivo данным (σ̂ ≈ 0.95–0.99, «ревербирующий»).

        Это ЦЕЛЬ регуляции, а не измерение: она сравнивается с измеренным σ̂
        (см. `ziwago/homeostasis/controller.py`), но никогда не подмешивается в него.
        """
        return float(self.target)

    def zone_measurement(self, zone: str) -> Optional[float]:
        """Return an actually measured zone σ̂, or ``None`` while only prior data exists."""
        name = str(zone)
        if not self.zone_sigma_ready.get(name, False):
            return None
        value = self.zone_sigmas.get(name)
        return None if value is None else float(value)

    def sigma_error(self, zone: Optional[str] = None) -> float:
        """Отклонение измеренного σ̂ от цели (σ̂_измеренное − цель).

        Для зоны используется измерение только если оно готово
        (`zone_sigma_ready`), иначе — глобальное σ̂.
        """
        if zone is not None and self.zone_sigma_ready.get(zone, False):
            measured = float(self.zone_sigmas.get(zone, self.sigma_hat))
        else:
            measured = float(self.sigma_hat)
        return measured - float(self.target)

    def _mr_estimate(self, act_buf: Optional[Deque[float]] = None) -> Optional[float]:
        """r_k = автокорреляция на лаге k; fit log r_k = k log m с робастной защитой."""
        import numpy as np
        buf = self.activity if act_buf is None else act_buf
        a = np.asarray(list(buf), dtype=float)
        a = a - a.mean()
        v = (a * a).mean() + 1e-12
        if v < 1e-9:
            return None
        rs, ks = [], []
        for k in range(1, min(self.k_max, len(a) - 1) + 1):
            r_k = float((a[:-k] * a[k:]).mean() / v)
            if r_k > 1e-6:
                rs.append(np.log(r_k)); ks.append(k)
        if len(ks) < 2:
            return None
        slope_ols = float(np.polyfit(ks, rs, 1)[0])
        # Робастная медианная оценка наклона Theil-Sen для защиты от нестационарных выбросов
        # For a bounded, sufficiently populated lag window use exactly the
        # same ordered upper-triangle pairs in float64.  Distinct positive
        # lags are appended in increasing order above, so ks[j]-ks[i] >= 1.
        # Do not change the lag reductions, OLS fit, median order, or blend.
        # Keep the scalar path for short histories and unbounded custom k_max.
        if 16 <= len(ks) <= 128:
            r = np.asarray(rs, dtype=np.float64)
            k = np.asarray(ks, dtype=np.int64)
            i, j = np.triu_indices(len(ks), k=1)
            pair_slopes = (r[j] - r[i]) / (k[j] - k[i])
        else:
            pair_slopes = [
                (rs[j] - rs[i]) / max(1, ks[j] - ks[i])
                for i in range(len(ks))
                for j in range(i + 1, len(ks))
            ]
        slope_med = float(np.median(pair_slopes))
        slope = 0.65 * slope_ols + 0.35 * slope_med
        return float(np.clip(np.exp(slope), 0.0, 3.0))

    def ensemble_mr_estimate(self, trials: List[List[float]], *, max_lag: Optional[int] = None) -> Dict[str, object]:
        """Phase-detrended fixed-origin MR estimate across independent trials (Wave30).

        Removes periodic deterministic drive ``h_t`` that fools single-trace
        ``_mr_estimate`` (e.g. true m=0.70 appearing as m_hat=0.959). Does NOT
        alter default ``sigma_hat`` or live regulation.
        """
        import numpy as np
        if not isinstance(trials, (list, tuple)) or len(trials) < 2:
            return {"ready": False, "reason": "need_at_least_two_trials", "m_hat": None, "r2": None}
        arr = np.asarray(trials, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 6 or not bool(np.isfinite(arr).all()):
            return {"ready": False, "reason": "invalid_trial_matrix", "m_hat": None, "r2": None}
        # Reject identical traces (pseudo-replication guard).
        if all(np.array_equal(arr[0], arr[i]) for i in range(1, arr.shape[0])):
            return {"ready": False, "reason": "identical_traces_pseudoreplication", "m_hat": None, "r2": None}
        k_max = min(self.k_max if max_lag is None else int(max_lag), arr.shape[1] // 2)
        if k_max < 2:
            return {"ready": False, "reason": "insufficient_lags", "m_hat": None, "r2": None}
        centered = arr - arr.mean(axis=0, keepdims=True)
        n_origins = arr.shape[1] - k_max
        base = centered[:, :n_origins]
        var_sum = float((base * base).sum())
        if var_sum <= 1e-12:
            return {"ready": False, "reason": "zero_residual_variance", "m_hat": None, "r2": None}
        r = np.array([
            float((base * centered[:, lag:lag + n_origins]).sum()) / var_sum
            for lag in range(1, k_max + 1)
        ], dtype=np.float64)
        ks = np.arange(1, k_max + 1, dtype=np.float64)
        # Grid fit over m in (0, 1.5] with free amplitude b (robust to signed lags / subsampling).
        grid = np.linspace(0.01, 1.5, 150)
        best_m, best_b, best_sse = 0.0, 0.0, float("inf")
        for m in grid:
            basis = m ** ks
            denom = float(np.dot(basis, basis))
            if denom <= 1e-18:
                continue
            b = max(0.0, float(np.dot(basis, r)) / denom)
            sse = float(np.sum((r - b * basis) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_m = float(m)
                best_b = b
        ss_tot = float(np.sum((r - r.mean()) ** 2))
        r2 = 1.0 - (best_sse / ss_tot) if ss_tot > 1e-12 else 0.0
        return {
            "ready": True,
            "reason": "phase_detrended_ok",
            "m_hat": best_m,
            "amplitude": best_b,
            "r2": float(r2),
            "lags": int(k_max),
            "trials": int(arr.shape[0]),
        }

    @staticmethod
    def delayed_loop_stability_margin(*, retain: float, rate: float,
                                      gain_eq: float, sensitivity_beta: float) -> Dict[str, object]:
        """Wave30 uniform sufficient stability bound for delayed scalar homeostasis.

        Condition: ``rho + (1 - rho) * |k * g* * beta| < 1``.
        """
        for name, v in (("retain", retain), ("rate", rate), ("gain_eq", gain_eq), ("sensitivity_beta", sensitivity_beta)):
            if not math.isfinite(float(v)):
                raise ValueError(f"{name} must be finite")
        rho, k, g_eq, beta = float(retain), float(rate), float(gain_eq), float(sensitivity_beta)
        bound = abs(rho) + abs(1.0 - rho) * abs(k * g_eq * beta)
        # Safe max rate that guarantees bound < 1 with 10% headroom.
        denom = max(1e-12, abs(1.0 - rho) * abs(g_eq * beta))
        safe_max_rate = max(0.0, (0.9 - abs(rho)) / denom) if abs(rho) < 0.9 else 0.0
        return {
            "sufficient_bound": bound,
            "uniformly_stable": bool(bound < 1.0),
            "safe_max_rate": safe_max_rate,
        }

    def novel_avalanche(self) -> bool:
        if len(self.aval_sizes) < 8:
            return False
        import numpy as np
        return float(self.aval_sizes[-1]) >= float(
            np.quantile(list(self.aval_sizes), self.novel_q))

    def dynamic_range(self, responses: List[float],
                      inputs: List[float]) -> float:
        """Return 10 log10(I90 / I10) for a monotonic input-response curve.

        I10/I90 are the input intensities at 10%/90% of the measured response
        range. The curve is sorted by input before linear interpolation.
        """
        import numpy as np
        r = np.asarray(responses, dtype=float)
        x = np.asarray(inputs, dtype=float)
        if r.ndim != 1 or x.ndim != 1 or r.size != x.size:
            raise ValueError("responses and inputs must be one-dimensional and equally sized")
        if not bool(np.isfinite(r).all()) or not bool(np.isfinite(x).all()):
            raise ValueError("responses and inputs must be finite")
        if bool((r < 0.0).any()) or bool((x < 0.0).any()):
            raise ValueError("responses and input intensities must be non-negative")
        if r.size < 4:
            return 0.0
        order = np.argsort(x, kind="stable")
        x, r = x[order], r[order]
        if bool((np.diff(x) <= 0.0).any()):
            raise ValueError("input intensities must be unique")
        if bool((np.diff(r) < 0.0).any()):
            raise ValueError("responses must be non-decreasing with input intensity")
        response_span = float(r[-1] - r[0])
        if response_span <= 0.0:
            return 0.0
        response_10 = float(r[0] + 0.1 * response_span)
        response_90 = float(r[0] + 0.9 * response_span)
        input_10 = float(np.interp(response_10, r, x))
        input_90 = float(np.interp(response_90, r, x))
        if input_10 <= 0.0 or input_90 <= 0.0:
            raise ValueError("dynamic range is undefined when I10 or I90 is zero")
        return float(10.0 * np.log10(input_90 / input_10))

    def stats(self) -> Dict[str, float]:
        return {"sigma_hat": self.sigma_hat,
                "sigma_hat_ready": 1.0 if self.sigma_hat_ready else 0.0,
                "sigma_target": float(self.target),
                "sigma_error": float(self.sigma_hat - float(self.target)),
                "n_zones_measured": float(sum(1 for v in self.zone_sigma_ready.values() if v)),
                "n_avalanches": len(self.aval_sizes),
                "aval_mean_size": (sum(self.aval_sizes)
                                   / max(1, len(self.aval_sizes))),
                "aval_mean_dur": (sum(self.aval_durs)
                                  / max(1, len(self.aval_durs)))}
