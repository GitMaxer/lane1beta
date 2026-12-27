"""Нейромодуляторное облако (§1.4): все оси и их метаболизм.

Оси: DA (phasic/tonic), NE, ACh, 5-HT, Orexin, Adenosine, Cortisol,
Lactate/ATP. Каждая — скалярный уровень с экспоненциальной τ-динамикой
и источниками (RPE→DA, novelty→NE, внимание→ACh, терпение→5HT,
циркадный/драйв→Orexin, активность→Adenosine, стресс→Cortisol,
спайки→Lactate-дефицит).

Аденозин (Borbely two-process):
  dS/dt = α·A·W - β·S·(1-W);   W=1 бодрствование, 0 — сон
Орексин vs аденозин: двааттракторная система — [OX]<θ_collapse при
S>θ_sleep → потеря wake-аттрактора → сон.

f_mod(M) = (α_DA·DA + β_NE·NE)·(1 - κ_eCB·2-AG)·Φ_CORT
           ·H(E-θ_E)·H(θ_S - S)      — гейт пластичности

Φ_CORT — кортизоловый режим (MR/GR): низкий [GC] → MR (пластичность),
высокий → GR (кристаллизация + негеномный eCB-путь).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Dict

from ..config import ChemistryCfg


def heaviside(x: float, th: float) -> float:
    return 1.0 if x > th else 0.0


def _finite_real(name: str, value) -> float:
    """Admit scalar chemistry evidence before performing arithmetic."""
    # Native chemistry supplies builtin floats; avoid the ABC and conversion
    # cost on that hot path while still admitting ordinary real scalars.
    if type(value) is not float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite real scalar")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite real scalar") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _relax(value: float, target: float, tau_ms: float, dt_ms: float) -> float:
    """Exact held-target relaxation, stable at both integration endpoints.

    Preserve ordinary expm1 arithmetic for short/native steps. Near full
    relaxation, the same expression subtracts almost all of the old level and
    can erase a still-representable late tail or tiny target entirely.
    """
    ratio = dt_ms / tau_ms
    alpha = -math.expm1(-ratio)
    if alpha > 1.0 - 1e-8:
        delta = value - target
        decay = math.exp(-ratio)
        if decay == 0.0 and delta != 0.0 and math.isfinite(delta):
            # The exponential itself may underflow before multiplication
            # by a large (but finite) initial concentration.
            return target + math.copysign(math.exp(math.log(abs(delta)) - ratio), delta)
        return target + delta * decay
    return value + (target - value) * alpha


@dataclass
class ChemState:
    da: float = 0.5
    ne: float = 0.3
    ach: float = 0.5
    ht: float = 0.3
    ox: float = 0.6
    ado: float = 0.0       # аденозин — давление сна S
    cort: float = 0.1      # кортизол [GC]
    lactate: float = 1.0   # глобальный запас ATP/лактата
    ecb: float = 0.0       # 2-AG
    no: float = 0.0        # интеграл NO
    h2s: float = 0.0       # H2S → D-serine
    zn: float = 0.5
    mg: float = 1.0


class NeuroChemistry:
    """Скалярные модуляторы с биологическими τ."""

    # Границы осей химии — ТЕ ЖЕ, что применяются в update(). Восстановленный
    # из старого чекпоинта v19 аккумулятор может лежать вне них (ach=11.56 при
    # номинальном ~0.4): без нормализации потребители (валидатор
    # action-контекста, модуляторные гейты) падают, и модель не отвечает ни
    # на что. Поэтому границы живут здесь, а не разбросаны по потребителям.
    STATE_BOUNDS: Dict[str, tuple] = {
        "da": (0.0, 2.0), "ne": (0.0, 2.0), "ach": (0.0, 2.0),
        "ht": (0.0, 2.0), "cort": (0.0, 2.0),
        "ado": (0.0, 1.0), "ox": (0.0, 1.0), "lactate": (0.0, 1.0),
        "ecb": (0.0, 1.2),
    }

    def normalize_restored_state(self) -> Dict[str, Dict[str, float]]:
        """Привести восстановленное состояние к допустимым границам.

        Возвращает отчёт по каждой оси, которую пришлось ограничить (пустой
        словарь — состояние уже было в границах). Миграция обязана быть
        ВИДИМОЙ: иначе «тихое» ограничение состояния меняет поведение
        модели без следа.
        """
        report: Dict[str, Dict[str, float]] = {}
        for name, (low, high) in self.STATE_BOUNDS.items():
            try:
                raw = float(getattr(self.s, name))
            except (AttributeError, TypeError, ValueError):
                continue
            if not math.isfinite(raw):
                clamped = low
            else:
                clamped = min(high, max(low, raw))
            if clamped != raw:
                setattr(self.s, name, clamped)
                report[name] = {"raw": raw, "clamped": clamped,
                                "low": low, "high": high}
        return report

    def __init__(self, cfg: ChemistryCfg):
        self.cfg = cfg
        self.s = ChemState()
        self.is_awake = True
        self.ticks_awake = 0
        self.ticks_asleep = 0

    # ------------------------------------------------------------------
    def phi_cort(self) -> float:
        """Φ_CORT: MR-режим (пластичность) при GC<θ_stress, GR при выше."""
        gc = self.s.cort
        th = self.cfg.theta_stress
        if gc < th:
            return 1.0                       # MR: окно пластичности
        return max(0.1, th / (gc + 1e-6))    # GR: закрытие окна

    def f_mod(self, energy_ok: float) -> float:
        """Химический гейт трёхфакторного правила."""
        c, s = self.cfg, self.s
        ecb_gate = max(0.15, min(1.0, 1.0 - c.kappa_ecb * s.ecb))
        return ((c.alpha_da * s.da + c.beta_ne * s.ne)
                * ecb_gate
                * self.phi_cort()
                * energy_ok
                * heaviside(c.sleep_threshold, s.ado))  # H(θ_S - S)

    def update(self, activity: float, rpe: float, novelty: float,
               attention: float, drive: float, stress: float,
               spikes: float, dt_ms: float = 1.0) -> ChemState:
        """Один такт облака: все оси, wake/sleep бистабильность."""
        c, s = self.cfg, self.s
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt_ms must be finite and nonnegative")
        if dt == 0.0:
            return s
        # Preflight contextual values, mutable kinetics and legacy scalar
        # state before computing any candidate. In particular a finite string
        # is not numeric evidence and an invalid later tau cannot consume RPE.
        activity, rpe, novelty, attention, drive, stress, spikes = (
            _finite_real(name, value) for name, value in (
                ("activity", activity), ("rpe", rpe), ("novelty", novelty),
                ("attention", attention), ("drive", drive), ("stress", stress),
                ("spikes", spikes)))
        for name in ("da_tau_tonic", "ne_tau", "ach_tau", "ht_tau", "ox_tau",
                     "cort_tau_nongenomic", "lactate_recover"):
            if _finite_real(name, getattr(c, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name in ("ado_wake_gain", "ado_sleep_gain", "lactate_spend",
                     "sleep_threshold", "ox_collapse"):
            if _finite_real(name, getattr(c, name)) < 0.0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("da", "ne", "ach", "ht", "ado", "ox", "cort", "lactate"):
            _finite_real(name, getattr(s, name))
        if (type(self.is_awake) is not bool or any(
                isinstance(v, bool) or not isinstance(v, Integral) or v < 0
                for v in (self.ticks_awake, self.ticks_asleep))):
            raise ValueError("legacy chemistry wake clock is invalid")
        # Compute ordinary values in the historical order, but publish as one
        # transaction. Reject overflow before clamps can conceal it.
        da = _relax(s.da, 0.5, c.da_tau_tonic, dt) + rpe * 0.05
        ne = _relax(s.ne, 0.3 + novelty * 0.1 * c.ne_tau, c.ne_tau, dt)
        ach = _relax(s.ach, 0.4 + attention * 0.05 * c.ach_tau, c.ach_tau, dt)
        ht = _relax(s.ht, 0.3, c.ht_tau, dt) + max(0.0, -rpe) * 0.02
        ado = (s.ado + dt * c.ado_wake_gain * activity if self.is_awake
               else s.ado * math.exp(-dt * c.ado_sleep_gain))
        ox = _relax(s.ox, drive, c.ox_tau, dt)
        cort = _relax(s.cort, stress * 0.01 * c.cort_tau_nongenomic,
                      c.cort_tau_nongenomic, dt)
        lactate_target = 1.0 - spikes * c.lactate_spend / c.lactate_recover
        lactate_tau = 1.0 / c.lactate_recover
        if not math.isfinite(lactate_tau):
            raise ValueError("lactate recovery time must be finite")
        lactate = _relax(s.lactate, lactate_target, lactate_tau, dt)
        candidates = dict(da=da, ne=ne, ach=ach, ht=ht, ado=ado,
                          ox=ox, cort=cort, lactate=lactate)
        for name, value in candidates.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} chemistry update must be finite")
            low, high = self.STATE_BOUNDS[name]
            candidates[name] = max(low, min(high, value))
        awake, ticks_awake, ticks_asleep = self.is_awake, self.ticks_awake, self.ticks_asleep
        # Wake/sleep transition is assessed against the bounded new pools.
        if awake and candidates["ado"] > c.sleep_threshold \
                and candidates["ox"] < c.ox_collapse + 0.2:
            awake, ticks_asleep = False, 0
        elif not awake and candidates["ado"] < c.sleep_threshold * 0.5:
            awake, ticks_awake = True, 0
        for name, value in candidates.items():
            setattr(s, name, value)
        self.is_awake = awake
        self.ticks_awake = int(ticks_awake) + int(awake)
        self.ticks_asleep = int(ticks_asleep) + int(not awake)
        # 2-AG: синтез по Ca2+-следу (k_synth·σ(Ca-θ)) - MAGL-гидролиз
        return self.s

    def ecb_update(self, ca_mean: float, dt_ms: float = 1.0) -> float:
        """d[2-AG]/dt = k_synth·max(0, σ([Ca2+]-θ_Ca) - σ(-θ_Ca)) - k_MAGL·[2-AG]."""
        c = self.cfg
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt_ms must be finite and nonnegative")
        if dt == 0.0:
            return self.s.ecb
        ca_mean = float(ca_mean)
        if not math.isfinite(ca_mean):
            raise ValueError("ca_mean must be finite")
        base = 1.0 / (1.0 + math.exp(0.5 * 8.0))
        # For a nonpositive calcium stimulus the rectified source is zero.
        # Avoid overflow in exp for extreme negative (but finite) legacy inputs.
        raw_sig = (base if ca_mean <= 0.0 else
                   1.0 / (1.0 + math.exp(-(ca_mean - 0.5) * 8.0)))
        e = float(self.s.ecb)
        synthesis = float(c.ecb_synth)
        raw_tau = float(c.ecb_tau)
        tau = min(raw_tau, 250.0)
        if not math.isfinite(e) or not 0.0 <= e <= 1.2:
            raise ValueError("2-AG state must be finite and in [0, 1.2]")
        if (not math.isfinite(synthesis) or synthesis < 0.0
                or not math.isfinite(raw_tau) or tau <= 0.0):
            raise ValueError("2-AG kinetics require finite nonnegative synthesis and positive tau")
        delta_sig = max(0.0, raw_sig - base)
        if 0.0 < ca_mean < 1e-8:
            # Stable logistic difference around Ca=0, where subtracting
            # equal rounded probabilities erases a real held source.
            shifted = math.expm1(8.0 * ca_mean)
            delta_sig = base * (1.0 - base) * shifted / (1.0 + base * shifted)
        drive_rate = synthesis * delta_sig / 20.0
        ratio = dt / tau
        decay = math.exp(-ratio)
        if ratio < 1e-8:
            # Stable held-source integral; preserve normal legacy rounding.
            integral = dt if ratio == 0.0 else dt * (-math.expm1(-ratio) / ratio)
            source = drive_rate * integral
        else:
            source = drive_rate * tau * (1.0 - decay)
        self.s.ecb = max(0.0, min(1.2, e * decay + source))
        return self.s.ecb

    def p_release(self, p0: float = 1.0) -> float:
        """P_release = P0·(1 - [2-AG]^n/([2-AG]^n+IC50^n)), n=2."""
        e, ic, p0 = float(self.s.ecb), float(self.cfg.ecb_ic50), float(p0)
        if (not math.isfinite(e) or e < 0.0 or not math.isfinite(ic) or ic <= 0.0
                or not math.isfinite(p0) or p0 < 0.0):
            raise ValueError("release requires finite nonnegative 2-AG/gain and positive IC50")
        # Retain exact historical rounding over the ordinary chemical range.
        # At extreme but finite scale, direct squares can underflow/overflow
        # and subtraction 1-occupancy loses the residual release entirely.
        if max(e, ic) <= 9e153:
            e2, ic2 = e ** 2.0, ic ** 2.0
            den = e2 + ic2
            if den > 0.0:
                residual = 1.0 - e2 / den
                if residual >= 1e-8 and ic2 >= 1e-300:
                    return p0 * residual
        if e <= ic:
            ratio = e / ic
            return p0 / (1.0 + ratio * ratio)
        ratio = ic / e
        square = ratio * ratio
        return ((p0 * ratio) * ratio) / (1.0 + square)
