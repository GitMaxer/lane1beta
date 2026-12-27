"""Рабочая память: activity-silent хранилище (Lundqvist 2018) + NMDA-бамп.

PFC держит информацию не в персистентном огне, а в кратковременной
синаптической фацилитации STP (u_syn-прочность потенциированных связей)
— энергетически дешевле: спайков нет, память жива в весах-мостах.
Пробный спайк («зонд») вызывает повторную активацию именно того
паттерна — чтение. Во время активного удержания медленный NMDA
(τ≈100 мс, Compte 2000) поддерживает бамп рекуррентным током `facil @ bump`,
а не хранением копии последней записи.

Честные границы (2026-11-13):
  * чтение (`probe`) идёт ТОЛЬКО по фацилитации: пустой зонд не возвращает
    ничего, поэтому «эхо последней записи» невозможно по построению;
  * k-WTA выбирает не более k единиц: topk по значениям (а не порог `>= k-го`,
    который на ничьей отдавал больше k); нулевой отклик активностью не считается.
  * NMDA-бамп затухает с τ≈100 мс; при `active_hold=True` он удерживается
    нормированным рекуррентным током и без внешнего входа не гаснет.
  * активное удержание допустимо, пока максимальная сумма столбца фацилитации
    > 1e-3; ниже этого остаточного уровня нормировка иначе скрыла бы абсолютное
    угасание связи. Без удержания bump пассивно затухает с τ=20 мс.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


_FACIL_HOLD_MIN_COLUMN_SUM = 1e-3
_PASSIVE_BUMP_TAU_MS = 20.0


@dataclass
class WMOut:
    reactivated: torch.Tensor    # [B,N] считанный паттерн
    stored_strength: float
    active_count: int = 0


class SilentWorkingMemory:
    """STP-хранилище: запись через фацилитацию, чтение — пробный спайк."""

    def __init__(self, n: int, tau_facil: float = 3000.0,
                 nmda_tau: float = 100.0, probe_gain: float = 0.5,
                 threshold: float = 0.0):
        if int(n) <= 0:
            raise ValueError("n must be positive")
        if (not math.isfinite(float(tau_facil)) or float(tau_facil) <= 0.0
                or not math.isfinite(float(nmda_tau)) or float(nmda_tau) <= 0.0):
            raise ValueError("tau_facil and nmda_tau must be finite and positive")
        self.n = n
        self.tau_facil = tau_facil      # фацилитация живёт секунды
        self.nmda_tau = nmda_tau        # бамп-удержание 100 мс
        self.probe_gain = float(probe_gain)
        self.threshold = float(threshold)
        self.facil = torch.zeros(n, n)  # STP-потенциация
        self.bump = torch.zeros(n)      # активный NMDA-бамп
        self.writes = 0

    # ------------------------------------------------------------------
    def write(self, pattern: torch.Tensor, strength: float = 1.0) -> None:
        """Спайк-паттерн [B,N] → фацилитация его внутренних связей."""
        if (not isinstance(pattern, torch.Tensor) or pattern.layout != torch.strided
                or pattern.is_complex() or pattern.dim() not in (1, 2) or pattern.shape[-1] != self.n
                or pattern.numel() == 0 or not math.isfinite(float(strength))):
            raise ValueError("Working-memory pattern must match the population and strength be finite")
        p = pattern.float().mean(0) if pattern.dim() == 2 else pattern.float()
        if not bool(torch.isfinite(p).all()):
            raise ValueError("Working-memory pattern must be finite")
        # Zero teaching strength is a true no-op on weights even if the
        # physically irrelevant outer product would overflow (0 * inf).
        update = torch.zeros_like(self.facil) if float(strength) == 0.0 else strength * torch.outer(p, p)
        facil = (self.facil + update).clamp(0.0, 3.0)
        bump = (self.bump + strength * p).clamp(0.0, 1.0)
        if not bool(torch.isfinite(facil).all() and torch.isfinite(bump).all()):
            raise ValueError("Working-memory update must remain finite")
        self.facil.copy_(facil)
        self.bump = bump
        self.writes += 1

    # ------------------------------------------------------------------
    def tick(self, dt: float = 1.0, active_hold: bool = False) -> None:
        """Фацилитация тает медленно; бамп держится на NMDA-τ.

        При `active_hold=True` бамп поддерживается рекуррентным током через
        фацилитированные связи (нормировка на максимальную колонку — иначе
        амплитуда зависела бы от числа записей), пока связь выше порога 1e-3.
        При угасшей связи и без удержания работает пассивная утечка с τ=20 мс;
        NMDA-поддерживаемый режим использует `nmda_tau`.
        """
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be finite and non-negative")
        # Exact exponential decay remains positive for dt >= tau_facil; explicit
        # Euler decay would cross zero and invert every facilitation weight.
        self.facil *= math.exp(-dt / self.tau_facil)
        if active_hold and float(col_max := self.facil.sum(0).max()) > _FACIL_HOLD_MIN_COLUMN_SUM:
            # Normalization removes absolute scale, so do not let a nearly
            # decayed matrix continue to support a full-amplitude bump.
            scale = col_max
            drive = (self.facil @ self.bump) / scale
            leak = 1.0 - math.exp(-dt / self.nmda_tau)
            self.bump = self.bump * (1.0 - leak) + leak * drive
        else:
            # Passive reset is intentionally faster than NMDA-supported hold.
            self.bump *= math.exp(-dt / _PASSIVE_BUMP_TAU_MS)
        self.bump.clamp_(0.0, 1.0)

    # ------------------------------------------------------------------
    def probe(self, cue: torch.Tensor, k: int = 8) -> WMOut:
        """Пробный спайк → реактивация сохранённого паттерна (ровно k-WTA).

        Отклик = фацилитация × нормированный зонд (NMDA-бамп даёт только гейн,
        а не аддитивное эхо). Пустой зонд → нулевой отклик → ноль активных единиц.
        """
        c = cue.float().mean(0) if cue.dim() == 2 else cue.float()
        c = c / c.norm().clamp(min=1e-6)
        resp = (self.facil @ c) * (1.0 + self.probe_gain * self.bump)
        k_eff = max(1, min(int(k), self.n))
        top = torch.topk(resp, k_eff)
        mask = torch.zeros_like(resp)
        mask[top.indices] = ((top.values > self.threshold) & (top.values != 0)).float()
        return WMOut(mask.unsqueeze(0), float(self.facil.abs().mean()),
                     int(mask.sum().item()))
