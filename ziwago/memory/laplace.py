"""Спектральный банк временных констант (REGENESIS, Закон 4).

Клетки времени Shankar & Howard (2012): геометрический спектр
экспоненциальных интеграторов τ_k = τ_min·c^k — дискретное
преобразование Лапласа входного потока. В v10 медленные шкалы
модулируют адаптацию порога нейронов L5: возбудимость клетки зависит
от длинного контекста, а не от отдельного вектора в декодере.
"""
from __future__ import annotations

import math
from typing import Optional

import torch


def _prepare_laplace_step(bank, x: torch.Tensor):
    """Prepare the unchanged native recurrence and commit it only if finite.

    Lazy reset, precision migration, and update are one admission step. The
    candidate check also rejects nonfinite inputs (they necessarily propagate
    through the addition), enabling the dual owner's clock preflight without
    a second device synchronization for input finiteness.
    """
    if (not isinstance(x, torch.Tensor) or x.layout != torch.strided
            or not x.is_floating_point() or x.ndim != 2 or x.shape[0] == 0
            or x.shape[1] != bank.feature_dim):
        raise ValueError("LaplaceBank input must have shape [batch, feature_dim] and floating dtype")
    alphas, state = bank.alphas, bank.state
    if (state is None or state.shape[1] != x.shape[0]
            or state.device != x.device or state.dtype != x.dtype):
        if alphas.dtype != x.dtype:
            alphas = torch.exp(-bank.dt / bank.taus.detach().to(
                device="cpu", dtype=torch.float32)).view(-1, 1, 1)
        alphas = alphas.to(device=x.device, dtype=x.dtype)
        state = torch.zeros(bank.num_scales, x.shape[0], bank.feature_dim,
                            device=x.device, dtype=x.dtype)
    candidate = alphas * state + x.detach().unsqueeze(0)
    if candidate.device.type == "cpu":
        # Avoid a full boolean temporary plus a second tensor pass on the
        # common CPU path. Extremum reduction propagates NaN and catches
        # either infinity. The accelerator path keeps one scalar receipt.
        lo, hi = torch.aminmax(candidate)
        finite = math.isfinite(float(lo)) and math.isfinite(float(hi))
    else:
        finite = bool(torch.isfinite(candidate).all())
    if not finite:
        raise ValueError("LaplaceBank recurrence must remain finite")
    return alphas, candidate


class LaplaceBank:
    """O(K·D) спектральная память; медленный профиль → Θ-адаптация L5.

    `dt`, `tau_min` и `tau_max` должны быть заданы в одних временных единицах.
    Шкалы геометрически упорядочены по tau, но не периодичны, поэтому
    `time_cells()` не замыкает медленную и быструю шкалы друг на друга.
    """

    def __init__(self, feature_dim: int, num_scales: int = 8,
                 tau_min: float = 4.0, tau_max: float = 512.0,
                 dt: float = 1.0):
        self.feature_dim = int(feature_dim)
        self.num_scales = max(2, int(num_scales))
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if (not math.isfinite(float(tau_min)) or not math.isfinite(float(tau_max))
                or float(tau_min) <= 0.0 or float(tau_max) <= float(tau_min)):
            raise ValueError("LaplaceBank requires finite 0 < tau_min < tau_max")
        if not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError("dt must be finite and positive")
        self.dt = float(dt)
        taus = torch.exp(torch.linspace(
            math.log(tau_min), math.log(tau_max), self.num_scales))
        self.taus = taus
        self.alphas = torch.exp(-self.dt / taus).view(-1, 1, 1)  # [K,1,1]
        self.state: Optional[torch.Tensor] = None            # [K,B,F]

    def reset_state(self, batch: int, device=None, dtype=torch.float32) -> None:
        if int(batch) <= 0:
            raise ValueError("batch must be positive")
        if not dtype.is_floating_point:
            raise ValueError("LaplaceBank state dtype must be floating point")
        if self.alphas.dtype != dtype:
            # Reset across precision domains from the configured FP32 decay,
            # not from an already quantized FP16/BF16 copy. Keep same-dtype
            # resets bit-identical, including restored explicit alpha state.
            alpha = torch.exp(-self.dt / self.taus.detach().to(device="cpu", dtype=torch.float32)).view(-1, 1, 1)
            self.alphas = alpha.to(device=device, dtype=dtype)
        else:
            self.alphas = self.alphas.to(device=device, dtype=dtype)
        self.state = torch.zeros(self.num_scales, batch,
                                 self.feature_dim, device=device,
                                 dtype=dtype)

    def _require_state(self) -> torch.Tensor:
        if self.state is None:
            raise RuntimeError(
                "LaplaceBank: состояние пуст — вызовите step(x) или reset_state(batch) "
                "перед slow_profile()/time_cells()")
        return self.state

    # ------------------------------------------------------------------
    def step(self, x: torch.Tensor) -> torch.Tensor:
        """x [B,F] → обновлённое состояние [K,B,F].

        Ленивая инициализация по форме входа: без неё первый же step падал
        TypeError (`self.alphas * None`).
        """
        self.alphas, self.state = _prepare_laplace_step(self, x)
        return self.state

    def slow_profile(self) -> torch.Tensor:
        """Медленная половина спектра → [B,F]: длинный контекст."""
        state = self._require_state()
        k0 = self.num_scales // 2
        return state[k0:].mean(0)

    def time_cells(self) -> torch.Tensor:
        """Разностный фильтр на упорядоченной, непериодической оси tau."""
        state = self._require_state()
        # The timescale axis is ordered, not periodic: extend its endpoints
        # instead of wrapping the slowest scale next to the fastest one.
        l = torch.cat((state[:1], state[:-1]), dim=0)
        r = torch.cat((state[1:], state[-1:]), dim=0)
        return torch.relu(state - 0.5 * (l + r))
