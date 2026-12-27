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


def _prepare_laplace_step(bank, x: torch.Tensor, *, with_readout_bound: bool = False):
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
    if candidate.device.type == "cpu" or with_readout_bound:
        # The dual native consumer also needs a conservative readout range.
        # On CUDA two extrema share one existing host receipt instead of
        # adding a separate synchronization to the recurrent admission.
        lo, hi = torch.aminmax(candidate)
        if candidate.device.type == "cpu":
            lo, hi = float(lo), float(hi)
        else:
            lo, hi = torch.stack((lo, hi)).detach().cpu().tolist()
        finite = math.isfinite(lo) and math.isfinite(hi)
    else:
        finite = bool(torch.isfinite(candidate).all())
    if not finite:
        raise ValueError("LaplaceBank recurrence must remain finite")
    if with_readout_bound:
        # A factor of two margin covers accumulation rounding. The default
        # finite state is far below this range, so old arithmetic remains
        # bitwise exact with no new readout scan.
        safe = max(abs(lo), abs(hi)) <= torch.finfo(candidate.dtype).max / (2 * max(2, bank.num_scales))
        return (alphas, candidate), safe
    return alphas, candidate


def _temporal_mean(state: torch.Tensor, *, safe: bool = False) -> torch.Tensor:
    """Preserve finite historical means; repair only overflowed reductions."""
    result = state.mean(0)
    if safe:
        return result
    finite_state = torch.isfinite(state).all()
    if bool(finite_state & torch.isfinite(result).all()):
        return result
    if not bool(finite_state):
        raise ValueError("Temporal readout state must be finite")
    # Scaling by the maximum absolute value bounds each term in [-1,1]
    # even for FP64 (where merely widening the accumulator is impossible).
    # The result's exact magnitude cannot exceed the largest input.
    scale = state.abs().amax(0)
    divisor = torch.where(scale > 0, scale, torch.ones_like(scale))
    stable = (state / divisor).mean(0).clamp(-1.0, 1.0) * scale
    result = torch.where(torch.isfinite(result), result, stable)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Temporal mean must remain finite")
    return result


def _temporal_time_cells(state: torch.Tensor, *, safe: bool = False) -> torch.Tensor:
    """Stable nonperiodic lateral half-sum without losing finite positive events."""
    left = torch.cat((state[:1], state[:-1]), dim=0)
    right = torch.cat((state[1:], state[-1:]), dim=0)
    neighbor_sum = left + right
    average = 0.5 * neighbor_sum
    if not safe:
        # Only an unrepresentable intermediate half-sum uses split scaling;
        # preserve ordinary/subnormal signed-zero rounding on all other cells.
        average = torch.where(torch.isfinite(neighbor_sum), average,
                              0.5 * left + 0.5 * right)
    cells = torch.relu(state - average)
    if not safe and not bool(torch.isfinite(state).all() & torch.isfinite(cells).all()):
        raise ValueError("Temporal time-cell readout must remain finite")
    return cells


def _temporal_readouts(state: torch.Tensor, *, safe: bool = False):
    """Prepare all native outputs against the same candidate physical state."""
    return (_temporal_time_cells(state, safe=safe),
            _temporal_mean(state, safe=safe),
            _temporal_mean(state[state.shape[0] // 2:], safe=safe))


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
        return _temporal_mean(state[k0:])

    def time_cells(self) -> torch.Tensor:
        """Разностный фильтр на упорядоченной, непериодической оси tau."""
        state = self._require_state()
        # The timescale axis is ordered, not periodic: extend its endpoints.
        return _temporal_time_cells(state)
