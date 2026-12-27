"""Exact closed-form receptor adaptation, multiscale traces, and conservative transport.

Adapted as standalone, strictly opt-in mathematical primitives from the isolated
reference designs in ``research/zano-neurodynamics`` (commits ``426958b`` & ``5c5295f``):
- ``exact_held_input_step``: unconditional closed-form solution under piecewise-constant
  drive (eliminates Euler overshoot/instability when cold-state tiles wake after large dt).
- ``multiscale_trace_step``: exact bank of exponential traces across multiple timescales.
- ``conservative_graph_step``: symmetric diffusive transport guaranteeing exact mass
  conservation and nonnegativity without hidden sinks or sources.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch


def exact_held_input_step(
    state: torch.Tensor,
    drive: torch.Tensor,
    *,
    tau_on_ms: float = 20.0,
    tau_off_ms: float = 100.0,
    dt_ms: float = 1.0,
) -> torch.Tensor:
    """Exact solution of ``ds/dt = drive*(1 - s)/tau_on - s/tau_off`` for held ``drive >= 0``.

    For ``alpha = drive/tau_on + 1/tau_off > 0``:
      ``s_inf = (drive/tau_on) / alpha``
      ``s(t+dt) = s_inf + (s(t) - s_inf) * exp(-alpha * dt)``
    Unconditionally stable and bounded in ``[0, 1]`` for any ``dt_ms >= 0``.
    """
    if (not math.isfinite(tau_on_ms) or tau_on_ms <= 0.0
            or not math.isfinite(tau_off_ms) or tau_off_ms <= 0.0
            or not math.isfinite(dt_ms) or dt_ms < 0.0):
        raise ValueError("tau_on_ms and tau_off_ms must be positive finite; dt_ms >= 0 finite")
    if not torch.is_tensor(state) or not torch.is_tensor(drive) or state.shape != drive.shape:
        raise ValueError("state and drive must be tensors with identical shape")
    s = state.float()
    d = drive.to(device=s.device, dtype=torch.float32)
    if not bool(torch.isfinite(s).all()) or not bool(torch.isfinite(d).all()):
        raise ValueError("state and drive must be finite")
    if bool((d < 0.0).any()):
        raise ValueError("drive must be nonnegative for receptor activation")
    if dt_ms == 0.0:
        return s.clamp(0.0, 1.0).to(dtype=state.dtype)

    k_on = d / float(tau_on_ms)
    alpha = k_on + (1.0 / float(tau_off_ms))
    s_inf = k_on / alpha
    decay = torch.exp(-alpha * float(dt_ms))
    updated = s_inf + (s.clamp(0.0, 1.0) - s_inf) * decay
    return updated.clamp(0.0, 1.0).to(dtype=state.dtype)


def multiscale_trace_step(
    traces: torch.Tensor,
    impulse: torch.Tensor,
    taus_ms: Sequence[float],
    *,
    dt_ms: float = 1.0,
) -> torch.Tensor:
    """Exact multi-timescale exponential trace bank ``[K, ...]``."""
    if not taus_ms:
        raise ValueError("taus_ms must be non-empty")
    if not math.isfinite(dt_ms) or dt_ms < 0.0:
        raise ValueError("dt_ms must be finite and nonnegative")
    tau_vals = [float(t) for t in taus_ms]
    if any((not math.isfinite(t)) or t <= 0.0 for t in tau_vals):
        raise ValueError("All taus_ms must be finite and positive")
    if traces.ndim < 1 or traces.shape[0] != len(tau_vals):
        raise ValueError("traces leading dimension must match len(taus_ms)")
    if traces.shape[1:] != impulse.shape:
        raise ValueError("impulse shape must match traces.shape[1:]")
    tau_t = torch.tensor(tau_vals, device=traces.device, dtype=torch.float64)
    view_shape = (len(tau_vals),) + (1,) * impulse.ndim
    decay = torch.exp(-float(dt_ms) / tau_t).view(view_shape)
    out = traces.to(dtype=torch.float64) * decay + impulse.to(device=traces.device, dtype=torch.float64).unsqueeze(0)
    return out.to(dtype=traces.dtype)


def conservative_graph_step(
    mass: torch.Tensor,
    conductance: torch.Tensor,
    *,
    dt_ms: float = 1.0,
    substeps: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Mass-conserving symmetric graph diffusion ``dm/dt = -L m`` in float64.

    Enforces symmetry, zero diagonal, nonnegative conductances, and automatic
    explicit Euler substepping so ``max_degree * dt_sub <= 0.5`` (guarantees
    positivity and exact total-mass conservation without silent clipping).
    """
    if not math.isfinite(dt_ms) or dt_ms < 0.0:
        raise ValueError("dt_ms must be finite and nonnegative")
    m = mass.detach().to(dtype=torch.float64).reshape(-1).clone()
    g = conductance.detach().to(device=m.device, dtype=torch.float64)
    n = m.numel()
    if g.shape != (n, n):
        raise ValueError("conductance must have shape [N, N] matching mass")
    if not bool(torch.isfinite(m).all()) or not bool(torch.isfinite(g).all()):
        raise ValueError("mass and conductance must be finite")
    if bool((m < 0.0).any()) or bool((g < 0.0).any()):
        raise ValueError("mass and conductance must be nonnegative")
    g_sym = 0.5 * (g + g.t())
    g_sym.fill_diagonal_(0.0)
    deg = g_sym.sum(dim=1)
    lap = torch.diag(deg) - g_sym
    total_before = float(m.sum().item())
    max_deg = float(deg.max().item()) if n > 0 else 0.0
    if dt_ms == 0.0 or max_deg == 0.0:
        return m.to(dtype=mass.dtype), {
            "total_before": total_before,
            "total_after": total_before,
            "mass_drift": 0.0,
            "substeps": 0.0,
        }
    auto_steps = max(1, int(math.ceil(2.0 * max_deg * float(dt_ms))))
    n_steps = auto_steps if substeps is None else max(auto_steps, int(substeps))
    dt_sub = float(dt_ms) / float(n_steps)
    for _ in range(n_steps):
        m = m - dt_sub * (lap @ m)
    total_after = float(m.sum().item())
    return m.to(dtype=mass.dtype), {
        "total_before": total_before,
        "total_after": total_after,
        "mass_drift": abs(total_after - total_before),
        "substeps": float(n_steps),
    }
