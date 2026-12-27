"""Opt-in torch.compile wrappers for static, telemetry-free CUDA subgraphs.

Never runs compilation by default and never triggers compilation on CPU so CI
and laptop runs stay deterministic and lightweight. On any compiler or runtime
error, falls back cleanly to eager execution and records ``fallback_reason``
explicitly (no silent failure).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch


@dataclass
class CompiledKernelHandle:
    """Transparent execution handle reporting whether compilation is active."""

    name: str
    eager_fn: Callable
    compiled_fn: Optional[Callable]
    backend: str
    mode: Optional[str]
    fallback_reason: Optional[str] = None
    runtime_fallbacks: int = 0

    def __call__(self, *args, **kwargs):
        if self.compiled_fn is not None:
            try:
                return self.compiled_fn(*args, **kwargs)
            except Exception as exc:
                self.runtime_fallbacks += 1
                self.fallback_reason = f"runtime_error:{type(exc).__name__}: {exc}"
                self.compiled_fn = None
                self.backend = "eager"
        return self.eager_fn(*args, **kwargs)

    def metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "backend": self.backend,
            "mode": self.mode,
            "fallback_reason": self.fallback_reason,
            "runtime_fallbacks": self.runtime_fallbacks,
        }


def _wrap_cuda_subgraph(
    name: str,
    fn: Callable,
    *,
    enabled: bool = False,
    device: Optional[torch.device | str] = None,
    mode: str = "reduce-overhead",
    dynamic: bool = False,
) -> CompiledKernelHandle:
    if not callable(fn):
        raise TypeError("fn must be callable")
    if not enabled:
        return CompiledKernelHandle(name, fn, None, "eager", None, "disabled_opt_in")
    dev_type = torch.device(device).type if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    if dev_type != "cuda" or not torch.cuda.is_available():
        return CompiledKernelHandle(name, fn, None, "eager", None, f"cuda_unavailable:{dev_type}")
    compile_api = getattr(torch, "compile", None)
    if not callable(compile_api):
        return CompiledKernelHandle(name, fn, None, "eager", None, "torch_compile_missing")
    try:
        compiled = compile_api(fn, mode=mode, dynamic=dynamic)
    except Exception as exc:
        return CompiledKernelHandle(name, fn, None, "eager", mode, f"compile_error:{type(exc).__name__}: {exc}")
    return CompiledKernelHandle(name, fn, compiled, "compiled", mode, None)


def _dense_drive_eager(spikes: torch.Tensor, w_slow: torch.Tensor, w_fast: torch.Tensor,
                       u_syn: torch.Tensor, mask: torch.Tensor, fast_scale: float = 1.0) -> torch.Tensor:
    eff = (w_slow + fast_scale * w_fast) * mask
    return (spikes * u_syn) @ eff.t()


def compile_dense_drive_fn(
    *,
    enabled: bool = False,
    device: Optional[torch.device | str] = None,
    mode: str = "reduce-overhead",
) -> CompiledKernelHandle:
    """Return a handle computing ``((spikes * u_syn) @ ((w_slow + s*w_fast) * mask).T)``."""
    return _wrap_cuda_subgraph("dense_drive", _dense_drive_eager, enabled=enabled, device=device, mode=mode)


def _mesh_integrate_eager(winner: torch.Tensor, recurrent: torch.Tensor,
                          alpha_t: float, clamp_max: float = 2.0) -> torch.Tensor:
    fired = (winner > 0.0).to(winner.dtype)
    blended = ((1.0 - alpha_t) * recurrent + alpha_t * winner).clamp(0.0, clamp_max)
    return fired * blended + (1.0 - fired) * recurrent.clamp(0.0, clamp_max)


def compile_mesh_integrate_fn(
    *,
    enabled: bool = False,
    device: Optional[torch.device | str] = None,
    mode: str = "reduce-overhead",
) -> CompiledKernelHandle:
    """Return a handle computing telemetry-free gated NeuroMesh integration."""
    return _wrap_cuda_subgraph("mesh_integrate", _mesh_integrate_eager, enabled=enabled, device=device, mode=mode)
