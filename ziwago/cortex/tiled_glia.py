"""Tiled astrocytic glial control (ACL), blueprint §3.4 / PHY-GLIA-002.

One astrocyte per tile of neurons. Fixes the defects of the legacy microdomain:
a single exponential relaxation (measured tau == tau_C, no hidden second decay),
drive normalized by tile size, a conservative normalized diffusion laplacian with
a stability-limited step, and a bounded sigmoid gate applied at one declared point.
The cumulative integral G is *exposure*, not learnedness. PNN closure (HARD)
requires an external readiness signal (DCC, pending) and retention, and a plastic
tile quota forbids global freezing; tiles can be reopened addressably (ChABC).
Modes: off (gate bypassed), phantom (state computed, gate neutral), on (active).
"""
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Dict, Optional, Sequence

import torch

from ._development_clock import advance_elapsed


class TiledGlialControl:
    PLASTIC, SOFT, HARD = 0, 1, 2

    def __init__(self, n_tiles: int, tile_size: int = 16, tau_c: float = 2500.0,
                 rho: float = 0.05, diffusion: float = 0.1, mu_c: float = 0.2,
                 sigma_c: float = 0.15, k_g: float = 4.0, beta_g: float = -1.0,
                 theta1: float = 50.0, theta2: float = 250.0,
                 readiness_threshold: float = 0.5, min_plastic_fraction: float = 0.25,
                 mode: str = "on"):
        if (isinstance(n_tiles, bool) or not isinstance(n_tiles, Integral) or n_tiles <= 0
                or isinstance(tile_size, bool) or not isinstance(tile_size, Integral) or tile_size <= 0
                or not math.isfinite(tau_c) or tau_c <= 0
                or not math.isfinite(rho) or rho < 0 or not math.isfinite(diffusion) or diffusion < 0
                or not all(math.isfinite(x) for x in (mu_c, k_g, beta_g))
                or not math.isfinite(sigma_c) or sigma_c <= 0
                or not math.isfinite(theta1) or theta1 < 0 or not math.isfinite(theta2) or theta2 <= theta1
                or not 0 <= readiness_threshold <= 1 or not 0 <= min_plastic_fraction <= 1
                or mode not in ("off", "phantom", "on")):
            raise ValueError("invalid tiled glial configuration")
        self.n_tiles = int(n_tiles)
        self.tile_size = int(tile_size)
        self.tau_c = float(tau_c)
        self.rho = float(rho)
        self.diffusion = float(diffusion)
        self.mu_c, self.sigma_c, self.k_g, self.beta_g = float(mu_c), float(sigma_c), float(k_g), float(beta_g)
        self.theta1, self.theta2 = float(theta1), float(theta2)
        self.readiness_threshold = float(readiness_threshold)
        self.min_plastic_fraction = float(min_plastic_fraction)
        self.mode = mode
        self.C = torch.zeros(self.n_tiles, dtype=torch.float32)
        self.G = torch.zeros(self.n_tiles, dtype=torch.float32)
        self.age = torch.zeros(self.n_tiles, dtype=torch.float32)
        self.state = torch.zeros(self.n_tiles, dtype=torch.long)

    def reaction_target(self, mean_spikes: torch.Tensor, iota: float = 0.0) -> torch.Tensor:
        return (self.rho * mean_spikes + float(iota)).clamp_min(0.0)

    def reaction(self, C: torch.Tensor, target: torch.Tensor, dt: float) -> torch.Tensor:
        ratio = float(dt) / self.tau_c
        dtype = torch.result_type(C, target)
        # If the held-target decay rounds to exactly one at the arithmetic
        # dtype, the ordinary subtractive form can erase every small physical
        # update indefinitely (including a representable rise from C=0).
        # Evaluate the identical analytic law with a stable source coefficient
        # only in that precision-exhausted regime. No change to ordinary
        # reaction rounding, diffusion, gate, exposure or phase semantics.
        if dtype.is_floating_point:
            eps = torch.finfo(dtype).eps
            if 0.0 < ratio <= eps / 2.0:
                alpha = -math.expm1(-ratio)
                if alpha <= eps / 4.0:
                    # Respect the legacy tensor arithmetic dtype, including
                    # zero-dimensional mixed-dtype operands. Narrow a scalar
                    # exactly as the native expression would before widening
                    # the precision-exhausted arithmetic itself.
                    c64 = C.to(dtype=dtype).double()
                    t64 = target.to(dtype=dtype).double()
                    return (c64 + (t64 - c64) * alpha).to(dtype=dtype)
        return target + (C - target) * math.exp(-ratio)

    def diffuse(self, C: torch.Tensor, alpha: float) -> torch.Tensor:
        a = max(0.0, min(0.5, float(alpha)))
        if self.n_tiles <= 2 or a == 0.0:
            return C.clone()
        lap = 0.5 * (torch.roll(C, 1, 0) + torch.roll(C, -1, 0)) - C
        return C + a * lap

    def gate_from_calcium(self, C: torch.Tensor) -> torch.Tensor:
        x = self.k_g * (C - self.mu_c) / self.sigma_c + self.beta_g
        return torch.sigmoid(x)

    def _tile_mean(self, spikes: torch.Tensor) -> torch.Tensor:
        if spikes.shape == (self.n_tiles, self.tile_size):
            return spikes.mean(dim=1)
        if spikes.numel() == self.n_tiles * self.tile_size:
            return spikes.reshape(self.n_tiles, self.tile_size).mean(dim=1)
        raise ValueError("spikes must align with n_tiles * tile_size")

    def _readiness(self, readiness: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
        if readiness is None:
            return torch.zeros(self.n_tiles, dtype=torch.float32, device=device)
        raw = torch.as_tensor(readiness)
        if raw.shape != (self.n_tiles,) or raw.is_complex() or raw.dtype == torch.bool \
                or raw.layout != torch.strided:
            raise ValueError("readiness must be a dense real vector of n_tiles values")
        r = raw.to(device=device, dtype=torch.float32)
        if not bool((torch.isfinite(r) & (r >= 0.0) & (r <= 1.0)).all()):
            raise ValueError("readiness must be finite and in [0, 1]")
        return r

    def _state_on(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name).to(device=device)
                     for name in ("C", "G", "age", "state"))

    def step(self, spikes: torch.Tensor, dt: float, awake: bool = True,
             iota: float = 0.0, readiness: Optional[torch.Tensor] = None,
             retention_ok: bool = True) -> torch.Tensor:
        if isinstance(dt, bool) or not isinstance(dt, Real) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if self.mode == "off":
            return torch.ones(self.n_tiles, dtype=torch.float32, device=spikes.device)
        if type(awake) is not bool or type(retention_ok) is not bool:
            raise TypeError("awake and retention_ok must be bool")
        if isinstance(iota, bool) or not isinstance(iota, Real) or not math.isfinite(iota):
            raise ValueError("iota must be finite")
        if not isinstance(spikes, torch.Tensor) or not spikes.is_floating_point() \
                or spikes.layout != torch.strided:
            raise ValueError("spikes must be a dense floating tensor")
        # Readout drive is a positive NMDA magnitude, not a Bernoulli spike;
        # values above one are legitimate. Reject invalid evidence before writes.
        if not bool((torch.isfinite(spikes) & (spikes >= 0)).all()):
            raise ValueError("spikes must be finite and nonnegative")
        mean_spikes = self._tile_mean(spikes)
        r = self._readiness(readiness, spikes.device) if awake else None
        C, G, age, state = self._state_on(spikes.device)
        # Materialize the entire transition before publishing any field. A
        # malformed readiness, overflow, or device error cannot leave a partial
        # physical tick, including after an initial CPU->CUDA migration.
        target = self.reaction_target(mean_spikes, iota)
        C = self.diffuse(self.reaction(C, target, dt), self.diffusion).clamp_min(0.0)
        gate = self.gate_from_calcium(C)
        if awake:
            G = G + C * float(dt)
            age = advance_elapsed(age, float(dt))
            state = self._next_states(G, state, r, retention_ok)
        if not bool((torch.isfinite(C).all() & torch.isfinite(G).all() &
                     torch.isfinite(gate).all())):
            raise ValueError("glial transition must be finite")
        self.C, self.G, self.age, self.state = C, G, age, state
        if self.mode == "phantom":
            return torch.ones(self.n_tiles, dtype=torch.float32, device=spikes.device)
        return gate

    def _next_states(self, G: torch.Tensor, state: torch.Tensor,
                     r: torch.Tensor, retention_ok: bool) -> torch.Tensor:
        hard = (G >= self.theta2) & (r >= self.readiness_threshold) & retention_ok
        soft = (G >= self.theta1) & ~hard
        new_state = state.clone()
        new_state[soft] = self.SOFT
        new_state[hard] = self.HARD
        n_min_plastic = math.ceil(self.min_plastic_fraction * self.n_tiles)
        plastic = new_state == self.PLASTIC
        deficit = n_min_plastic - int(plastic.sum())
        if deficit > 0:
            nonplastic = (~plastic).nonzero().flatten()
            order = nonplastic[torch.argsort(G[nonplastic])]
            new_state[order[:deficit]] = self.PLASTIC
        return new_state

    def update_states(self, readiness: Optional[torch.Tensor], retention_ok: bool) -> None:
        if type(retention_ok) is not bool:
            raise TypeError("retention_ok must be bool")
        r = self._readiness(readiness, self.G.device)
        self.state = self._next_states(self.G, self.state, r, retention_ok)

    def reopen(self, indices: Sequence[int]) -> int:
        values = list(indices)
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in values):
            raise TypeError("tile indices must be integers")
        if any(i < 0 or i >= self.n_tiles for i in values):
            raise ValueError("tile index out of range")
        idx = torch.tensor(sorted(set(values)), dtype=torch.long, device=self.state.device)
        self.G[idx.to(device=self.G.device)] = 0.0
        self.state[idx] = self.PLASTIC
        return int(idx.numel())

    def telemetry(self) -> Dict[str, object]:
        return {
            "n_tiles": self.n_tiles, "tile_size": self.tile_size, "mode": self.mode,
            "tau_c": self.tau_c, "mean_C": float(self.C.mean()), "max_C": float(self.C.max()),
            "mean_G": float(self.G.mean()), "max_G": float(self.G.max()),
            "plastic_tiles": int((self.state == self.PLASTIC).sum()),
            "soft_tiles": int((self.state == self.SOFT).sum()),
            "hard_tiles": int((self.state == self.HARD).sum()),
        }

    def export_state_dict(self) -> Dict[str, object]:
        return {
            "n_tiles": self.n_tiles, "tile_size": self.tile_size, "tau_c": self.tau_c,
            "rho": self.rho, "diffusion": self.diffusion, "mu_c": self.mu_c,
            "sigma_c": self.sigma_c, "k_g": self.k_g, "beta_g": self.beta_g,
            "theta1": self.theta1, "theta2": self.theta2,
            "readiness_threshold": self.readiness_threshold,
            "min_plastic_fraction": self.min_plastic_fraction, "mode": self.mode,
            "C": self.C.clone(), "G": self.G.clone(), "age": self.age.clone(),
            "state": self.state.clone(),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        loaded = type(self)(
            state["n_tiles"], state["tile_size"], float(state["tau_c"]),
            float(state["rho"]), float(state["diffusion"]), float(state["mu_c"]),
            float(state["sigma_c"]), float(state["k_g"]), float(state["beta_g"]),
            float(state["theta1"]), float(state["theta2"]),
            float(state["readiness_threshold"]), float(state["min_plastic_fraction"]),
            str(state["mode"]))
        for name in ("C", "G", "age", "state"):
            tensor = torch.as_tensor(state[name]).clone()
            if tensor.shape != (loaded.n_tiles,) or tensor.layout != torch.strided:
                raise ValueError(f"glial {name} shape/layout mismatch")
            if name == "state":
                if tensor.dtype != torch.long or not bool(((tensor >= self.PLASTIC) &
                                                           (tensor <= self.HARD)).all()):
                    raise ValueError("glial state must contain valid integer states")
            elif not tensor.is_floating_point() or not bool((torch.isfinite(tensor) & (tensor >= 0)).all()):
                raise ValueError(f"glial {name} must be finite nonnegative floating data")
            setattr(loaded, name, tensor)
        if len({loaded.C.device, loaded.G.device, loaded.age.device, loaded.state.device}) != 1:
            raise ValueError("glial state tensors must share a device")
        self.__dict__.update(loaded.__dict__)
