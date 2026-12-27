"""Opt-in multi-channel, role-segregated sensory bus (prevents 64D collapse).

Instead of summing query, order trace, previous token, BA44 syntax, episodic/CA3,
and dendritic readout into one unit-norm 64D vector, keeps every source in its
own orthogonal slot and assigns dedicated cortical column groups per channel.
Optionally applies entropy/resonance reliability weights per channel.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence
import torch
import torch.nn.functional as F

CANONICAL_CHANNELS: tuple[str, ...] = (
    "query",
    "order_trace",
    "prev_token",
    "ba44_syntax",
    "episodic_ca3",
    "dendritic_readout",
)


class MultiChannelSensoryBus:
    """Segregated ``[n_channels, width]`` sensory carrier mapped to zone groups."""

    def __init__(self, channels: Sequence[str] = CANONICAL_CHANNELS, *,
                 width: int = 64, n_zones: int = 16):
        names = tuple(channels)
        if not names or len(set(names)) != len(names):
            raise ValueError("channels must be nonempty and unique")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError("width must be a positive integer")
        if isinstance(n_zones, bool) or not isinstance(n_zones, int) or n_zones < 1:
            raise ValueError("n_zones must be a positive integer")
        self.channels = names
        self.width = width
        self.n_zones = n_zones
        self.zone_to_channel = tuple(i % len(names) for i in range(n_zones))

    def pack(
        self,
        sources: Mapping[str, torch.Tensor],
        *,
        reliability: Mapping[str, float] | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Pack source vectors into ``[n_channels, width]`` with zero cross-talk."""
        unknown = set(sources) - set(self.channels)
        if unknown:
            raise ValueError(f"Unknown sensory channels: {sorted(unknown)}")
        ref = next(iter(sources.values()), None)
        out_dev = (torch.device(device) if device is not None
                   else (ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu")))
        bus = torch.zeros((len(self.channels), self.width), dtype=torch.float32, device=out_dev)
        applied: dict[str, float] = {}
        for idx, name in enumerate(self.channels):
            vec = sources.get(name)
            if vec is None:
                applied[name] = 0.0
                continue
            t = vec.detach().to(device=out_dev, dtype=torch.float32).reshape(-1)
            if t.numel() != self.width or not bool(torch.isfinite(t).all()):
                raise ValueError(f"Channel {name!r} must be a finite {self.width}D vector")
            norm = float(t.norm().item())
            if norm <= 1e-12:
                applied[name] = 0.0
                continue
            weight = 1.0 if reliability is None else float(reliability.get(name, 1.0))
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"Channel {name!r} reliability weight must be finite and nonnegative")
            weight = min(2.0, weight)
            bus[idx] = F.normalize(t, p=2, dim=0) * weight
            applied[name] = weight
        return bus, applied

    def route_to_zones(self, bus: torch.Tensor) -> torch.Tensor:
        """Map ``[n_channels, width]`` to per-zone sensory drives ``[n_zones, width]``."""
        if tuple(bus.shape) != (len(self.channels), self.width):
            raise ValueError(f"Expected bus shape {(len(self.channels), self.width)}, got {tuple(bus.shape)}")
        idx = torch.tensor(self.zone_to_channel, dtype=torch.long, device=bus.device)
        return bus.index_select(0, idx)

    def collapse_diagnostics(self, bus: torch.Tensor) -> dict[str, float]:
        """Measure pairwise overlap and cancellation avoided by keeping channels separate."""
        norms = bus.norm(dim=1)
        active = norms > 1e-12
        n_active = int(active.sum().item())
        if n_active <= 1:
            return {"active_channels": float(n_active), "max_abs_cosine": 0.0, "cancellation_ratio": 1.0 if n_active == 1 else 0.0}
        unit = F.normalize(bus[active], p=2, dim=1)
        gram = (unit @ unit.T).abs()
        gram.fill_diagonal_(0.0)
        total_norm = float(norms[active].sum().item())
        summed_norm = float(bus[active].sum(dim=0).norm().item())
        return {
            "active_channels": float(n_active),
            "max_abs_cosine": float(gram.max().item()),
            "cancellation_ratio": summed_norm / max(total_norm, 1e-12),
        }
