"""Bit-packed ring buffer for heterogeneous inter-column axonal delays.

Stores binary cortical events as packed ``uint8`` bits (128 KiB for
``64 ticks x 16 zones x 1024 neurons`` vs 4 MiB FP32 dense). Distinguishes
unobserved pre-history from observed silence and enforces strictly increasing
physical ticks. Opt-in only; default MoE wiring stays on one-tick delivery.
"""
from __future__ import annotations

import torch


class BitPackedDelayRing:
    """Compact circular delay buffer keyed by physical integer ticks."""

    def __init__(self, n_zones: int, n_population: int, max_delay: int = 16,
                 *, device: torch.device | str = "cpu"):
        for name, val in (("n_zones", n_zones), ("n_population", n_population), ("max_delay", max_delay)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.n_zones = n_zones
        self.n_population = n_population
        self.max_delay = max_delay
        self._slots = max_delay + 1
        self._n_bytes = (n_population + 7) // 8
        self._device = torch.device(device)
        self._buffer = torch.zeros(
            (self._slots, n_zones, self._n_bytes), dtype=torch.uint8, device=self._device
        )
        self._slot_tick = [-1] * self._slots
        self._last_tick = -1

    @property
    def storage_bytes(self) -> int:
        return int(self._buffer.numel() * self._buffer.element_size())

    def _pack_zone(self, spikes: torch.Tensor) -> torch.Tensor:
        flat = (spikes.detach().reshape(-1) > 0).to(dtype=torch.uint8, device=self._device)
        if flat.numel() != self.n_population:
            raise ValueError(f"Expected {self.n_population} neurons, got {flat.numel()}")
        pad = self._n_bytes * 8 - self.n_population
        if pad:
            flat = torch.cat((flat, torch.zeros(pad, dtype=torch.uint8, device=self._device)))
        bits = flat.view(self._n_bytes, 8)
        weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=self._device)
        return (bits * weights).sum(dim=1).to(torch.uint8)

    def _unpack_zone(self, packed: torch.Tensor, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
        bits = ((packed.unsqueeze(1) >> shifts) & 1).reshape(-1)[:self.n_population]
        return bits.to(device=device, dtype=dtype)

    def push_tick(self, tick_id: int, spikes_by_zone: dict[int, torch.Tensor]) -> None:
        if isinstance(tick_id, bool) or not isinstance(tick_id, int) or tick_id < 0:
            raise ValueError("tick_id must be a nonnegative integer")
        if tick_id <= self._last_tick:
            raise ValueError(f"Delay ring tick must advance: {tick_id} <= {self._last_tick}")
        slot = tick_id % self._slots
        self._buffer[slot].zero_()
        for cid, spikes in spikes_by_zone.items():
            if isinstance(cid, bool) or not isinstance(cid, int) or not 0 <= cid < self.n_zones:
                raise ValueError(f"Invalid zone id: {cid!r}")
            self._buffer[slot, cid].copy_(self._pack_zone(spikes))
        self._slot_tick[slot] = tick_id
        self._last_tick = tick_id

    def read_delayed(self, current_tick: int, src_zone: int, delay_ticks: int, *,
                     dtype: torch.dtype = torch.float32,
                     device: torch.device | str | None = None) -> tuple[torch.Tensor | None, bool]:
        """Return ``(spikes[1, P], observed)`` for ``current_tick - delay_ticks``."""
        if isinstance(current_tick, bool) or not isinstance(current_tick, int) or current_tick < 0:
            raise ValueError("current_tick must be a nonnegative integer")
        if isinstance(src_zone, bool) or not isinstance(src_zone, int) or not 0 <= src_zone < self.n_zones:
            raise ValueError(f"Invalid src_zone: {src_zone!r}")
        if isinstance(delay_ticks, bool) or not isinstance(delay_ticks, int) or not 1 <= delay_ticks <= self.max_delay:
            raise ValueError(f"delay_ticks must lie in [1, {self.max_delay}]")
        target_tick = current_tick - delay_ticks
        if target_tick < 0:
            return None, False
        slot = target_tick % self._slots
        if self._slot_tick[slot] != target_tick:
            return None, False
        out_dev = self._device if device is None else torch.device(device)
        vec = self._unpack_zone(self._buffer[slot, src_zone], dtype=dtype, device=out_dev)
        return vec.unsqueeze(0), True

    def export_state(self) -> dict[str, object]:
        return {
            "n_zones": self.n_zones,
            "n_population": self.n_population,
            "max_delay": self.max_delay,
            "buffer": self._buffer.detach().cpu().clone(),
            "slot_tick": list(self._slot_tick),
            "last_tick": self._last_tick,
        }

    def load_state(self, state: dict[str, object]) -> None:
        if (state.get("n_zones") != self.n_zones
                or state.get("n_population") != self.n_population
                or state.get("max_delay") != self.max_delay):
            raise ValueError("Incompatible BitPackedDelayRing geometry")
        buf = state.get("buffer")
        slot_tick = state.get("slot_tick")
        last_tick = state.get("last_tick")
        if (not isinstance(buf, torch.Tensor) or buf.dtype != torch.uint8
                or tuple(buf.shape) != tuple(self._buffer.shape)
                or not isinstance(slot_tick, list) or len(slot_tick) != self._slots
                or isinstance(last_tick, bool) or not isinstance(last_tick, int) or last_tick < -1):
            raise ValueError("Invalid BitPackedDelayRing snapshot")
        self._buffer.copy_(buf.to(device=self._device))
        self._slot_tick = [int(t) for t in slot_tick]
        self._last_tick = int(last_tick)


def deterministic_edge_delay(src: int, dst: int, max_delay: int) -> int:
    """Stable heterogeneous axonal delay in ``[1, max_delay]`` from zone addresses."""
    if max_delay < 1:
        raise ValueError("max_delay must be >= 1")
    return 1 + ((int(src) * 7 + int(dst) * 13 + 3) % max_delay)
