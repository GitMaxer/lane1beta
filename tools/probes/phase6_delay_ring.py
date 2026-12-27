"""Detached Phase 6 exact binary delay storage; no native owner is attached.

Derived from PR #19 d294eca. One single-sample cortical raster per zone and
physical tick. A missing zone is unknown, not observed silence. Ordinary
validation failures leave the complete ring unchanged. Device execution errors
and concurrent owners are outside this single-threaded reference contract.
"""
from __future__ import annotations

import torch

_BINARY_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32,
                  torch.int64, torch.float16, torch.bfloat16, torch.float32,
                  torch.float64)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


class BitPackedDelayRing:
    """Absolute-tick ring, with per-zone observation identity and strict snapshots."""

    def __init__(self, n_zones: int, n_population: int, max_delay: int = 16,
                 *, device: torch.device | str = "cpu"):
        self.n_zones = _integer(n_zones, 'n_zones', 1)
        self.n_population = _integer(n_population, 'n_population', 1)
        self.max_delay = _integer(max_delay, 'max_delay', 1)
        self._slots = max_delay + 1
        self._n_bytes = (n_population + 7) // 8
        self._buffer = torch.zeros(self._slots, n_zones, self._n_bytes,
                                   dtype=torch.uint8, device=device)
        self._device = self._buffer.device
        self._slot_tick = [-1] * self._slots
        self._observed = [[False] * n_zones for _ in range(self._slots)]
        self._last_tick = -1
        self._weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128],
                                     dtype=torch.uint8, device=self._device)
        self._shifts = torch.arange(8, dtype=torch.uint8, device=self._device)

    @property
    def storage_bytes(self):
        """Packed spike payload only; excludes observation/tick metadata."""
        return self._buffer.numel() * self._buffer.element_size()

    def _zone(self, zone):
        if _integer(zone, 'zone') >= self.n_zones:
            raise ValueError('zone outside ring geometry')
        return zone

    @torch.no_grad()
    def push_tick(self, tick_id: int, spikes_by_zone: dict[int, torch.Tensor]):
        _integer(tick_id, 'tick_id')
        if tick_id <= self._last_tick:
            raise ValueError('physical tick must advance')
        if type(spikes_by_zone) is not dict:
            raise ValueError('spikes_by_zone must be a dict')
        zones, rows = [], []
        for zone, spikes in spikes_by_zone.items():
            self._zone(zone)
            if (type(spikes) is not torch.Tensor or spikes.layout != torch.strided
                    or spikes.dtype not in _BINARY_DTYPES
                    or tuple(spikes.shape) not in ((self.n_population,), (1, self.n_population))):
                raise ValueError('expected one binary raster [P] or [1,P] per observed zone')
            zones.append(zone)
            rows.append(spikes.detach().reshape(-1).to(device=self._device))
        # Validate before converting ANY data to bits or writing a retained slot.
        # Check each dtype before stacking so mixed integer/float values cannot
        # round into a falsely valid binary value.
        if rows and not bool(torch.stack([((r == 0) | (r == 1)).all()
                                           for r in rows]).all().item()):
            raise ValueError('event raster must contain exactly binary 0/1 values')
        staged = torch.zeros_like(self._buffer[0])
        observed = [False] * self.n_zones
        if rows:
            flat = torch.stack([row.to(torch.uint8) for row in rows])
            pad = self._n_bytes * 8 - self.n_population
            if pad:
                flat = torch.nn.functional.pad(flat, (0, pad))
            packed = (flat.reshape(len(rows), self._n_bytes, 8) * self._weights).sum(-1).to(torch.uint8)
            staged[zones] = packed
            for zone in zones:
                observed[zone] = True
        slot = tick_id % self._slots
        self._buffer[slot].copy_(staged)
        self._slot_tick[slot] = tick_id
        self._observed[slot] = observed
        self._last_tick = tick_id

    def read_delayed(self, current_tick: int, src_zone: int, delay_ticks: int, *,
                     dtype=torch.float32, device=None):
        """Return owned ``([1,P], True)`` or ``(None, False)`` for missing history."""
        _integer(current_tick, 'current_tick')
        self._zone(src_zone)
        if _integer(delay_ticks, 'delay_ticks', 1) > self.max_delay:
            raise ValueError('delay exceeds ring capacity')
        if dtype not in _BINARY_DTYPES:
            raise ValueError('unsupported event output dtype')
        target = current_tick - delay_ticks
        if target < max(0, self._last_tick - self.max_delay) or target > self._last_tick:
            return None, False
        slot = target % self._slots
        if self._slot_tick[slot] != target or not self._observed[slot][src_zone]:
            return None, False
        packed = self._buffer[slot, src_zone]
        bits = ((packed.unsqueeze(1) >> self._shifts) & 1).reshape(-1)[:self.n_population]
        return bits.to(device=self._device if device is None else device, dtype=dtype).unsqueeze(0), True

    def export_state(self):
        """Owned versioned snapshot; no alias to ring or caller tensors."""
        return {'schema': 2, 'n_zones': self.n_zones, 'n_population': self.n_population,
                'max_delay': self.max_delay, 'buffer': self._buffer.detach().cpu().clone(),
                'slot_tick': list(self._slot_tick), 'observed': [list(row) for row in self._observed],
                'last_tick': self._last_tick}

    @torch.no_grad()
    def load_state(self, state):
        """Validate complete geometry, chronology, metadata and padding before commit."""
        keys = {'schema', 'n_zones', 'n_population', 'max_delay', 'buffer',
                'slot_tick', 'observed', 'last_tick'}
        if type(state) is not dict or set(state) != keys:
            raise ValueError('invalid snapshot schema (v1 has ambiguous observation identity)')
        for key, expected in (('schema', 2), ('n_zones', self.n_zones),
                              ('n_population', self.n_population), ('max_delay', self.max_delay)):
            if _integer(state[key], key, 1) != expected:
                raise ValueError('incompatible delay ring geometry or schema')
        ticks, observed, buf = state['slot_tick'], state['observed'], state['buffer']
        last = _integer(state['last_tick'], 'last_tick', -1)
        if (type(ticks) is not list or len(ticks) != self._slots
                or type(observed) is not list or len(observed) != self._slots
                or type(buf) is not torch.Tensor or buf.layout != torch.strided
                or buf.dtype != torch.uint8 or tuple(buf.shape) != tuple(self._buffer.shape)):
            raise ValueError('invalid delay ring snapshot shape')
        for i, (tick, flags) in enumerate(zip(ticks, observed)):
            _integer(tick, 'slot_tick', -1)
            if (tick > last or (tick != -1 and tick % self._slots != i)
                    or type(flags) is not list or len(flags) != self.n_zones
                    or any(type(v) is not bool for v in flags) or (tick == -1 and any(flags))):
                raise ValueError('invalid snapshot chronology or observation identity')
        if max(ticks) != last:
            raise ValueError('snapshot last_tick has no matching slot')
        staged = buf.detach().to(self._device).clone()
        absent = torch.tensor(observed, dtype=torch.bool, device=self._device).logical_not()
        if bool(staged[absent].any().item()):
            raise ValueError('unobserved zone must not carry hidden events')
        if self.n_population % 8 and bool((staged[..., -1] >> (self.n_population % 8)).any().item()):
            raise ValueError('noncanonical padding bits')
        self._buffer.copy_(staged)
        self._slot_tick = list(ticks)
        self._observed = [list(row) for row in observed]
        self._last_tick = last


def deterministic_edge_delay(src: int, dst: int, max_delay: int) -> int:
    """Stable address-dependent delay in [1, max_delay], not learned physiology."""
    _integer(src, 'src'); _integer(dst, 'dst'); _integer(max_delay, 'max_delay', 1)
    return 1 + ((src * 7 + dst * 13 + 3) % max_delay)
