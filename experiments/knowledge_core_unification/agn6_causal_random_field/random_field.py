"""AGN-6 opt-in, addressable physical randomness. No native state mutation.

Philox4x32-10 with a bijective 128-bit counter address per 64-bit owner
seed. A counter block contains four 32-bit words. Its layout is
(block_index, clock_low, clock_high, stream<<24 | zone).
The flattened within-zone neuron index is stable only for a fixed owner
layout. Changing topology/batch layout requires a new owner seed or
explicit migration; this policy must not silently reinterpret checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
import hashlib
import math
from statistics import NormalDist
import numpy as np

MASK = 0xffffffff
M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85
VERSION = "agn6-philox4x32-10-q16-v1"
TABLE_SHA = "1cfbba1e07e34386a57626f82aeb43e6ed54ba70a3ea6b7d964dc66a841074a8"


class Stream(IntEnum):
    BACKGROUND = 1
    SOMATIC_OU = 2
    SYNAPTIC_RELEASE_RESERVED = 3  # no stochastic release hook admitted


def _uint(name, value, bits):
    if type(value) is not int or not 0 <= value < 1 << bits:
        raise ValueError(f"{name} must be uint{bits}")
    return value


def mulhilo(x, m):
    # All signed int64 intermediates < 2**49, no overflowing multiply.
    lo = x * (m & 0xffff)
    hi = x * (m >> 16)
    t = lo + ((hi & 0xffff) << 16)
    return ((hi >> 16) + (t >> 32)) & MASK, t & MASK


def philox(c0, c1, c2, c3, k0, k1):
    for _ in range(10):
        h0, l0 = mulhilo(c0, M0)
        h1, l1 = mulhilo(c2, M1)
        c0, c1, c2, c3 = (h1 ^ c1 ^ k0), l1, (h0 ^ c3 ^ k1), l0
        k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
    return c0, c1, c2, c3


def address(stream, zone, tick, block):
    if not isinstance(stream, Stream):
        raise ValueError("explicit Stream required")
    _uint("zone", zone, 24)
    _uint("tick", tick, 64)
    _uint("block", block, 32)
    return block, tick & MASK, tick >> 32, (int(stream) << 24) | zone


@lru_cache(maxsize=1)
def quantile_table():
    # Fixed symmetric midpoint inverse-CDF Table, fp32. This is a discrete
    # approximation, not the native continuous normal sampler.
    q = np.empty(1 << 16, np.float32)
    normal = NormalDist()
    for i in range(len(q) // 2):
        q[i] = normal.inv_cdf((i + 0.5) / len(q))
    q[len(q)//2:] = -q[:len(q)//2][::-1]
    if hashlib.sha256(q.astype("<f4", copy=False).tobytes()).hexdigest() != TABLE_SHA:
        raise RuntimeError("normal table differs from pinned v1 artifact")
    q.flags.writeable = False
    return q


def table_sha():
    return hashlib.sha256(quantile_table().astype("<f4", copy=False).tobytes()).hexdigest()


@dataclass(frozen=True)
class Field:
    root_seed: int

    def __post_init__(self):
        _uint("owner root_seed", self.root_seed, 64)

    def state(self):
        return {"version": VERSION, "root_seed": str(self.root_seed),
                "normal_table_sha256": table_sha()}

    @classmethod
    def from_state(cls, state):
        if not isinstance(state, dict) or set(state) != {"version", "root_seed", "normal_table_sha256"}:
            raise ValueError("unknown field state schema")
        if state["version"] != VERSION or state["normal_table_sha256"] != table_sha():
            raise ValueError("field/table version mismatch")
        if type(state["root_seed"]) is not str:
            raise ValueError("canonical unsigned decimal seed required")
        try:
            f = cls(int(state["root_seed"]))
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid field seed") from exc
        if f.state() != state:
            raise ValueError("noncanonical field state")
        return f

    def words(self, shape, stream, zone, tick, *, offset=0, device=None):
        shape = tuple(shape)
        if not shape or any(type(s) is not int or s < 0 for s in shape):
            raise ValueError("nonnegative integer shape required")
        n = math.prod(shape)
        _uint("offset", offset, 34)
        if offset + n > 1 << 34:
            raise ValueError("counter span overflow")
        start = offset // 4
        stop = (offset + n + 3) // 4 if n else start
        _, t0, t1, domain = address(stream, zone, tick, start)

        if device is None:
            c0 = np.arange(start, stop, dtype=np.int64)
            stack = lambda rows: np.stack(rows, axis=1)
        else:
            import torch
            c0 = torch.arange(start, stop, dtype=torch.int64, device=device)
            stack = lambda rows: torch.stack(rows, dim=1)
        # Broadcast scalar lanes without materializing another full input copy.
        zero = c0 * 0
        rows = philox(c0, zero + t0, zero + t1, zero + domain,
                      self.root_seed & MASK, self.root_seed >> 32)
        return stack(rows).reshape(-1)[offset % 4:offset % 4 + n].reshape(shape)

    def uniform(self, shape, stream, zone, tick, *, offset=0, device=None):
        w = self.words(shape, stream, zone, tick, offset=offset, device=device) >> 8
        if device is None:
            return w.astype(np.float32) * np.float32(2**-24)
        import torch
        return w.to(torch.float32) * (2**-24)

    def normal(self, shape, stream, zone, tick, *, offset=0, device=None, table=None):
        # Caller may cache exactly the immutable, digest-checked table on GPU.
        w = self.words(shape, stream, zone, tick, offset=offset, device=device) >> 16
        if device is None:
            return quantile_table()[w]
        import torch
        if table is None:
            table = torch.from_numpy(quantile_table().copy()).to(device)
        if table.shape != (1 << 16,) or table.dtype != torch.float32 or table.device != w.device:
            raise ValueError("incompatible normal table")
        return table[w]
