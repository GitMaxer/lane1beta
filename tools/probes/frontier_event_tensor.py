"""Orthogonal role coordinates over the immutable 03.3.1 event bank.

Offline research utility. A slice is a single sparse event matrix. An edit
creates a local hypothetical slice sharing the identity bank. Nothing here
mutates a stored assertion, resolves a conflict, or sends a signal to Flat.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from tools.probes.frontier_sparse_events import Event, SparseEvents


@dataclass(frozen=True, eq=False)
class RoleSlice:
    """M = sum_r e_r outer x_ref[r] with canonical orthogonal role axes."""
    row: Event
    bank: SparseEvents = field(repr=False, compare=False)
    hypothetical: bool = False

    def __post_init__(self):
        if not self.row.eligible:
            raise ValueError("unavailable event")
        if any(self.bank.codes.get(k) is None for _, k in self.row.links):
            raise ValueError("unobserved identity")

    def read(self, role):
        """One-hot contraction returns the shared immutable coordinate vector."""
        return self.bank.codes[dict(self.row.links)[role]]

    def project(self, weights):
        """Compute M^T w only for the requested linear combination."""
        if not weights or not all(type(v) in (int, float) and math.isfinite(v)
                                  and abs(v) <= 1 for v in weights.values()):
            raise ValueError("finite role gates in [-1,1] required")
        links = dict(self.row.links)
        rows = [self.bank.codes[links[r]] for r in weights]
        return tuple(math.fsum(w*x for w, x in zip(weights.values(), col, strict=True))
                     for col in zip(*rows, strict=True))

    def rebind(self, role, address):
        """O(active roles) new links, zero vector copies. Original event survives."""
        old = dict(self.row.links)[role]
        if old == address:
            return self
        links = tuple((r, address if r == role else k) for r, k in self.row.links)
        return RoleSlice(replace(self.row, links=links), self.bank, hypothetical=True)


def parity_separation(cosine_distances):
    """Normalized Frobenius separation of even vs odd parity tensors.

    Each world sums four rank-one terms, one per triple. Their difference
    factors into (u0-u1) outer (v0-v1) outer (w0-w1). Divide the norm by
    the maximum 8 for unit directions. No dense tensor or inferred vector.
    These synthetic tensor distances are not native language quality scores.
    """
    ds = tuple(cosine_distances)
    if len(ds) != 3 or any(v is not None and
        (type(v) not in (int, float) or not 0 <= v <= 2) for v in ds):
        raise ValueError("expected three cosine distances in [0,2]")
    if None in ds:
        return None
    return math.prod(math.sqrt(d / 2) for d in ds)
