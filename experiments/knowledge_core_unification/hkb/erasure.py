"""Known-coordinate erasures only. No access to Atlas values at recovery."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .bound_world import world
from .contract import require
from .superposition import LIMIT, Memory, _field, values

SEEDS = (9491, 9497, 9511)
# Orthogonal coordinates on the triangle plane. The third free value is level.
TANGENT = np.array(
    [[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 1.0]]
) / np.sqrt([2, 6, 1])
CENTER = np.array([1 / 3, 1 / 3, 1 / 3, 0.0])


def _solve(a, b):
    if len(b) < a.shape[1]:
        return None
    x, _, rank, s = np.linalg.lstsq(a, b, rcond=1e-12)
    if rank != a.shape[1] or s[0] > LIMIT * s[-1] or max(abs(a @ x - b)) > 1e-8:
        return None
    return x


def restore(slots, seed, damaged, *, simplex=True):
    """Only NaNs designate erasures. Return a complete page or abstain.

    Reconstruction is a proposed geometric recovery, never a factual write.
    """
    require(
        type(damaged) is np.ndarray
        and damaged.shape in ((256,), (512,))
        and damaged.dtype.kind == "f"
        and not np.isinf(damaged).any(),
        "damaged vector",
    )
    width = len(damaged)
    live = ~np.isnan(damaged)
    columns = sum(4 * s.mask.bit_count() for s in slots)
    require(0 < columns <= width, "page layout")
    a = np.column_stack([s.columns(width, seed) for s in slots])[live]
    b = damaged[live]
    if simplex:
        # Project known category blocks into their 2D tangent plane. The
        # constant offset is known from the unit-sum constraint alone.
        blocks = a.reshape(len(b), columns // 4, 4)
        rhs = b - (blocks @ CENTER).sum(axis=1)
        x = _solve((blocks @ TANGENT).reshape(len(b), 3 * (columns // 4)), rhs)
        if x is None:
            return None
        x = (x.reshape(-1, 3) @ TANGENT.T + CENTER).ravel()
    else:
        x = _solve(a, b)
        if x is None:
            return None
    offset = 0
    recovered = {}
    for slot in slots:
        end = offset + 4 * slot.mask.bit_count()
        f = _field(slot, x[offset:end])
        if f is None:
            return None
        recovered[slot.key] = f
        offset = end
    return recovered


def _stack(page, fields):
    if fields is None:
        return None
    return np.concatenate([values(fields[s.key]) for s in page.slots])


def _systematic(width, n, seed):
    # Reproducible systematic real-valued linear redundancy. Only the seed
    # and identical typed directory need to be retained beyond width values.
    random = np.random.default_rng(seed + 4000)
    return np.vstack(
        (np.eye(n), random.standard_normal((width - n, n)) / np.sqrt(width - n))
    )


def _flat_decode(v):
    return None if v is None else (v.reshape(-1, 3) @ TANGENT.T + CENTER).ravel()


def panel(seed, width):
    w = world(seed)
    m = Memory.acquire(w.body, ("sense",), width=width, seed=seed)
    (page,) = m.pages
    original = _stack(page, page.unbind(seed))
    free = ((original.reshape(-1, 4) - CENTER) @ TANGENT).ravel()
    rng = np.random.default_rng(seed + width)
    operator = _systematic(width, len(free), seed)
    coded = operator @ free
    rows = []
    for eighths in (1, 2, 3, 4):
        for trial in range(4):
            damage = rng.choice(width, width * eighths // 8, replace=False)
            packet = page.vector.copy()
            packet[damage] = np.nan
            live = ~np.isnan(packet)
            out = {
                "full": _stack(page, restore(page.slots, seed, packet, simplex=False)),
                "simplex": _stack(page, restore(page.slots, seed, packet)),
                "uncoded": _flat_decode(free) if live[: len(free)].all() else None,
                "systematic": _flat_decode(_solve(operator[live], coded[live])),
            }
            errors = {
                k: float(max(abs(original - v))) if v is not None else None
                for k, v in out.items()
            }
            rows.append({"eighths": eighths, "trial": trial, "errors": errors})
    return {
        "seed": seed,
        "width": width,
        "slots": len(page.slots),
        "free": len(free),
        "columns": len(original),
        "rows": rows,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "threshold": LIMIT,
                "max_error": 1e-8,
                "source_sha": sha256(Path(__file__).read_bytes()).hexdigest(),
                "runs": [panel(seed, width) for seed in SEEDS for width in (256, 512)],
            },
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )
