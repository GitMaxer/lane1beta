"""Detached budget-matched exposure schedules; no live owner or inference hook.

A family consists of one observed FP32 center and explicit training-only
perturbation directions. The labels are scheduling metadata, not neural input.
"""
from __future__ import annotations

import math
import numpy as np

MODES = ("clean_repeat", "noisy_repeat", "independent", "antithetic")


def exposure_plan(centers, directions, rounds, *, mode, rms, disposable=False):
    """Return (family, sample) in the exact requested round order.

    All nonclean modes use the same perturbation RMS. Repeated noise uses
    direction zero; independent uses directions 0..3; antithetic uses
    +d0,-d0,+d1,-d1. The supplied directions are training-only.
    """
    if (disposable is not True or mode not in MODES
            or type(rms) not in (int, float) or not math.isfinite(rms)
            or not 0 < rms <= 1
            or type(centers) is not np.ndarray or centers.dtype != np.float32
            or centers.ndim != 2 or not (2 <= centers.shape[0] <= 24
                                        and 8 <= centers.shape[1] <= 256)
            or type(directions) is not np.ndarray or directions.dtype != np.float32
            or directions.shape != (4, *centers.shape)
            or not np.isfinite(centers).all() or not np.isfinite(directions).all()
            or np.max(np.abs(centers)) > 100 or np.max(np.abs(directions)) > 100):
        raise ValueError("Bounded finite training-only disposable exposure required")
    n, width = centers.shape
    if (type(rounds) is not tuple or len(rounds) != 4
            or any(type(r) is not tuple or len(r) != n
                   or any(type(i) is not int for i in r)
                   or set(r) != set(range(n)) for r in rounds)):
        raise ValueError("Exactly four complete permutation rounds required")
    norms = np.linalg.norm(directions.astype(np.float64), axis=-1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("Nonzero perturbation directions required")
    scaled = directions.astype(np.float64) * (rms * math.sqrt(width) / norms)
    result = []
    for r, order in enumerate(rounds):
        for i in order:
            c = centers[i].astype(np.float64)
            if mode == "noisy_repeat":
                c += scaled[0, i]
            elif mode == "independent":
                c += scaled[r, i]
            elif mode == "antithetic":
                c += (1 if r % 2 == 0 else -1) * scaled[r // 2, i]
            result.append((i, c.astype(np.float32)))
    return tuple(result)
