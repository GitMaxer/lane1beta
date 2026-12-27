"""Elapsed-time helpers for developmental regulators.

Keep the historical storage dtype until it would fail to represent positive
progress. Promotion is local to the counter; ordinary arithmetic is unchanged.
"""
from __future__ import annotations

import torch


def advance_elapsed(age: torch.Tensor, dt: float) -> torch.Tensor:
    """Return a finite, strictly advancing clock, without mutating its owner."""
    # Avoid a conversion-overflow exception when the finite Python scalar
    # itself is outside the storage range. The promoted value is checked below.
    if dt > torch.finfo(age.dtype).max and age.dtype != torch.float64:
        age = age.double()
    candidate = age + dt
    if not bool((torch.isfinite(candidate) & (candidate > age)).all()):
        if age.dtype != torch.float64:
            age = age.double()
            candidate = age + dt
        if not bool((torch.isfinite(candidate) & (candidate > age)).all()):
            raise ValueError("elapsed clock cannot represent positive finite advance")
    return candidate
