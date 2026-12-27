"""Exact scalar held-concentration reversible binding reference (ZANO 1c53820).

This pure operator solves db/dt = kon*c*(1-b) - koff*b when c is held
constant for the interval. Time and rate units must be consistent.
It is not a new receptor owner, a calibrated D-serine model, or a replacement
for the existing native H2S occupancy/column NMDA consumer.
"""
import math


def occupancy(bound, concentration, kon, koff, dt):
    """Return bounded occupancy fraction at the end of one held interval.

    Invalid inputs and unrepresentable rate sums raise before returning a
    proposal. No concentrations, receptor state or clock are modified.
    """
    raw = (bound, concentration, kon, koff, dt)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
        raise ValueError("invalid receptor parameters")
    try:
        bound, concentration, kon, koff, dt = map(float, raw)
    except OverflowError as exc:
        raise ValueError("invalid receptor parameters") from exc
    if not all(math.isfinite(v) and v >= 0.0 for v in (bound, concentration, kon, koff, dt)) or bound > 1.0:
        raise ValueError("invalid receptor parameters")
    on = kon * concentration
    total = on + koff
    if not math.isfinite(total):
        raise ValueError("rate overflow")
    if total == 0.0 or dt == 0.0:
        return bound
    alpha = -math.expm1(-total * dt)
    return (1.0-alpha)*bound + alpha*(on/total)
