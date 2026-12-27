"""Experimental reference chemistry; equal-volume domains, time in ms.
Not connected to Flat. Edge rates are symmetric, in inverse ms.
"""
import math


def diffuse(field, edges, dt):
    """Positive conservative pairwise splitting, first-order on general graphs.

    Each undirected edge is visited once in supplied order. Exact for one edge;
    overlapping edges introduce splitting error. Returns a new list.
    """
    x = [float(v) for v in field]
    dt = float(dt)
    if not math.isfinite(dt) or dt < 0 or any(not math.isfinite(v) or v < 0 for v in x):
        raise ValueError('invalid field or time')
    seen = set()
    for i, j, rate in edges:
        if type(i) is not int or type(j) is not int or not (0 <= i < len(x) and 0 <= j < len(x)) or i == j:
            raise ValueError('invalid edge')
        key = tuple(sorted((i, j)))
        if key in seen or not math.isfinite(rate) or rate < 0:
            raise ValueError('duplicate edge or invalid rate')
        seen.add(key)
        a = -0.5 * math.expm1(-2 * rate * dt) if dt and rate else 0.0
        u, v = x[i], x[j]
        x[i], x[j] = (1-a)*u+a*v, a*u+(1-a)*v
    return x


def occupancy(bound, concentration, kon, koff, dt):
    """Exact held-concentration reversible binding; fraction in [0,1]."""
    if not all(math.isfinite(v) and v >= 0 for v in (bound, concentration, kon, koff, dt)) or bound > 1:
        raise ValueError('invalid receptor parameters')
    on = kon * concentration
    total = on + koff
    if not math.isfinite(total):
        raise ValueError('rate overflow')
    if total == 0 or dt == 0:
        return bound
    alpha = -math.expm1(-total * dt)
    return (1-alpha)*bound + alpha*(on/total)
