"""Detached nonnegative one-constraint basal write feasibility (no runtime hook)."""
from __future__ import annotations

import math
import torch


def _vector(name, data):
    if not isinstance(data, torch.Tensor) or data.ndim != 1 or not data.is_floating_point():
        raise ValueError(f'{name} must be a floating vector')
    v = data.detach().cpu().double()
    if not bool(torch.isfinite(v).all()) or bool((v < 0).any()):
        raise ValueError(f'{name} must be finite nonnegative')
    return v


def coefficients(d_b, anchors, local_gain, attenuation, alpha):
    """b_i=d_B² a h; c_i=(Σα_j d_Aj)d_B a h. Nonnegative inputs only."""
    d = _vector('d_b', d_b)
    a = _vector('local_gain', local_gain)
    h = _vector('attenuation', attenuation)
    p = _vector('alpha', alpha)
    if not isinstance(anchors, torch.Tensor) or anchors.ndim != 2 or not anchors.is_floating_point():
        raise ValueError('anchors must be a floating matrix')
    old = anchors.detach().cpu().double()
    if old.shape != (p.numel(), d.numel()) or a.shape != d.shape or h.shape != d.shape:
        raise ValueError('incompatible coefficient geometry')
    if not old.numel() or not bool(torch.isfinite(old).all()) or bool((old < 0).any()):
        raise ValueError('anchors must be finite nonnegative and nonempty')
    if not bool((a <= 1).all()) or not bool((h <= 1).all()) or not math.isclose(float(p.sum()), 1., rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('gain bounds or alpha normalization violated')
    b = d.square() * a * h
    c = (p @ old) * d * a * h
    return _vector('benefit', b), _vector('cost', c)


def solve(b, c, budget):
    """Exact fractional-knapsack optimum of the mathematical relaxation.

    Stable row-index tie break. Positive benefit at zero cost is always kept;
    at zero budget all positive-cost rows are blocked, without epsilon tricks.
    Caller separately verifies finite precision realized updates and scores.
    """
    b, c = _vector('benefit', b), _vector('cost', c)
    if b.shape != c.shape or not b.numel():
        raise ValueError('incompatible or empty coefficients')
    if isinstance(budget, bool) or not isinstance(budget, (int,float)) or not math.isfinite(budget) or budget < 0:
        raise ValueError('budget must be finite nonnegative')
    g = torch.zeros_like(b)
    free = (b > 0) & (c == 0)
    g[free] = 1.
    # Python stable sort; exact real ordering of representable b,c using
    # rational ratio avoids overflow and underflow from b/c on edge inputs.
    from fractions import Fraction
    ids = torch.nonzero((b > 0) & (c > 0)).flatten().tolist()
    ids.sort(key=lambda i: Fraction(float(b[i])) / Fraction(float(c[i])), reverse=True)
    left = Fraction(float(budget))
    for i in ids:
        if left <= 0: break
        cost = Fraction(float(c[i]))
        if cost <= left:
            g[i] = 1.; left -= cost
        else:
            g[i] = float(left / cost)
            break
    return g


def global_gain(b, c, budget):
    b, c = _vector('benefit', b), _vector('cost', c)
    if b.shape != c.shape or not b.numel():
        raise ValueError('incompatible or empty coefficients')
    if isinstance(budget, bool) or not isinstance(budget, (int,float)) or not math.isfinite(budget) or budget < 0:
        raise ValueError('budget must be finite nonnegative')
    total = float(c.sum())
    if not math.isfinite(total): raise ValueError('cost sum overflow')
    return torch.full_like(b, min(1., budget / total) if total else 1.)
