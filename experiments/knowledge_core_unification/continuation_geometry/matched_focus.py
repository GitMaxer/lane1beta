"""Paired D=64 research control. No live owner, token lookup, labels, or write authority."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Pair:
    status: str
    aligned: np.ndarray
    sham: np.ndarray
    radians: float


def _vector(x):
    a = np.asarray(x)
    if a.shape != (64,) or a.dtype not in (np.float32, np.float64) or not np.isfinite(a).all():
        raise ValueError("expected finite real float D=64 input")
    return a.astype(np.float64, copy=True)


def paired_focus(mixture, direction, position, *, angle=None):
    """Match norm, angle and the component along the original mixture on each step.

    Without an angle, reproduce the angular displacement of unit(m + 4q).
    An explicit angle tests a separately declared dose. This assumes a caller
    already has a qualified direction and does not attest its source.
    """
    if type(position) is not int or position < 0:
        raise ValueError("position must be a nonnegative integer")
    if angle is not None and (type(angle) not in (int, float) or not 0 < angle <= math.pi/2):
        raise ValueError("fixed angle outside (0, pi/2]")
    x = _vector(mixture)
    if position != 1:
        return Pair("inactive", x, x.copy(), 0.)
    q = _vector(direction)
    scale, length = math.hypot(*x), math.hypot(*q)
    if not math.isfinite(scale) or not math.isfinite(length):
        raise ValueError("unrepresentable input norm")
    if min(scale, length) <= 1e-8:
        return Pair("no_signal", x, x.copy(), 0.)
    u, v = x/scale, q/length
    axial = float(u @ v)
    tangent = v-axial*u
    r = math.hypot(*tangent)
    if r <= 1e-6:
        return Pair("collinear", x, x.copy(), 0.)
    t = tangent/r
    # The least occupied coordinate has projection <= 2/64 on span(u,t).
    # Its orthogonal residual therefore always supplies a stable sham.
    index = int(np.argmin(u*u+t*t))
    h = np.zeros_like(u)
    h[index] = 1.
    h -= u[index]*u+t[index]*t
    h /= math.hypot(*h)
    theta = math.atan2(4*r, 1+4*axial) if angle is None else float(angle)
    c, s = math.cos(theta), math.sin(theta)
    real, sham = c*u+s*t, c*u+s*h
    if max(abs(float(a @ u)-c) for a in (real, sham)) > 1e-8 or abs(float(h @ v)) > 1e-8:
        raise ArithmeticError("matched tangent contract")
    return Pair("paired", scale*real, scale*sham, theta)
