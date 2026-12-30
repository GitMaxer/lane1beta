"""Short-lived D64 field. The reader has no tokenizer, inventory or sequence API."""
from __future__ import annotations

import numpy as np

from prompts import unit


def quadrature(x):
    y = np.empty_like(x)
    y[::2], y[1::2] = -x[1::2], x[::2]
    return y


def bind(pulses):
    """Compile literal byte onsets and verified vectors, then discard the source."""
    # All columns are populated and unit length, even for empty sensory input.
    rng = np.random.default_rng(338)
    v = rng.standard_normal((64, 64))
    v /= np.linalg.norm(v, axis=0)
    w = quadrature(v)
    used = set()
    for onset, direction in pulses:
        j = (17*onset+3) % 64
        if j in used or onset < 0:
            raise ValueError("ambiguous sensory address")
        used.add(j)
        x = unit(direction)
        r = np.exp(-.0065*onset)
        v[:, j], w[:, j] = x, r*x + np.sqrt(1.-r*r)*quadrature(x)
    return v, w


def sham(held, live):
    """Same displacement from held, random tangent orthogonal to the live turn."""
    if np.array_equal(held, live):
        return held
    c = np.clip(held @ live, -1., 1.)
    t = live - c*held
    s = np.linalg.norm(t)
    z = np.random.default_rng(371).standard_normal(64)
    z -= (z @ held)*held
    if s > 1e-10:
        t /= s
        z -= (z @ t)*t
    return c*held + s*unit(z)


class Field:
    """One instance per utterance. Commit only after the actual prefix advances."""

    def __init__(self, v, w):
        for matrix in (v, w):
            if matrix.shape != (64, 64) or not np.allclose(
                    np.linalg.norm(matrix, axis=0), 1., atol=1e-9, rtol=0.):
                raise ValueError("invalid carrier")
        self.v = v.copy()
        self.a = np.clip((v*w).sum(axis=0), 0., 1.)
        self.previous = np.zeros(64)
        self.pending = None

    def read(self, mixed):
        if self.pending is not None:
            raise RuntimeError("uncommitted read")
        m = unit(mixed)
        peak = self.a.max()
        p = (self.a/max(peak, 1e-8))**16
        p /= max(p.sum(), 1e-8)
        gain = -np.expm1(-(peak/.29)**6)
        drive = gain*(self.v @ p)
        sustain = drive + (1.-gain)*self.previous
        live, held = unit(m + 6.*drive), unit(m + 6.*sustain)
        self.pending = p, sustain
        return live, held, dict(peak=float(peak), gain=float(gain),
                                share=float(p.max()), mass=float(self.a.sum()))

    def commit(self, encoded, control="local"):
        if self.pending is None:
            raise RuntimeError("no prior read")
        p, sustain = self.pending
        response = self.v.T @ unit(encoded)
        credit = np.clip(response, 0., 1.)**2
        if control == "local":
            depletion = p*credit
        elif control == "clock":
            depletion = p
        elif control == "global":
            depletion = (p*credit).sum()
        else:
            raise ValueError("unknown control")
        self.a *= np.exp(-4.*depletion)
        self.pending = None
        self.previous = sustain
        return float(p @ credit)
