"""HKB-07. Contextual, non-invertible transport between physical Mesh frames.

No token, entity, source id or target label enters the numerical estimator.
Rows are samples. Inference is recursive from a measured prefix only.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .contract import encode, require

MAX_SAMPLES = 128
MAX_STEPS = 12
HISTORY = (0., .25, .5, 1.)
RIDGE = .25


def matrix(x, ndim):
    a = np.asarray(x)
    require(a.dtype.kind in "fiu" and 1 <= a.ndim == ndim and a.shape[-1] in (128, 256, 512)
            and a.size <= MAX_SAMPLES*(MAX_STEPS+2)*512
            and np.isfinite(a).all() and np.max(np.abs(a.astype(float, copy=False)), initial=0.) <= 1e6,
            "finite bounded Mesh frame(s)")
    return a.astype(float, copy=False)


def _span(x, y):
    # Union of source and destination spans. Outside it the fitted residual
    # is exactly zero, but the learned shared scalar can still transport signal.
    _, s, axes = np.linalg.svd(np.vstack((x, y)), full_matrices=False)
    return axes[s > max(s[0]*1e-10, 1e-12)].T


def _bytes(a):
    return np.ascontiguousarray(a, dtype="<f8").tobytes()


@dataclass(frozen=True)
class Step:
    """b + rho*z + ((z@Q)@R)@Q.T, with orthonormal columns Q."""
    width: int
    rank: int
    rho: float
    bias: bytes
    basis: bytes
    residual: bytes
    raw_gain: float
    gain: float

    def apply(self, z):
        x = matrix(z, np.ndim(z))
        require(x.ndim in (1, 2) and x.shape[-1] == self.width, "step width")
        q = np.frombuffer(self.basis, "<f8").reshape(self.width, self.rank)
        r = np.frombuffer(self.residual, "<f8").reshape(self.rank, self.rank)
        return np.frombuffer(self.bias, "<f8") + self.rho*x + ((x@q)@r)@q.T

    def packed(self):
        meta = encode([self.width, self.rank, self.rho, self.raw_gain, self.gain])
        return len(meta).to_bytes(4, "little") + meta + self.bias + self.basis + self.residual


def fit_step(x, y, *, bounded=True, isotropic=True, limit=1.):
    """Trace regression on the full frame and ridge on the remaining motion."""
    require(type(limit) is float and 0. <= limit <= 2., "step gain limit")
    x, y = matrix(x, 2), matrix(y, 2)
    require(x.shape == y.shape and 2 <= len(x) <= MAX_SAMPLES
            and type(bounded) is type(isotropic) is bool, "transition panel")
    mx, my = x.mean(axis=0), y.mean(axis=0)
    x, y = x-mx, y-my
    energy = float(np.sum(x*x))
    rho = float(np.sum(x*y)/energy) if isotropic and energy > 1e-12 else 0.
    q = _span(x, y)
    k = q.shape[1]
    ident = np.eye(k)
    a, b = x@q, y@q
    gram = a@a.T
    penalty = 1e-8 + RIDGE*energy/len(x)
    delta = a.T @ np.linalg.solve(gram + penalty*np.eye(len(a)), b-rho*a)
    u, s, vt = np.linalg.svd(rho*ident + delta, full_matrices=False)
    before = max(abs(rho), float(s.max(initial=0.)))
    if bounded:
        rho = float(np.clip(rho, -limit, limit))
        s = np.minimum(s, limit)
    r = (u*s)@vt - rho*ident
    gain = max(abs(rho), float(s.max(initial=0.)))
    bias = my - (rho*mx + ((mx@q)@r)@q.T)
    return Step(x.shape[1], k, rho, _bytes(bias), _bytes(q), _bytes(r), before, gain)


@dataclass(frozen=True)
class Path:
    history: float
    steps: tuple[Step, ...]

    def predict(self, prefix):
        """Read only the last two measured frames. No teacher forcing."""
        p = matrix(prefix, 3)
        require(1 <= len(p) <= MAX_SAMPLES and p.shape[1] == 2, "two measured frames")
        anchor, z = p[:, 0], p[:, 1]
        forecast = []
        for step in self.steps:
            z = step.apply((1.-self.history)*z + self.history*anchor)
            forecast.append(z)
        return np.stack(forecast, axis=1)

    def sensitivity(self):
        """Bounds relative to the larger Euclidean perturbation of either prefix frame."""
        g, out = 1., []
        for step in self.steps:
            g = step.gain*((1.-self.history)*g + self.history)
            out.append(g)
        return tuple(out)

    def packed(self):
        return encode(["hkb.mesh.path.v1", self.history, len(self.steps)]) + b"".join(
            step.packed() for step in self.steps)

    @property
    def digest(self):
        return sha256(self.packed()).hexdigest()


def train(panel, history=0., *, bounded=True, isotropic=True, rms=False):
    """One observed context. The first two frames are the allowed prefix."""
    z = matrix(panel, 3)
    require(type(history) is float and history in HISTORY
            and 3 <= z.shape[1] <= MAX_STEPS+2, "history or horizon")
    require(type(rms) is bool and (not rms or bounded), "RMS requires a bounded operator")
    steps = []
    sensitivity = 1.
    spent = 0.
    for t in range(1, z.shape[1]-1):
        x = (1.-history)*z[:, t] + history*z[:, 0]
        incoming = (1.-history)*sensitivity + history
        limit = 1.
        if rms:
            # At every prefix, sum(g_i**2) <= number of forecast frames.
            # The absolute cap also bounds the local slope on silent inputs.
            limit = float(min(2., np.sqrt(max(0., t-spent))/max(incoming, 1e-12)))
        step = fit_step(x, z[:, t+1], bounded=bounded, isotropic=isotropic, limit=limit)
        sensitivity = incoming*step.gain
        spent += sensitivity**2
        steps.append(step)
    return Path(history, tuple(steps))


def relative(prediction, actual):
    """Relative Frobenius error. Undefined on a silent reference."""
    norm = float(np.linalg.norm(actual))
    return None if norm <= 1e-12 else float(np.linalg.norm(prediction-actual)/norm)


def compress(path, fit, rank):
    """Orthogonal compression of a completed path. Keep fit means and gain bounds."""
    require(type(path) is Path and type(rank) is int and 0 <= rank <= 32, "rank budget")
    means = matrix(fit, 3).mean(0)
    require(len(means) == len(path.steps)+2, "path horizon")
    steps = []
    for t, step in enumerate(path.steps, 1):
        if rank >= step.rank:
            steps.append(step)
            continue
        q = np.frombuffer(step.basis, "<f8").reshape(step.width, step.rank)
        r = np.frombuffer(step.residual, "<f8").reshape(step.rank, step.rank)
        # Capture both source and destination energy with the same projector.
        # Inside the subspace: V.T @ (rho*I + R) @ V. Outside: rho*I.
        v = np.linalg.eigh(r@r.T + r.T@r)[1][:, ::-1][:, :rank]
        q, r = q@v, v.T@r@v
        x = (1-path.history)*means[t] + path.history*means[0]
        bias = means[t+1] - (step.rho*x + ((x@q)@r)@q.T)
        steps.append(Step(step.width, rank, step.rho, _bytes(bias), _bytes(q),
                          _bytes(r), step.raw_gain, step.gain))
    return Path(path.history, tuple(steps))


def compact_path(path, fit, cal, scores):
    """Try small ranks only on calibration, never relax the original read gate."""
    observed = cal[:, 2:]
    original = path.predict(cal[:, :2])
    threshold = .95*min(scores[1:])
    for rank in (0, 1, 2, 4, 8, 16):
        candidate = compress(path, fit, rank)
        pred = candidate.predict(cal[:, :2])
        loss = relative(pred, observed)
        if (loss <= 1.01*scores[0]
                and (loss < threshold) == (scores[0] < threshold)
                and np.linalg.norm(pred-original) <= .1*np.linalg.norm(observed-original)):
            return candidate, (loss, *scores[1:])
    return path, scores
