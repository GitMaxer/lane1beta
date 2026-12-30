"""Source x event-phase binding. No access to prompts, predictions or weights."""
from __future__ import annotations

import math

import numpy as np
import torch

# Project the verified D64 sensory pole into a fixed bipolar key. Local RNG only.
_PLANES = np.random.default_rng(339).standard_normal((512, 64))
_PLANES.flags.writeable = False


def unit64(x):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (64,) or not np.isfinite(v).all() or abs(np.linalg.norm(v)-1) > 2e-6:
        raise ValueError("expected unit sensory vector")
    return v


def phase_mask(source, phase, mode):
    """Diagonal MAP binding for the original and the onset experiments."""
    modes = ("bound", "phase", "unbound", "onset", "shared", "contrast")
    if type(phase) is not int or phase < 0 or mode not in modes:
        raise ValueError("invalid event phase or mode")
    if source is None:
        return None
    key = unit64(source)
    if mode == "unbound" or (phase == 0 and mode not in ("onset", "shared", "contrast")):
        return None
    if mode == "phase":
        key = np.eye(1, 64)[0]
    # A shift before re-binding avoids cancelling a repeated bipolar factor.
    projected = np.roll(_PLANES @ key, (73 * phase) % 512)
    if mode == "contrast":
        # Fixed cardinality per block. A weak shared polarity without a
        # permanent subset of unbound channels or any target-dependent rule.
        ranked = np.argsort(-projected.reshape(4, 128), axis=1, kind="stable")
        count = 48 if phase == 0 else 80
        signs = np.full((4, 128), -1.)
        np.put_along_axis(signs, ranked[:, :count], 1., axis=1)
        shifted = signs.ravel()
    else:
        shifted = np.where(projected >= 0, 1., -1.)
    if mode == "shared" and phase > 0:
        shifted[::4] = 1.
    return torch.from_numpy(np.concatenate([shifted, np.ones(4)]).astype(np.float32))


class EventBinding:
    """One utterance. Keep the same frozen involution through local credit."""

    def __init__(self, source, mode):
        self.source = None if source is None else unit64(source).copy()
        self.mode = mode
        self.phase = 0
        self.broken = False
        self.mask = None
        self.waiting = False
        self.calls = 0

    def begin(self):
        if self.waiting:
            raise RuntimeError("unconsumed decision")
        self.mask = phase_mask(None if self.broken else self.source, self.phase, self.mode)
        self.calls = 0
        self.waiting = True

    def finish(self, event):
        if not self.waiting or type(event) is not bool or not self.calls:
            raise RuntimeError("missing or duplicate prediction")
        self.waiting = False
        if not event:
            self.broken = True
        if not self.broken:
            self.phase += 1

    def apply(self, vector):
        # Positive and negative signs are exactly representable. D=D^T=D^-1.
        if (vector.shape != (516,) or vector.dtype != torch.float32
                or vector.device.type != "cpu" or not bool(vector.isfinite().all())):
            raise ValueError("expected one finite native CPU read")
        if not self.waiting:
            raise RuntimeError("expired decision")
        self.calls += 1
        return vector if self.mask is None else vector * self.mask


def retry(vector, source, mode):
    """Only on an actual missing first window. Preserve FP32 stimulus norm."""
    if mode not in ("ordinary", "source", "sham"):
        raise ValueError("unknown retry")
    if mode == "ordinary" or source is None:
        return vector, 0.
    key = unit64(source)
    x = vector.detach().double().numpy()
    if x.shape != (64,) or not np.isfinite(x).all():
        raise ValueError("invalid presented drive")
    norm = np.linalg.norm(x)
    if norm <= 1e-8:
        return vector, 0.
    u = x / norm
    t = key - (key @ u)*u
    if np.linalg.norm(t) < 1e-8:
        return vector, 0.
    t /= np.linalg.norm(t)
    if mode == "sham":
        z = np.random.default_rng(340).standard_normal(64)
        z -= (z @ u)*u + (z @ t)*t
        if np.linalg.norm(z) < 1e-8:
            raise RuntimeError("degenerate sham")
        t = z / np.linalg.norm(z)
    y = vector.new_tensor(norm*(math.cos(.35)*u + math.sin(.35)*t))
    a = y.double().numpy()
    angle = math.acos(np.clip(a @ u / np.linalg.norm(a), -1., 1.))
    if abs(angle-.35) > 2e-6 or abs(np.linalg.norm(a)/norm-1) > 2e-6:
        raise RuntimeError("unmatched physical turn")
    return y, angle
