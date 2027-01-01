"""Finite causal filters inferred from reset experiments, without a target head."""
from dataclasses import dataclass
import numpy as np
from .core import digest
from .witness import Unresolved


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def evolve(x, delay, decay):
    """Batch x time x feature. A reset precedes every row of the batch."""
    decay = np.asarray(decay)
    if (type(delay) is not int or delay < 0 or not np.isfinite(decay).all()
            or np.any((decay < 0) | (decay >= 1))):
        raise ValueError("need a causal stable filter")
    y = np.zeros_like(x, dtype=float)
    previous = 0.
    for t in range(delay, x.shape[1]):
        previous = decay*previous+(1-decay)*x[:, t-delay]
        y[:, t] = previous
    return y


@dataclass(frozen=True)
class Mode:
    port: str
    order: int  # increasing time constant at this port
    delay: int
    decay: float

    @property
    def key(self):
        return digest(["hkb.mode.1", self.port, self.order, self.delay, self.decay])


@dataclass(frozen=True)
class Basis:
    ports: tuple
    modes: tuple
    loading: tuple

    def project(self, episodes):
        x = np.asarray(episodes, dtype=float)
        if (x.ndim != 3 or x.shape[2] != len(self.ports) or not x.size
                or not np.isfinite(x).all() or np.max(abs(x)) > 1):
            raise ValueError("expected bounded reset episodes in rig port order")
        return np.stack([evolve(x[:, :, self.ports.index(m.port)], m.delay, m.decay)
                         for m in self.modes], axis=-1)

    def decode_error(self, episodes, aux):
        error = self.project(episodes) @ np.asarray(self.loading)-aux
        return float(np.max(np.sqrt(np.mean(error**2, axis=(0, 1)))))


def _kernel(length, poles):
    p = np.asarray(poles)
    return (1-p)*p**np.arange(length)[:, None]


def _poles(tail):
    """Block Hankel realization. Only separated, stable real poles are supported."""
    width = min(9, len(tail)//2)
    if width < 4:
        raise Unresolved("short_impulse")
    block = np.concatenate([tail[i:i+width+1].T for i in range(width)])
    u, s, v = np.linalg.svd(block[:, :-1], full_matrices=False)
    rank = int(np.sum(s > max(.004, .015*s[0])))
    if rank == 0 or rank > 3:
        raise Unresolved("unresolved_order")
    shift = (u[:, :rank].T @ block[:, 1:] @ v[:rank].T)/s[:rank]
    roots = np.linalg.eigvals(shift)
    if np.max(abs(roots.imag)) > .005 or min(roots.real) < -.025 or max(roots.real) > .94:
        raise Unresolved("unsupported_dynamics")
    poles = np.sort(np.maximum(roots.real, 0.))
    if np.any(np.diff(poles) < .08):
        raise Unresolved("unseparated_modes")

    # Refine the nonlinear parameters by eliminating the linear loadings.
    def score(p):
        a = _kernel(len(tail), p)
        return rms(a @ np.linalg.lstsq(a, tail, rcond=1e-10)[0]-tail)

    for step in (.01, .003, .001, .0003):
        for j in range(rank):
            options = np.tile(poles, (7, 1))
            options[:, j] += step*np.arange(-3, 4)
            valid = [p for p in options if min(p) >= 0 and max(p) <= .94
                     and np.all(np.diff(p) >= .08)]
            poles = min(valid, key=score)
    return tuple(round(float(p), 6) for p in poles)


def infer_basis(ports, responses):
    """Responses are auxiliary impulse contrasts [external port, tick, sensor]."""
    x = np.asarray(responses, dtype=float)
    if (x.ndim != 3 or x.shape[0] != len(ports) or x.shape[2] < 2 or not x.size
            or not np.isfinite(x).all() or len(set(ports)) != len(ports)):
        raise ValueError("invalid auxiliary responses")
    modes, weights = [], []
    for port, wave in zip(ports, x):
        start = np.flatnonzero(np.linalg.norm(wave, axis=1) > .01)
        if not len(start):
            continue
        delay = int(start[0])
        tail = wave[delay:]
        poles = _poles(tail)
        kernel = _kernel(len(tail), poles)
        gain = np.linalg.lstsq(kernel, tail, rcond=1e-10)[0]
        if rms(kernel@gain-tail) > .002:
            raise Unresolved("unexplained_impulse")
        for i, pole in enumerate(poles):
            modes.append(Mode(port, i, delay, pole))
            weights.append(tuple(gain[i].tolist()))
    if not modes or len(modes) > 8:
        raise Unresolved("unsupported_order")
    return Basis(tuple(ports), tuple(modes), tuple(weights))


@dataclass(frozen=True)
class Concept:
    """An executable product of discovered histories, with optional memory."""
    factors: tuple
    delay: int = 0
    decay: float = 0.

    def __post_init__(self):
        if (not self.factors or tuple(sorted(self.factors)) != self.factors
                or any(type(j) is not int or j < 0 for j in self.factors)
                or type(self.delay) is not int or self.delay < 0 or not 0 <= self.decay < 1):
            raise ValueError("invalid concept")

    def key(self, basis):
        return digest(["hkb.concept.1", sorted(basis.modes[i].key for i in self.factors),
                       self.delay, self.decay])

    def evaluate(self, states):
        feature = np.prod(states[..., list(self.factors)], axis=-1)
        return evolve(feature, self.delay, self.decay) if self.delay or self.decay else feature

    def rebind(self, source, target):
        """Transfer only the expression. Reidentify modes and refit coefficients."""
        index = {(m.port, m.order): i for i, m in enumerate(target.modes)}
        labels = [(source.modes[j].port, source.modes[j].order) for j in self.factors]
        if any(k not in index for k in labels):
            return None
        return Concept(tuple(sorted(index[k] for k in labels)), self.delay, self.decay)


@dataclass(frozen=True)
class Explanation:
    core: int
    concept: Concept | None
    coefficients: tuple
    error: float

    def predict(self, states):
        bias, gain, weight = self.coefficients
        value = bias+gain*states[..., self.core]
        if self.concept:
            value = value+weight*self.concept.evaluate(states)
        return value

    def key(self, basis):
        return digest([basis.modes[self.core].key, self.concept.key(basis) if self.concept else None,
                       self.coefficients])
