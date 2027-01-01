"""HKB-12. Predict alignment with measured Mesh errors, then route on a simplex.

Only paired tuning observations supervise the readout. A read cannot invent
a new direction outside the current support hull, change withdrawal, qualify a
forecast, or override the frozen reader's budget or refusal.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .contract import encode, require
from .mesh_accumulation import AccumulatingMemory
from .mesh_attention import MODES, _delta, _frozen, _pin
from .mesh_error import ErrorRead, _pilot
from .mesh_memory import Forecast
from .mesh_selectivity import _tuning_panel

VERSION = "hkb.mesh.routing.v1"
# Ridge on normalized support weights makes dependent sources unambiguous.
PENALTY = 1e-6
CANDIDATES = (("zero", 0.0), ("constant", 0.0)) + tuple(
    (view, ridge)
    for view in ("effect", "pilot", "joint")
    for ridge in (1.0, 0.1, 0.01, 0.001)
)


def _project(gram, score):
    """Solve min w'Gw - 2s'w + penalty ||w||² on w>=0, sum(w)<=1.

    Add a zero vertex for unused mass. On each face, move to its stationary
    point or the first blocking constraint. Admit another vertex only if the
    first-order gap certifies a descent direction. Bounded and fail closed.
    """
    n = len(score)
    require(
        gram.shape == (n, n)
        and score.shape == (n,)
        and np.isfinite(gram).all()
        and np.isfinite(score).all(),
        "invalid routing scores",
    )
    h = np.zeros((n + 1, n + 1))
    h[:n, :n] = gram + PENALTY * np.eye(n)
    target = np.append(score, 0.0)
    w = np.zeros(n + 1)
    w[n] = 1.0
    active = [n]
    for _ in range(8 * (n + 1) ** 2):
        grad = h @ w - target
        entering = int(grad.argmin())
        if w @ grad - grad[entering] <= 1e-11 * max(1.0, abs(grad[entering])):
            return w[:n]
        require(entering not in active, "unresolved routing gap")
        active.append(entering)
        while True:
            k = len(active)
            system = np.ones((k + 1, k + 1))
            system[:k, :k] = h[np.ix_(active, active)]
            system[k, k] = 0.0
            point = np.linalg.solve(system, np.append(target[active], 1.0))[:k]
            require(np.isfinite(point).all(), "nonfinite routing solution")
            if np.all(point >= 0):
                w[active] = point / point.sum()
                break
            old = w[active]
            negative = point < 0
            ratio = np.full(k, np.inf)
            ratio[negative] = old[negative] / (old[negative] - point[negative])
            leaving = int(ratio.argmin())
            w[active] = np.maximum(0.0, old + ratio[leaving] * (point - old))
            w[active.pop(leaving)] = 0.0
            w /= w.sum()
    raise ValueError("routing iteration limit")


def _geometry(errors):
    rows = errors.reshape(len(errors), -1)
    gram = rows @ rows.T
    unit = float(gram.diagonal().max()) or 1.0
    return gram / unit, rows / unit


def _inputs(keys, baseline, axes):
    # No topic, role, source, tune target or unmeasured Mesh block.
    effect = _delta(baseline).reshape(len(keys), -1) @ axes.T
    return np.column_stack((effect, keys))


def _columns(view, n):
    return {
        "effect": slice(None, n),
        "pilot": slice(n, None),
        "joint": slice(None),
        "zero": slice(0),
        "constant": slice(0),
    }[view]


@dataclass(frozen=True)
class _Map:
    view: str
    ridge: float
    center: np.ndarray
    slope: np.ndarray
    offset: np.ndarray

    def scores(self, x):
        columns = _columns(self.view, len(self.offset))
        return (x[:, columns] - self.center) @ self.slope + self.offset

    def seal(self, version, evidence):
        digest = sha256(
            encode([VERSION, version, evidence, self.view, self.ridge, PENALTY])
        )
        for a in (self.center, self.slope, self.offset):
            digest.update(encode([a.dtype.str, a.shape]))
            digest.update(a.tobytes())
        return digest.hexdigest()


def _fit(x, y, view, ridge):
    """Centered dual ridge with a separate RMS scale per active view."""
    n = y.shape[1]
    center = x.mean(axis=0)
    offset = y.mean(axis=0)
    slope = np.zeros((x.shape[1], n))
    if view == "zero":
        offset.fill(0.0)
    elif view != "constant":
        z = x - center
        scale = np.zeros(x.shape[1])
        for kind, subset in (("effect", slice(None, n)), ("pilot", slice(n, None))):
            if view in (kind, "joint"):
                rms = np.linalg.norm(z[:, subset]) / np.sqrt(len(z))
                if rms > 1e-12:
                    scale[subset] = 1.0 / rms
        z *= scale
        kernel = z @ z.T + ridge * len(z) * np.eye(len(z))
        slope = scale[:, None] * (z.T @ np.linalg.solve(kernel, y - offset))
    require(np.isfinite(slope).all() and np.isfinite(offset).all(), "routing fit")
    columns = _columns(view, n)
    return _Map(
        view, ridge, _frozen(center[columns]), _frozen(slope[columns]), _frozen(offset)
    )


def _crossfit(x, y, groups, candidate):
    scores = np.empty_like(y)
    for group in sorted(set(groups)):
        held = np.asarray([g == group for g in groups])
        model = _fit(x[~held], y[~held], *candidate)
        scores[held] = model.scores(x[held])
    return scores


def _learn(x, y, groups, gram):
    """Select by actual squared error change, excluding the weight penalty."""
    best = 0.0
    chosen = CANDIDATES[0]
    for candidate in CANDIDATES[1:]:
        scores = _crossfit(x, y, groups, candidate)
        w = np.stack([_project(gram, row) for row in scores])
        loss = float(np.sum(w * (w @ gram - 2 * y)))
        if loss < best - 1e-12:
            best, chosen = loss, candidate
    return _fit(x, y, *chosen)


@dataclass(frozen=True)
class RoutedRead:
    status: str
    generation: str
    base: ErrorRead | None = None
    weights: tuple[float, ...] | None = None
    proposal: Forecast | None = None


class RoutedReader:
    """Single-writer diagnostic. Weights follow the sealed M source order."""

    def __init__(self, memory, rows, *, expected):
        require(
            type(memory) is AccumulatingMemory
            and memory.current()
            and expected == memory.generation
            and memory._state.sources,
            "current nonempty memory required",
        )
        self._memory = memory
        self._version = expected
        keys, base, residual, groups, self._tuning = _tuning_panel(memory, rows)
        gram, axes = _geometry(memory._state.errors)
        x = _inputs(keys, base, axes)
        y = residual.reshape(len(keys), -1) @ axes.T
        self._model = _learn(x, y, groups, gram)
        self._generation = self._model.seal(expected, self._tuning)
        require(self.current(), "concurrent revision")

    @property
    def generation(self):
        return self._generation

    def current(self):
        try:
            return (
                self._version == self._memory.generation
                and self._memory.current()
                and self._model.seal(self._version, self._tuning) == self.generation
            )
        except (ValueError, AttributeError, TypeError):
            return False

    def capture(self, owner, cut, prefix, source, *, expected):
        require(expected == self.generation and self.current(), "stale router")
        reader = self._memory._reader
        base = reader.capture(owner, cut, prefix, source, expected=reader._generation)
        return _Session(self, base)

    def _route(self, key, base):
        gram, axes = _geometry(self._memory._state.errors)
        score = self._model.scores(_inputs(key, base, axes))[0]
        return _project(gram, score), score


class _Session:
    def __init__(self, router, base):
        self._router = router
        self._generation = router.generation
        self._base = base
        self._pin = _pin([VERSION, self._generation, base.pin])

    @property
    def pin(self):
        return self._pin

    def advance(self, state, *, expected_pin):
        router, gen = self._router, self._generation
        if not router.current() or router.generation != gen:
            return RoutedRead("stale", gen)
        if type(expected_pin) is not str or expected_pin != self.pin:
            return RoutedRead("wrong_observation", gen)
        base = self._base.advance(state, expected_pin=self._base.pin)
        if base.status != "evaluated":
            return RoutedRead(base.status, gen, base)
        if not all(f.status == "inferred" for f in base.forecasts):
            return RoutedRead("base_refusal", gen, base)
        memory = router._memory
        key, original = _pilot(memory._reader, [base])
        w, _ = router._route(key, original)
        step = np.tensordot(w, memory._state.errors, axes=1)
        if not router.current() or router.generation != gen:
            return RoutedRead("stale", gen)
        weights = tuple(map(float, w))
        if not np.any(step):
            return RoutedRead("abstained", gen, base, weights)
        proposal = Forecast(
            "unqualified",
            gen,
            MODES[0],
            self.pin,
            tuple(tuple(map(float, row)) for row in original[0, 0] + step),
        )
        return RoutedRead("diagnostic", gen, base, weights, proposal)
