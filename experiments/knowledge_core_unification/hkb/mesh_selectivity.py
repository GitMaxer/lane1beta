"""HKB-11. Select a bounded correction before seeing the response.

The controller owns no measured trajectories. Its decisions expire on every
change of the frozen reader or the external memory. No proposal is executable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .contract import require
from .mesh_accumulation import AccumulatingMemory, _distance, _prefix_id, _simplex
from .mesh_attention import MODES, MetabolicState, _delta, _pin
from .mesh_error import ErrorRead, _pilot
from .mesh_memory import Forecast

VERSION = "hkb.mesh.selectivity.v1"
CUTOFFS = (0.75, 0.5, 0.25, 0.0)
RIDGE = 0.25
EPS = 1e-12


def _deletions(operator, raw, groups):
    """Leave a whole topic out *before* projecting onto the remaining simplex.

    For KKT inverse B and unconstrained u, eliminate indices J using
    u[-J] - u[J] @ inv(B[J,J]) @ B[J,-J]. The multiplier is never removed.
    The existing operator contains all required columns of B.
    """
    for topic in sorted(set(groups)):
        removed = np.asarray([g == topic for g in groups])
        keep = ~removed
        if not keep.any():
            return
        block = operator[:-1][removed]
        influence = np.linalg.solve(block[:, removed], block[:, keep])
        reduced = raw[:, keep] - raw[:, removed] @ influence
        yield keep, _simplex(reduced)


def _features(state, keys, baseline):
    """Use only the HKB-09 route and qualified support data, never query labels."""
    distance = _distance(keys, state.keys) / state.scale
    rhs = np.column_stack((distance, np.ones(len(keys))))
    raw = rhs @ state.operator
    errors = state.errors.reshape(len(state.sources), -1)
    step = _simplex(raw) @ errors
    effect = _delta(baseline).reshape(len(keys), -1)
    amplitude = np.linalg.norm(step, axis=1)
    reference = np.linalg.norm(effect, axis=1)
    cosine = np.sum(step * effect, axis=1) / np.maximum(amplitude * reference, EPS)
    ratio = amplitude / np.maximum(reference + amplitude, EPS)
    nearest = distance.min(axis=1)
    groups = tuple(s.group for s in state.sources)
    stability = np.zeros(len(keys))
    if len(set(groups)) > 1:
        dispersion = np.zeros(len(keys))
        for keep, weights in _deletions(state.operator, raw, groups):
            dispersion += np.sum((step - weights @ errors[keep]) ** 2, axis=1)
        dispersion /= len(set(groups))
        stability = amplitude**2 / np.maximum(amplitude**2 + dispersion, EPS**2)
    x = np.column_stack((stability, ratio, cosine, nearest / (1.0 + nearest)))
    require(np.isfinite(x).all() and np.isfinite(step).all(), "nonfinite features")
    return x, step.reshape(len(keys), 5, 256)


@dataclass(frozen=True)
class _Rule:
    # First coefficient is the intercept. None means explicit abstention.
    coefficients: tuple[float, ...]
    cutoff: float | None
    constant: float

    def gains(self, x):
        if self.cutoff is None:
            return np.zeros(len(x))
        values = _estimate(self.coefficients, x)
        return np.where(values >= self.cutoff, values, 0.0)


def _estimate(coefficients, x):
    return np.clip(coefficients[0] + x @ coefficients[1:], 0.0, 1.0)


def _fit(x, energy, alignment):
    """Minimize residual energy directly, without dividing by each tiny step."""
    total = float(energy.sum())
    if total <= EPS**2:
        return (0.0,) * (x.shape[1] + 1)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    system = design.T @ ((energy / total)[:, None] * design)
    system[1:, 1:] += RIDGE * np.eye(x.shape[1])
    coef = np.linalg.solve(system, design.T @ (alignment / total))
    # Fold centering into the intercept. No calibration rows are retained.
    coef[1:] /= scale
    coef[0] -= center @ coef[1:]
    require(np.isfinite(coef).all(), "nonfinite controller")
    return tuple(map(float, coef))


def _crossfit(x, energy, alignment, groups):
    """Hold out both phrasings of each topic, including from standardization."""
    predictions = np.empty(len(x))
    for group in sorted(set(groups)):
        held = np.asarray([g == group for g in groups])
        coef = _fit(x[~held], energy[~held], alignment[~held])
        predictions[held] = _estimate(coef, x[held])
    return predictions


def _learn(x, energy, alignment, groups):
    predicted = _crossfit(x, energy, alignment, groups)
    threshold, best = None, 0.0
    # Compare against zero correction. Exact ties favour the stricter rule.
    for cutoff in CUTOFFS:
        gain = np.where(predicted >= cutoff, predicted, 0.0)
        change = float(np.sum(energy * gain**2 - 2 * alignment * gain))
        if change < best:
            threshold, best = cutoff, change
    total = float(energy.sum())
    constant = float(np.clip(alignment.sum() / total, 0, 1)) if total > EPS**2 else 0.0
    return _Rule(_fit(x, energy, alignment), threshold, constant)


def _tuning_panel(memory, rows):
    """Reconstruct calibration keys and base predictions from verified prefixes."""
    require(
        type(rows) is tuple and 12 <= len(rows) <= 128 and len(rows) % 2 == 0,
        "paired tuning measurements",
    )
    reader = memory._reader
    prior = reader._memory.snapshot(
        reader._owner, MODES[0], reader._cut, expected=reader._generation
    )
    support = memory._state.sources
    sources = {s.source for s in support} | {w.source for w in prior}
    topics = {s.group for s in support} | {w.group for w in prior}
    prefixes = {s.prefix for s in support} | {_prefix_id(w.array()[:2]) for w in prior}
    examples = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        s, prefix, observed = memory._measure(a, b, partition="tune")
        require(
            s.source not in sources
            and s.group not in topics
            and s.prefix not in prefixes,
            "tuning overlap",
        )
        sources.add(s.source)
        prefixes.add(s.prefix)
        examples.append((s, prefix, observed))
    examples.sort(key=lambda entry: entry[0].source)
    groups = tuple(s.group for s, _, _ in examples)
    require(
        all(groups.count(g) == 2 for g in set(groups)), "two tuning pairs per topic"
    )
    outputs = []
    for s, prefix, _ in examples:
        session = reader.capture(
            reader._owner, reader._cut, prefix, s.source, expected=reader._generation
        )
        outputs.append(
            session.advance(MetabolicState(1.0, 0.0), expected_pin=session.pin)
        )
    keys, baseline = _pilot(reader, outputs)
    residual = np.stack([e[2] for e in examples]) - _delta(baseline)
    evidence = _pin([s.receipt() for s, _, _ in examples])
    return keys, baseline, residual, groups, evidence


def _calibration(memory, rows):
    keys, baseline, residual, groups, evidence = _tuning_panel(memory, rows)
    x, step = _features(memory._state, keys, baseline)
    energy = np.sum(step * step, axis=(1, 2))
    alignment = np.sum(step * residual, axis=(1, 2))
    return x, energy, alignment, groups, evidence


@dataclass(frozen=True)
class SelectiveRead:
    status: str
    generation: str
    base: ErrorRead | None = None
    gain: float | None = None
    proposal: Forecast | None = None


class SelectiveReader:
    """Single-writer diagnostic reader bound to an exact HKB-10 generation."""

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
        x, energy, alignment, groups, self._tuning = _calibration(memory, rows)
        self._rule = _learn(x, energy, alignment, groups)
        self._ablated = _learn(x[:, 1:], energy, alignment, groups)
        self._generation = self._seal()
        require(self.current(), "concurrent revision")

    @property
    def generation(self):
        return self._generation

    def _seal(self):
        return _pin(
            [
                VERSION,
                self._version,
                self._tuning,
                asdict(self._rule),
                asdict(self._ablated),
            ]
        )

    def current(self):
        try:
            return (
                self._version == self._memory.generation
                and self._memory.current()
                and self._seal() == self.generation
            )
        except (ValueError, AttributeError, TypeError):
            return False

    def capture(self, owner, cut, prefix, source, *, expected):
        require(expected == self.generation and self.current(), "stale selector")
        reader = self._memory._reader
        base = reader.capture(owner, cut, prefix, source, expected=reader._generation)
        return _Session(self, base)


class _Session:
    def __init__(self, reader, base):
        self._reader = reader
        self._generation = reader.generation
        self._base = base
        self._pin = _pin([VERSION, self._generation, base.pin])

    @property
    def pin(self):
        return self._pin

    def advance(self, state, *, expected_pin):
        selector, gen = self._reader, self._generation
        if not selector.current() or selector.generation != gen:
            return SelectiveRead("stale", gen)
        if type(expected_pin) is not str or expected_pin != self.pin:
            return SelectiveRead("wrong_observation", gen)
        base = self._base.advance(state, expected_pin=self._base.pin)
        if base.status != "evaluated":
            return SelectiveRead(base.status, gen, base)
        if not all(f.status == "inferred" for f in base.forecasts):
            return SelectiveRead("base_refusal", gen, base)
        memory = selector._memory
        keys, original = _pilot(memory._reader, [base])
        features, step = _features(memory._state, keys, original)
        gain = float(selector._rule.gains(features)[0]) if np.any(step) else 0.0
        if not selector.current() or selector.generation != gen:
            return SelectiveRead("stale", gen)
        if gain == 0:
            return SelectiveRead("abstained", gen, base, gain)
        updated = original[0, 0] + gain * step[0]
        proposal = Forecast(
            "unqualified",
            gen,
            MODES[0],
            self.pin,
            tuple(tuple(map(float, row)) for row in updated),
        )
        return SelectiveRead("diagnostic", gen, base, gain, proposal)
