"""Fit 64 named semantic coordinates independently of polarity.

Only supervised training groups shape the map. A separate calibration set
may authorize a proposal for analysis. No method writes factual knowledge.
"""

from dataclasses import dataclass

import numpy as np

from ...microfield.geometry import Microfield
from ..schema import LABELS
from .sensory import Stimulus, freeze

D = len(LABELS)
STATES = 4
TRIADS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.0, 0.5))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def training_weights(axis, scope, groups):
    """Equal mass per category, per independent phrase and then per observation."""
    if axis.ndim != 1 or scope.shape != axis.shape or groups.shape != axis.shape:
        raise ValueError("one category, polarity and source group per row")
    if (
        axis.dtype.kind not in "iu"
        or scope.dtype.kind not in "iu"
        or set(axis) != set(range(D))
        or set(scope) != set(range(STATES))
    ):
        raise ValueError("expected 64 categories and four polarity states")
    _, g, n = np.unique(groups, return_inverse=True, return_counts=True)
    lo = np.full(len(n), D)
    hi = np.full(len(n), -1)
    np.minimum.at(lo, g, axis)
    np.maximum.at(hi, g, axis)
    if np.any(lo != hi) or np.any(np.bincount(lo, minlength=D) < 2):
        raise ValueError("each group needs one category, each category two groups")
    return 1 / (n[g] * np.bincount(lo)[axis])


def geometry(x, target, w, penalty):
    """Weighted ridge with an additional within-class scatter penalty.

    The scatter term pulls different paraphrases of one category together.
    Solve in 64D regardless of the number of sources.
    """
    x = unit(x.astype(float))
    means = (target.T @ (x * w[:, None])) / np.maximum((target.T @ w)[:, None], 1e-10)
    r = x - target @ means
    gram = x.T @ (w[:, None] * x) + penalty * (r.T @ (w[:, None] * r))
    rhs = x.T @ (w[:, None] * (target - 1 / target.shape[1]))
    return freeze(np.linalg.solve(gram + 0.12 * np.eye(D), rhs))


def events(cues, parts):
    """Unique vectors are a computational shortcut, not learned on query frequencies."""
    lengths = np.array([len(c.tokens) + (len(c.parts) if parts else 0) for c in cues])
    values = np.concatenate(
        [np.vstack((c.tokens, c.parts)) if parts else c.tokens for c in cues]
    )
    gains = np.ones(len(values))
    if parts:
        pos = np.arange(len(values)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        gains[pos >= np.repeat([len(c.tokens) for c in cues], lengths)] = 0.45
    # Compare complete 64D rows, preserving the original per-utterance boundaries.
    raw = np.ascontiguousarray(values).view(np.dtype((np.void, D * 4))).ravel()
    _, first, which = np.unique(raw, return_index=True, return_inverse=True)
    return unit(values[first].astype(float)), which, gains, lengths


@dataclass(frozen=True)
class EventField:
    keys: np.ndarray
    effects: np.ndarray
    parts: bool

    @classmethod
    def learn(cls, cues, targets, w, parts):
        keys, index, gain, n = events(cues, parts)
        # Each component votes at most once in a phrase. Inner BPE nodes
        # can reinforce another spelling but never outweigh a full token.
        incidence = np.zeros((len(n), len(keys)), np.float32)
        np.maximum.at(incidence, (np.repeat(np.arange(len(n)), n), index), gain)
        tables = []
        for y in targets:
            support = incidence.T @ (w[:, None] * y)
            conditional = support / (w @ y)[None, :]
            contrast = np.maximum(conditional - conditional.mean(1, keepdims=True), 0)
            tables.append(
                contrast / np.maximum(conditional.sum(1, keepdims=True), 0.01) ** 0.8
            )
        table = np.column_stack(tables)
        keep = np.max(table, axis=1) > 1e-7
        return cls(freeze(keys[keep]), freeze(table[keep]), parts)

    def integrate(self, cues, *, exact=False):
        keys, index, gain, n = events(cues, self.parts)
        if not len(self.keys):
            return np.zeros((len(n), D + STATES))
        response = np.zeros((len(keys), D + STATES))
        for i in range(0, len(keys), 128):
            # One local associative response per cortical vector. No text
            # matching or category IDs cross the input boundary.
            sim = keys[i : i + 128] @ self.keys.T
            winner = sim.argmax(1)
            best = sim[np.arange(len(winner)), winner].clip(0, 1)
            strength = (
                (best >= 1 - 1e-6)
                if exact
                else np.maximum(0, (best - 0.60) / 0.40) ** 2
            )
            response[i : i + len(winner)] = self.effects[winner] * strength[:, None]
        # Saturate repeats as during acquisition.
        rows = np.repeat(np.arange(len(n)), n)
        unique, event = np.unique(rows * len(keys) + index, return_inverse=True)
        scale = np.zeros(len(unique))
        np.maximum.at(scale, event, gain)
        out = np.zeros((len(n), D + STATES))
        np.add.at(
            out, unique // len(keys), response[unique % len(keys)] * scale[:, None]
        )
        return out


@dataclass(frozen=True)
class Proposal:
    matrix: np.ndarray
    polarity: np.ndarray
    accepted: bool

    def __post_init__(self):
        if type(self.accepted) is not bool:
            raise ValueError("a strict admission decision is required")
        for name, size in (("matrix", D), ("polarity", STATES)):
            v = np.asarray(getattr(self, name))
            if (
                v.shape != (size,)
                or v.dtype.kind != "f"
                or not np.isfinite(v).all()
                or np.max(np.abs(v)) > 1e8
            ):
                raise ValueError("invalid proposal values")
            v = freeze(v)
            if self.accepted and (max(v) <= 0 or (v == max(v)).sum() != 1):
                raise ValueError("ambiguous proposal")
            object.__setattr__(self, name, v)

    def microfield(self):
        """One proposed facet only. Alternatives cannot become simultaneous facts."""
        if not self.accepted:
            return Microfield.from_weights({})
        return Microfield.from_weights(
            {self.top_two[0]: TRIADS[int(self.polarity.argmax())]}
        )

    @property
    def top_two(self):
        if not self.accepted:
            return ()
        return tuple(
            LABELS[i]
            for i in np.argsort(-self.matrix, kind="stable")[:2]
            if self.matrix[i] > 0
        )

    @property
    def execution_permitted(self):
        return False


def rank(scores):
    ordered = np.argsort(-scores, axis=1, kind="stable")
    top = np.take_along_axis(scores, ordered[:, :2], axis=1)
    return ordered, top[:, 0], top[:, 0] - top[:, 1]


def support(scores, polarity):
    _, best, gap = rank(scores)
    _, scope, margin = rank(polarity)
    return (best > 1e-7) & (gap > 1e-7) & (scope > 1e-7) & (margin > 1e-7)


def calibrate(scores, polarity, y):
    scores, polarity, y = map(np.asarray, (scores, polarity, y))
    if (
        scores.ndim != 2 or scores.shape[1] != D
        or polarity.shape != (len(scores), STATES)
        or scores.dtype.kind not in "iuf" or polarity.dtype.kind not in "iuf"
        or not np.isfinite(scores).all() or not np.isfinite(polarity).all()
        or y.ndim != 1
        or len(scores) != len(y)
        or y.dtype.kind not in "iu"
        or not len(y)
        or np.any((y < -1) | (y >= D * STATES))
    ):
        raise ValueError("invalid calibration targets")
    order, best, gap = rank(scores)
    correct = order[:, 0] * STATES + polarity.argmax(1) == y
    eligible = support(scores, polarity)
    optimum = None
    grid = np.linspace(0, 1, 21)
    for t in np.r_[0, np.quantile(best, grid)]:
        for m in np.r_[0, np.quantile(gap, grid)]:
            active = eligible & (best >= t) & (gap >= m)
            count = int(active.sum())
            if count >= 8 and correct[active].mean() >= 0.9:
                candidate = (count, float(t), float(m))
                if optimum is None or candidate > optimum:
                    optimum = candidate
    return None if optimum is None else optimum[1:]


def admitted(scores, polarity, gate):
    if gate is None:
        return np.zeros(len(scores), bool)
    _, peak, gap = rank(scores)
    return support(scores, polarity) & (peak >= gate[0]) & (gap >= gate[1])


@dataclass(frozen=True)
class DualGate:
    """A direction with a large margin may still have very little support."""

    angular: tuple | None
    magnitude: tuple | None

    @classmethod
    def fit(cls, raw, polarity, labels):
        return cls(
            calibrate(unit(raw), polarity, labels), calibrate(raw, polarity, labels)
        )

    def decisions(self, raw, polarity):
        angle = admitted(unit(raw), polarity, self.angular)
        length = admitted(raw, polarity, self.magnitude)
        return {"angular": angle, "magnitude": length, "intersection": angle & length}


@dataclass(frozen=True)
class Geometry:
    matrix: np.ndarray
    scope: np.ndarray
    field: EventField | None
    fit_groups: frozenset
    gate: tuple | DualGate | None = None
    retain_length: bool = False

    @classmethod
    def fit(
        cls, cues, axis, scope, groups, *, mode="tree", penalty=1.0, retain_length=False
    ):
        if (
            mode not in ("pooled", "tokens", "tree")
            or not np.isfinite(penalty)
            or penalty < 0
        ):
            raise ValueError("invalid read mode or penalty")
        if (
            not len(cues)
            or not all(isinstance(c, Stimulus) for c in cues)
            or len(cues) != len(axis)
        ):
            raise ValueError("one stimulus per label required")
        axis, scope, groups = map(np.asarray, (axis, scope, groups))
        if groups.dtype.kind not in "iuUS":
            raise ValueError("expected integer or string source groups")
        w = training_weights(axis, scope, groups)
        y, pol = np.eye(D)[axis], np.eye(STATES)[scope]
        field = None
        if mode == "pooled":
            if retain_length:
                raise ValueError("the pooled stimulus has no event magnitude")
            x = np.stack([c.pooled for c in cues])
            state = geometry(x, pol, w, penalty)
        else:
            field = EventField.learn(cues, (y, pol), w, mode == "tree")
            x = field.integrate(cues)[:, :D]
            state = freeze(np.empty((0, STATES)))
        return cls(
            geometry(x, y, w, penalty),
            state,
            field,
            frozenset(groups),
            retain_length=retain_length,
        )

    def scores(self, cues, *, exact=False, rotate=True):
        if not len(cues) or not all(isinstance(c, Stimulus) for c in cues):
            raise ValueError("expected native stimuli")
        if self.field is None:
            x = unit(np.stack([c.pooled for c in cues]).astype(float))
            state = x @ self.scope
        else:
            response = self.field.integrate(cues, exact=exact)
            x = response[:, :D] if self.retain_length else unit(response[:, :D])
            state = response[:, D:]
        return (x @ self.matrix if rotate else x), state

    def calibrated(self, cues, y, groups, *, intersection=False):
        y, groups = map(np.asarray, (y, groups))
        if (
            groups.shape != (len(cues),) or groups.dtype.kind not in "iuUS"
            or y.shape != (len(cues),) or y.dtype.kind not in "iu"
            or self.fit_groups.intersection(groups)
            or len(set(zip(groups, y))) != len(cues)
        ):
            # Repeated state within one source does not constitute a separate
            # calibration observation. Group labels must share the fit domain.
            raise ValueError("calibration requires independent source/state groups")
        if intersection and not self.retain_length:
            raise ValueError("the joint gate requires unnormalized evidence")
        fit_gate = DualGate.fit if intersection else calibrate
        return Geometry(
            self.matrix,
            self.scope,
            self.field,
            self.fit_groups,
            fit_gate(*self.scores(cues), np.asarray(y)),
            self.retain_length,
        )

    def select(self, scores, polarity):
        if isinstance(self.gate, DualGate):
            return self.gate.decisions(scores, polarity)["intersection"]
        return admitted(scores, polarity, self.gate)

    def propose(self, cue):
        a, b = self.scores([cue])
        return Proposal(a[0], b[0], bool(self.select(a, b)[0]))

    @property
    def parameter_bytes(self):
        n = self.matrix.nbytes + self.scope.nbytes
        return (
            n
            if self.field is None
            else n + self.field.keys.nbytes + self.field.effects.nbytes
        )
