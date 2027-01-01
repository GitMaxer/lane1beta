"""Read-only local class charts, retained alternatives and sequential rare-case search."""
from dataclasses import dataclass
import numpy as np
from .core import digest
from .semantic import Panel, Query, SemanticModel, _readonly


def _unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))


def _fixed(panel):
    if (len(panel.view.classes) < 2 or
            any(q.candidates != panel.view.classes for q in panel.queries)):
        raise ValueError("fixed, ordered class vocabulary required")


@dataclass(frozen=True)
class Witness:
    scope: str
    subject: str
    value: str
    evidence: tuple
    sources: tuple
    inputs: tuple
    predicted: str | None = None


@dataclass(frozen=True)
class ExceptionBank:
    version: str
    relation: str
    entries: tuple

    @classmethod
    def capture(cls, world, panel, protected=(), *, predictions=None):
        _fixed(panel)
        protected = frozenset(protected)
        if predictions is not None and (len(predictions) != len(panel.queries)
                                        or not set(predictions) <= set(panel.view.classes)):
            raise ValueError("invalid reference predictions")
        if not panel.labels or not set(protected) <= set(panel.view.classes):
            raise ValueError("expected observed cases and known protected values")
        if panel != panel.view.extract(world, panel.queries, training=True):
            raise ValueError("stale or modified evidence")
        entries = []
        for i, (q, label, refs) in enumerate(zip(panel.queries, panel.labels, panel.evidence)):
            value = q.candidates[label]
            predicted = None if predictions is None else predictions[i]
            if value in protected or (predicted is not None and predicted != value):
                rows = world.lookup(q.scope, q.subject, panel.view.relation)
                entries.append(Witness(q.scope, q.subject, value, tuple(f.key for f in rows),
                                       tuple(sorted({f.source for f in rows})), refs, predicted))
        return cls(world.version, panel.view.relation, tuple(entries))

    def resolve(self, world):
        if self.version != world.version:
            raise ValueError("stale witnesses, rebuild on new snapshot")
        return tuple(tuple(world.records[k] for k in e.evidence) for e in self.entries)


@dataclass(frozen=True)
class Reading:
    panel: Panel
    base: np.ndarray
    wide: np.ndarray
    narrow: np.ndarray
    mixed: np.ndarray
    pair: np.ndarray
    protected: tuple
    similarity: np.ndarray
    support: tuple
    model: str

    def alternatives(self, index):
        q = self.panel.queries[index]
        if not self.support[index][0]:
            return ()
        return tuple(q.candidates[j] for j in self.pair[index])


class LocalAtlas:
    def __init__(self, world, training, protected, *, wide=64, narrow=16):
        _fixed(training)
        if type(narrow) is not int or type(wide) is not int or not 1 <= narrow < wide:
            raise ValueError("expected two increasing positive scales")
        protected = frozenset(protected)
        self.bank = ExceptionBank.capture(world, training, protected)
        self.protected = tuple(i for i, c in enumerate(training.view.classes) if c in protected)
        if not 0 < len(self.protected) < len(training.view.classes):
            raise ValueError("expected a proper protected subset")
        self.base = SemanticModel(training)
        self.x = _readonly(_unit(self.base.x))
        self.wide, self.narrow = wide, narrow
        self.key = digest([self.base.key, self.protected, wide, narrow])

    def read(self, panel, *, projection=True):
        _fixed(panel)
        scores = self.base.scores(panel)
        # One-hot targets: squared distances invert to affine ridge outputs.
        z = (scores - scores.mean(1, keepdims=True)) / 2 + 1 / scores.shape[1]
        p = z.clip(0)
        p /= p.sum(1, keepdims=True)
        x = _unit(self.base.space.transform(panel.records, "adaptive"))
        sim = x @ self.x.T
        gram = self.x @ self.x.T if projection else None
        broad, local, support = p.copy(), p.copy(), []
        for i, row in enumerate(sim):
            if np.linalg.norm(x[i]) < 1e-10 or row.max() < 1e-10:
                support.append((0, 0, 0))
                continue
            start = -min(self.wide, len(row))
            cutoff = max(1e-10, np.partition(row, start)[start])
            idx = np.flatnonzero(row >= cutoff - 1e-11)
            y = self.base.y[idx]
            broad[i] = (y.sum(0) + 32*p[i]) / (len(idx)+32)
            # Inner products on span of centered local class centroids.
            # Only use the small class Gram matrix for the eigendecomposition.
            dist = 1 - row[idx]
            rank = 0
            if projection:
                a = y - y.mean(0)
                ka = gram[np.ix_(idx, idx)] @ a
                vals, axes = np.linalg.eigh(a.T @ ka)
                keep = vals > max(1e-10, vals.max()*1e-9)
                proj = (ka - row[idx] @ a) @ (axes[:, keep] / np.sqrt(vals[keep]))
                dist += .5 * np.square(proj).sum(1)
                rank = int(keep.sum())
            k = min(self.narrow, len(idx)) - 1
            near = dist <= np.partition(dist, k)[k] + 1e-10
            local[i] = (y[near].sum(0) + 16*broad[i]) / (near.sum()+16)
            support.append((len(idx), int(near.sum()), rank))
        mixed = .50*p + .20*broad + .30*local
        # Reserve at most the second slot. Relative local mass prevents giving
        # an unseen protected value a slot merely because it was declared.
        pair = np.argsort(-mixed, axis=1, kind="stable")[:, :2].copy()
        rare = self.protected
        prior = self.base.my[list(rare)].sum()
        for i, row in enumerate(mixed):
            if not support[i][0] or any(j in rare for j in pair[i]):
                continue
            mass = row[list(rare)].sum()
            if mass > 0 and mass >= .8*prior:
                pair[i, 1] = rare[int(np.argmax(row[list(rare)]))]
        return Reading(panel, *map(_readonly, (p, broad, local, mixed, pair)), rare,
                       _readonly(x @ x.T), tuple(support),
                       self.key if projection else digest([self.key, "cosine-only"]))


@dataclass(frozen=True)
class Request:
    snapshot: str
    model: str
    step: int
    index: int
    question: Query


class ActiveSearch:
    """One outstanding request. All answers are external measurements, never Map writes."""
    def __init__(self, reading, budget):
        n = len(reading.panel.queries)
        if type(budget) is not int or not 0 <= budget <= n:
            raise ValueError("invalid budget")
        self.reading, self.budget = reading, budget
        self._eligible = np.array([s[0] > 0 for s in reading.support])
        self._sum = 4*reading.mixed[:, reading.protected].sum(1)
        self._count = np.full(n, 4.)
        self._pending, self._history = None, []

    @property
    def history(self):
        return tuple(self._history)

    def _priority(self):
        return self._sum / self._count

    def _feedback(self, i, hit):
        return hit

    def ask(self):
        if self._pending is not None:
            return self._pending
        if not self._eligible.any() or len(self._history) == self.budget:
            return None
        score = self._priority()
        i = int(np.argmax(np.where(self._eligible, score.round(12), -np.inf)))
        r = self.reading
        self._pending = Request(r.panel.version, r.model, len(self._history), i, r.panel.queries[i])
        return self._pending

    def observe(self, world, request, label):
        if (request is None or request != self._pending or world.version != request.snapshot or
                label not in request.question.candidates):
            raise ValueError("stale, invalid or unsolicited measurement")
        i = request.index
        hit = request.question.candidates.index(label) in self.reading.protected
        kernel = np.maximum(0, self.reading.similarity[i])**8
        self._sum += kernel * self._feedback(i, hit)
        self._count += kernel
        self._eligible[i] = False
        self._history.append((request, label))
        self._pending = None


def _reserve(reading):
    pair = np.argsort(-reading.mixed, axis=1, kind="stable")[:, :2].copy()
    ratio = np.zeros(len(pair))
    best = np.zeros(len(pair), dtype=int)
    for i, (row, choices) in enumerate(zip(reading.mixed, pair)):
        if not reading.support[i][0] or any(j in reading.protected for j in choices):
            continue
        rare = list(reading.protected)
        best[i] = rare[int(np.argmax(row[rare]))]
        ratio[i] = row[best[i]] / max(row[choices[1]], 1e-12)
    return pair, ratio.round(12), best


@dataclass(frozen=True)
class PairGuard:
    """Limit empirical harm to common labels on a disjoint calibration block."""
    model: str
    subjects: frozenset
    threshold: float
    common: int
    losses: int

    @classmethod
    def fit(cls, reading, labels, limit=.04):
        if not 0 <= limit < 1 or len(labels) != len(reading.panel.queries):
            raise ValueError("invalid calibration")
        ys = np.array([q.candidates.index(v) for q, v in zip(reading.panel.queries, labels)])
        pair, ratio, _ = _reserve(reading)
        common = int((~np.isin(ys, reading.protected)).sum())
        losses = np.sort(ratio[(ratio > 0) & (pair[:, 1] == ys)])[::-1]
        allowed = int(limit*common)
        threshold = float(losses[allowed]) if allowed < len(losses) else 0.
        if common == 0:
            threshold = float("inf")
        return cls(reading.model, frozenset(q.subject for q in reading.panel.queries),
                   threshold, common, int((losses > threshold).sum()))

    def apply(self, reading):
        if (reading.model != self.model or not self.subjects.isdisjoint(
                q.subject for q in reading.panel.queries)):
            raise ValueError("wrong model or calibration overlap")
        pair, ratio, best = _reserve(reading)
        change = ratio > self.threshold
        pair[change, 1] = best[change]
        return tuple(() if not s[0] else tuple(q.candidates[j] for j in row)
                     for row, q, s in zip(pair, reading.panel.queries, reading.support))


def uncertain_priority(reading, mass):
    p = reading.base
    entropy = -(p * np.log(p.clip(1e-12))).sum(1) / np.log(p.shape[1])
    return np.sqrt(np.maximum(0, mass * entropy))


class UncertainSearch(ActiveSearch):
    """Update protected mass by local prediction residuals, then combine with entropy."""
    def __init__(self, reading, budget):
        super().__init__(reading, budget)
        self._prior = reading.mixed[:, reading.protected].sum(1)
        self._sum.fill(0.)

    def _priority(self):
        mass = (self._prior + self._sum / self._count).clip(0, 1)
        return uncertain_priority(self.reading, mass)

    def _feedback(self, i, hit):
        return hit - self._prior[i]
