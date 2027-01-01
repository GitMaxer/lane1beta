"""Distributed role operators, chart changes and discovery of conditional path laws."""
from dataclasses import dataclass
from hashlib import blake2b
from itertools import product
from types import MappingProxyType
import numpy as np
from .core import Answer, Law, inspect, read


def anchor(name, width, seed=0):
    """Stable unit bipolar address. No link, rank or vocabulary position in the key."""
    if type(width) is not int or width < 2:
        raise ValueError("invalid width")
    key = blake2b(f"hkb01/{seed}/{name}".encode(), digest_size=16).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))
    return (2.0 * rng.integers(0, 2, width) - 1.0) / np.sqrt(width)


def _freeze(a):
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Transport:
    left: np.ndarray
    right: np.ndarray
    rank: int
    fit_rms: float

    @classmethod
    def fit(cls, x, y, method):
        if method not in ("dual", "hebb"):
            raise ValueError(method)
        # Row coordinates. Dual addresses remove cross-talk on the supported span.
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        good = s > s[0] * 1e-10
        scale = (1 / s[good]) if method == "dual" else s[good]
        left = vt[good].T * scale
        right = u[:, good].T @ y
        rms = float(np.sqrt(np.mean(np.sum(((x @ left) @ right - y)**2, axis=1))))
        return cls(_freeze(left), _freeze(right), int(good.sum()), rms)

    def apply(self, states):
        return (states @ self.left) @ self.right

    @property
    def nbytes(self):
        return self.left.nbytes + self.right.nbytes


class Chart:
    """A local vocabulary is supplied before the query, never pruned by the answer."""
    def __init__(self, world, scope, vocabulary, roles, width=128, seed=0, method="dual"):
        self.version = world.version
        self.scope, self.width, self.seed = scope, width, seed
        self.names = tuple(sorted(set(vocabulary)))
        if not self.names or any(k not in world.entities for k in self.names):
            raise ValueError("empty or unknown vocabulary")
        self.positions = MappingProxyType({key: i for i, key in enumerate(self.names)})
        self.codes = _freeze(np.stack([anchor(k, width, seed) for k in self.names]))
        self.kinds = tuple(world.entities[k] for k in self.names)
        ops = {}
        for role in sorted(set(roles)):
            if not world.schema[role].functional:
                raise ValueError("this chart requires functional steps")
            rows = []
            for name in self.names:
                values = {f.obj for f in world.lookup(scope, name, role)}
                if len(values) > 1:
                    raise ValueError("conflicting transport row")
                if values:
                    target = values.pop()
                    if target not in self.positions:
                        raise ValueError("incomplete chart vocabulary")
                    rows.append((self.positions[name], self.positions[target]))
            if rows:
                a, b = np.asarray(rows).T
                ops[role] = Transport.fit(self.codes[a], self.codes[b], method)
        self.ops = MappingProxyType(ops)

    def encode(self, names):
        return self.codes[[self.positions[k] for k in names]]

    def follow(self, states, path):
        z = np.asarray(states, dtype=float)
        if z.ndim != 2 or z.shape[1] != self.width or not np.isfinite(z).all():
            raise ValueError("invalid query vectors")
        for r in path:
            z = self.ops[r].apply(z)
        return z

    def decode(self, states, target):
        slots = [i for i, typ in enumerate(self.kinds) if typ == target]
        if not slots:
            return [None] * len(states)
        scores = states @ self.codes[slots].T
        best = scores.max(axis=1, keepdims=True)
        unique = (scores >= best-1e-10).sum(axis=1) == 1
        return [self.names[slots[j]] if ok and s > 1e-10 else None
                for j, ok, s in zip(scores.argmax(axis=1), unique, best[:, 0])]

    @property
    def nbytes(self):
        return self.codes.nbytes + sum(op.nbytes for op in self.ops.values())


@dataclass(frozen=True)
class LocalFrame:
    """UMK prototype. Q has orthonormal columns in global coordinates."""
    q: np.ndarray

    @classmethod
    def around(cls, points):
        x = np.asarray(points, dtype=float)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("invalid local anchors")
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        if not s[0]:
            raise ValueError("zero span")
        return cls(_freeze(vt[s > 1e-10*s[0]].T.copy()))

    def step(self, op, local):
        """Return projected result and the absolute lost norm per active state."""
        full = op.apply(local @ self.q.T)
        projected = full @ self.q
        return projected, np.linalg.norm(full - projected @ self.q.T, axis=-1)

    def expand(self, op):
        return LocalFrame.around(np.vstack([self.q.T, op.apply(self.q.T)]))


@dataclass(frozen=True)
class Selection:
    law: Law | None
    status: str
    ranking: tuple
    support: int
    checked: int


def discover(world, training, validation, *, head, guard, candidates, min_rows=8):
    """Fit on one scope and veto against a second one. No fallback on the veto set."""
    if min_rows < 1:
        raise ValueError("min_rows must be positive")
    if any(c.version != world.version or head in c.ops for c in (training, validation)):
        raise ValueError("stale chart or target operator present")
    if training.scope == validation.scope or set(training.names) & set(validation.names):
        raise ValueError("overlapping entity panels")
    roles = tuple(sorted(set(candidates)))
    if not roles or head in roles or guard[0] in roles:
        raise ValueError("invalid candidate roles")

    def groups(chart):
        return {f.source for f in world.facts if f.scope == chart.scope}
    a, b = groups(training), groups(validation)
    if a & b:
        raise ValueError("overlapping source panels")

    def examples(chart):
        for k in chart.names:
            flags = world.lookup(chart.scope, k, guard[0])
            if {f.obj for f in flags} != {guard[1]}:
                continue
            targets = world.lookup(chart.scope, k, head)
            if len({f.obj for f in targets}) == 1:
                yield k, targets[0].obj

    train, check = list(examples(training)), list(examples(validation))
    if min(len(train), len(check)) < min_rows:
        return Selection(None, "insufficient", (), len(train), len(check))
    if any(r not in training.ops for r in roles):
        return Selection(None, "missing_operator", (), len(train), 0)
    x, y = zip(*train)
    start, truth = training.encode(x), training.encode(y)
    scores = []
    for path in product(roles, repeat=2):
        law = Law(head, path, head, guard)
        world.check(law, x[0])
        predicted = training.follow(start, path)
        norms = np.maximum(1e-12, np.linalg.norm(predicted, axis=1))
        score = float(np.mean((predicted*truth).sum(axis=1)/norms))
        scores.append((score, path))
    ranked = tuple(sorted(scores, reverse=True))
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 1e-8:
        return Selection(None, "ambiguous", ranked, len(train), 0)
    # Both fit and review heads must be independently sourced from their proofs.
    law = Law(f"{head}/{guard[0]}/{guard[1]}", ranked[0][1], head, guard)
    checked = 0
    for chart, examples_ in ((training, train), (validation, check)):
        for k, _ in examples_:
            rows = inspect(world, law, chart.scope, k)
            if not rows or any(t.status != "supported" for t in rows):
                return Selection(None, "veto", ranked, len(train), checked)
            if chart is validation:
                checked += 1
    pins = tuple((c.scope, world.scope_versions[c.scope]) for c in (training, validation))
    bound = Law(law.key, law.path, head, guard, tuple(sorted(a | b)), pins)
    return Selection(bound, "selected", ranked, len(train), checked)


@dataclass(frozen=True)
class Prediction:
    status: str
    value: str | None
    geometric: str | None
    proof: Answer


def qualified_read(world, chart, laws, subject, state=None):
    """Only concordant values are exposed. A ranking error is not a law collision."""
    if world.version != chart.version:
        raise ValueError("stale chart")
    proof = read(world, laws, chart.scope, subject)
    if len(proof.values) != 1:
        return Prediction(proof.status, None, None, proof)
    z = chart.encode([subject]) if state is None else np.asarray(state, dtype=float)
    if z.shape != (1, chart.width):
        raise ValueError("expected one state")
    candidate = None
    for t in proof.traces:
        if t.expected is None:
            continue
        if any(r not in chart.ops for r in t.law.path):
            return Prediction("missing_operator", None, None, proof)
        target = world.schema[t.law.head].target
        candidate = chart.decode(chart.follow(z, t.law.path), target)[0]
        if candidate != t.expected:
            return Prediction("geometry_disagrees", None, candidate, proof)
    return Prediction(proof.status, candidate, candidate, proof)


@dataclass(frozen=True)
class Alternatives:
    status: str
    value: str | None
    distribution: tuple[tuple[str, float], ...]
    branches: tuple[Prediction, ...]
    error: float | None


def alternatives(world, chart, laws, options, *, tolerance=1e-8):
    """Preserve correlated (subject, condition, path) branches through transport.

    The caller supplies the complete finite set of alternatives. We never infer
    their probabilities from the model's best match or redistribute lost mass.
    """
    options = tuple(options)
    laws = tuple(laws)
    weights = np.array([p for _, p in options], dtype=float)
    if (not len(options) or not np.isfinite(weights).all() or (weights <= 0).any()
            or abs(weights.sum() - 1) > 1e-12):
        raise ValueError("positive masses must sum to one")
    if not 0 < tolerance < 1:
        raise ValueError("invalid tolerance")
    rows = tuple(qualified_read(world, chart, laws, subject) for subject, _ in options)
    if any(row.value is None for row in rows):
        return Alternatives("unresolved", None, (), rows, None)
    # The same projection error can mask different mixtures if rank is lost.
    codes = chart.codes
    if len(codes) > chart.width or np.linalg.matrix_rank(codes, tol=1e-10) < len(codes):
        return Alternatives("rank_loss", None, (), rows, None)
    mixture = np.zeros(chart.width)
    exact = np.zeros(len(chart.names))
    for (name, p), row in zip(options, rows):
        routes = [t.law.path for t in row.proof.traces if t.expected is not None]
        # All active routes already agree on this branch. Count its mass once.
        mixture += p * chart.follow(chart.encode([name]), routes[0])[0]
        exact[chart.positions[row.value]] += p
    coefficients = mixture @ np.linalg.pinv(codes, rcond=1e-10)
    error = float(np.linalg.norm(coefficients - exact, 1))
    if error > tolerance:
        return Alternatives("distorted", None, (), rows, error)
    dist = tuple((k, float(w)) for k, w in zip(chart.names, exact) if w > 0)
    if len(dist) > 1:
        return Alternatives("ambiguous", None, dist, rows, error)
    return Alternatives("consensus", dist[0][0], dist, rows, error)
