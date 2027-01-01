"""Role-conditioned coordinates and read-only proposals for missing elementary edges."""
from dataclasses import dataclass
from itertools import combinations
from math import ceil
import numpy as np
from .core import Map, digest


@dataclass(frozen=True)
class Query:
    scope: str
    subject: str
    candidates: tuple[str, ...]

    def __post_init__(self):
        if (type(self.candidates) is not tuple or len(self.candidates) < 2 or
                len(set(self.candidates)) != len(self.candidates)):
            raise ValueError("use at least two distinct candidates")


def _follow(world, scope, start, path):
    key, evidence = start, []
    for role in path:
        spec = world.schema[role]
        if not spec.functional or spec.domain != world.entities[key]:
            raise ValueError("semantic paths must be typed and functional")
        rows = world.lookup(scope, key, role)
        if not rows:
            return None, tuple(evidence)
        if len({r.obj for r in rows}) != 1:
            raise ValueError("contradictory coordinate")
        evidence.extend(f.key for f in rows)
        key = rows[0].obj
    return key, tuple(evidence)


@dataclass(frozen=True)
class View:
    """Positive categorical paths. Empty target paths mean a declared class vocabulary."""
    relation: str
    inputs: tuple[tuple[str, ...], ...]
    outputs: tuple[tuple[str, ...], ...] = ()
    classes: tuple[str, ...] = ()

    def __post_init__(self):
        paths = self.inputs + self.outputs
        if not self.inputs or len(set(self.inputs)) != len(self.inputs):
            raise ValueError("missing or duplicate input")
        if any(not p or self.relation in p or type(p) is not tuple for p in paths):
            raise ValueError("empty path or direct target leakage")
        if bool(self.outputs) == bool(self.classes) or len(set(self.classes)) != len(self.classes):
            raise ValueError("provide target paths or distinct classes")

    def extract(self, world: Map, queries, *, training=False, hide=None):
        """Suppress specified input paths before lookup, keeping honest evidence lists."""
        queries = tuple(queries)
        if not queries or len({(q.scope, q.subject) for q in queries}) != len(queries):
            raise ValueError("empty sample or duplicated question")
        hide = ((),)*len(queries) if hide is None else tuple(hide)
        if len(hide)!=len(queries) or any(type(i) is not int or not 0<=i<len(self.inputs)
                                           for row in hide for i in row):
            raise ValueError("invalid input masks")
        rel = world.schema[self.relation]
        if not rel.functional:
            raise ValueError("one target per question required")
        records, targets, keys, dependencies = [], [], [], []
        for q, masked in zip(queries, hide):
            if world.entities[q.subject] != rel.domain or any(
                    world.entities[k] != rel.target for k in q.candidates):
                raise ValueError("entity type mismatch")
            observed = world.lookup(q.scope, q.subject, self.relation)
            if training:
                vals = {r.obj for r in observed}
                if len(vals) != 1 or not vals.issubset(q.candidates):
                    raise ValueError("training requires one supported label")
                keys.append(q.candidates.index(next(iter(vals))))
            elif observed:
                raise ValueError("target still present")
            used = set()
            def get(start, path):
                val, refs = _follow(world, q.scope, start, path)
                used.update(refs)
                return val
            records.append(tuple(None if j in masked else get(q.subject, p)
                                 for j,p in enumerate(self.inputs)))
            if self.classes:
                if set(self.classes) != set(q.candidates):
                    raise ValueError("class vocabulary mismatch")
                targets.append(tuple((k,) for k in q.candidates))
            else:
                block = tuple(tuple(get(k, p) for p in self.outputs) for k in q.candidates)
                if any(None in coords for coords in block):
                    raise ValueError("incomplete candidate coordinates")
                targets.append(block)
            dependencies.append(tuple(sorted(used)))
        return Panel(world.version, self, queries, tuple(records), tuple(targets),
                     tuple(keys), tuple(dependencies))


@dataclass(frozen=True)
class Panel:
    version: str
    view: View
    queries: tuple
    records: tuple
    targets: tuple
    labels: tuple
    evidence: tuple


def _levels(rows):
    return tuple(tuple(sorted({x for x in col if x is not None})) for col in zip(*rows))


def _onehot(rows, levels):
    if any(len(r) != len(levels) for r in rows):
        raise ValueError("invalid feature width")
    return [np.asarray([[x == level for level in alphabet] for x in col], dtype=float)
            for col, alphabet in zip(zip(*rows), levels)]


def _targets(panel, levels):
    blocks = []
    for row in panel.targets:
        axes = _onehot(row, levels)
        if any((v.sum(axis=1) != 1).any() for v in axes):
            raise ValueError("target feature outside training vocabulary")
        blocks.append(np.hstack(axes))
    return np.stack(blocks)


def _readonly(array):
    array.setflags(write=False)
    return array


class Coordinates:
    """Centered one-hot blocks and pairwise tensor products. Unknown maps to zero."""
    def __init__(self, rows, y):
        self.levels = _levels(rows)
        parts = _onehot(rows, self.levels)
        self.centers, self.scales = [], []
        for values in parts:
            count = values.sum()
            center = values.sum(axis=0) / max(count, 1)
            self.centers.append(_readonly(center))
            self.scales.append(float(max(.2, 1 - center @ center)**.5))
        self.terms = tuple((j,) for j in range(len(parts))) + tuple(combinations(range(len(parts)), 2))
        yc = y - y.mean(axis=0)
        norm = np.linalg.norm(yc.T @ yc)
        scores = []
        for block in self.blocks(rows):
            z = block - block.mean(axis=0)
            denom = np.linalg.norm(z.T @ z) * norm
            scores.append(float(np.linalg.norm(z.T @ yc)**2 / denom) if denom > 1e-12 else 0.)
        scores = np.asarray(scores)
        self.weights = _readonly(scores / max(float(scores.max()), 1e-12))

    def blocks(self, rows):
        parts = _onehot(rows, self.levels)
        inputs = [(x - x.sum(axis=1, keepdims=True)*mean) / scale
                  for x, mean, scale in zip(parts, self.centers, self.scales)]
        yield from inputs
        for a,b in combinations(inputs, 2):
            yield (a[:, :, None] * b[:, None, :]).reshape(len(rows), -1)

    def transform(self, rows, method):
        if method not in ("adaptive", "linear", "uniform", "neighbors", "prior"):
            raise ValueError(method)
        parts = []
        for i, block in enumerate(self.blocks(rows)):
            if method in ("linear", "neighbors", "prior") and i >= len(self.levels):
                break
            parts.append(block * self.weights[i] if method == "adaptive" else block)
        return np.hstack(parts)


@dataclass(frozen=True)
class Proposal:
    scope: str
    subject: str
    relation: str
    choices: tuple[str, ...]
    status: str
    snapshot: str
    model: str
    evidence: tuple[str, ...]
    origin: str = "inferred"


def margins(scores):
    """Competitor score minus own score. Tied maximizers have score zero."""
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    top = np.partition(scores, -2, axis=1)[:, -2:]
    return np.where(scores == top[:, 1:2], top[:, :1], top[:, 1:2]) - scores


@dataclass(frozen=True)
class Calibration:
    model: str
    threshold: float
    subjects: frozenset
    alpha: float
    data: str
    per_class: tuple[tuple[str, float], ...] = ()

    @property
    def key(self):
        content = [self.model, str(self.threshold), sorted(self.subjects), self.alpha, self.data]
        if self.per_class:
            content.append([(key, str(value)) for key,value in self.per_class])
        return digest(content)


class SemanticModel:
    """Fit once per target relation. No side effects on Map, Anchor or Ledger."""
    def __init__(self, training, method="adaptive", *, penalty=.03, permutation=None):
        if not training.labels or not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("labeled data and positive penalty required")
        self.version = training.version
        self.view = training.view
        self.subjects = frozenset(q.subject for q in training.queries)
        self.method = method
        self.levels = ((self.view.classes,) if self.view.classes else
                       _levels([r for group in training.targets for r in group]))
        ys = _targets(training, self.levels)[np.arange(len(training.labels)), training.labels]
        if permutation is not None:
            permutation = np.asarray(permutation)
            if (permutation.ndim != 1 or permutation.dtype.kind not in "iu" or
                    sorted(permutation) != list(range(len(ys)))):
                raise ValueError("expected permutation of rows")
            ys = ys[permutation]
        self.space = Coordinates(training.records, ys)
        if method == "balanced" and not self.view.classes:
            raise ValueError("balancing requires class targets")
        self.embedding = "adaptive" if method == "balanced" else method
        x = self.space.transform(training.records, self.embedding)
        if not x.shape[1]:
            raise ValueError("no observed inputs")
        self.x, self.y = _readonly(x), _readonly(ys)
        if method == "balanced":
            weights = 1.0 / (ys @ ys.sum(0))
            weights /= weights.mean()
            self.mx = _readonly(np.average(x, axis=0, weights=weights))
            self.my = _readonly(np.average(ys, axis=0, weights=weights))
            root = np.sqrt(weights[:,None])
            xc, yc = (x-self.mx)*root, (ys-self.my)*root
        else:
            self.mx, self.my = _readonly(x.mean(0)), _readonly(ys.mean(0))
            xc, yc = x - self.mx, ys - self.my
        reg = penalty * len(x)
        if method not in ("prior", "neighbors"):
            if xc.shape[1] <= len(x):
                b = np.linalg.solve(xc.T @ xc + reg*np.eye(xc.shape[1]), xc.T @ yc)
            else:
                b = xc.T @ np.linalg.solve(xc @ xc.T + reg*np.eye(len(xc)), yc)
            self.coef = _readonly(b)
        self.key = digest([self.version, vars(self.view), [vars(q) for q in training.queries],
                           method, penalty, permutation.tolist() if permutation is not None else None,
                           training.records, training.targets, training.labels])

    def check(self, panel):
        if self.version != panel.version or self.view != panel.view:
            raise ValueError("stale snapshot or different task")
        if panel.labels or not self.subjects.isdisjoint(q.subject for q in panel.queries):
            raise ValueError("overlap with training subjects")

    def scores(self, panel):
        self.check(panel)
        x = self.space.transform(panel.records, self.embedding)
        if self.method == "prior":
            z = np.broadcast_to(self.my, (len(x), len(self.my)))
        elif self.method == "neighbors":
            dist = ((x*x).sum(1)[:,None] + (self.x*self.x).sum(1) - 2*x @ self.x.T)
            # Include ties at the fifth neighbor, independently of training order.
            k = min(5, len(self.x)) - 1
            keep = dist <= np.partition(dist, k, axis=1)[:, k:k+1] + 1e-10
            z = (keep @ self.y) / keep.sum(1, keepdims=True)
        else:
            z = self.my + (x - self.mx) @ self.coef
        candidates = _targets(panel, self.levels)
        return -np.sum((candidates - z[:,None,:])**2, axis=2) / len(self.levels)

    def calibrate(self, panel, labels, alpha=.10, *, protect_classes=False):
        if not 0 < alpha < 1 or len(labels) != len(panel.records):
            raise ValueError("invalid calibration")
        scores = self.scores(panel)
        index = [q.candidates.index(v) for q,v in zip(panel.queries, labels)]
        losses = margins(scores)[np.arange(len(index)), index]
        rank = ceil((len(index)+1)*(1-alpha))
        threshold = float(np.sort(losses)[rank-1]) if rank <= len(index) else float("inf")
        pin = digest([[vars(q) for q in panel.queries], panel.records, panel.targets, list(labels)])
        by_class = []
        if protect_classes:
            if not self.view.classes:
                raise ValueError("class protection requires a fixed class vocabulary")
            for key in self.view.classes:
                subset = np.sort(losses[np.asarray(labels) == key])
                k = ceil((len(subset)+1)*(1-alpha))
                local = float(subset[k-1]) if k<=len(subset) else float("inf")
                by_class.append((key, max(local,threshold)))
        return Calibration(self.key, threshold, frozenset(q.subject for q in panel.queries),
                           alpha, pin, tuple(by_class))

    def propose(self, panel, calibration):
        if calibration.model != self.key or not calibration.subjects.isdisjoint(
                q.subject for q in panel.queries):
            raise ValueError("wrong calibrator or calibration overlap")
        scores = self.scores(panel)
        threshold = calibration.threshold
        if calibration.per_class:
            by_class = dict(calibration.per_class)
            threshold = np.array([[by_class[k] for k in q.candidates] for q in panel.queries])
        keep = margins(scores) <= threshold + 1e-10
        result = []
        stamp = calibration.key
        for i, q in enumerate(panel.queries):
            choices = tuple(k for k, ok in zip(q.candidates, keep[i]) if ok)
            if not any(x in level for x,level in zip(panel.records[i], self.space.levels)):
                choices = q.candidates
                status = "no_support"
            else:
                status = {0:"withheld", 1:"hypothesis"}.get(len(choices), "ambiguous")
            result.append(Proposal(q.scope, q.subject, self.view.relation, choices, status,
                                   self.version, stamp, panel.evidence[i]))
        return tuple(result)


def continue_path(world: Map, proposal, suffix):
    """Follow all proposed alternatives without promoting an edge to an observation."""
    if world.version != proposal.snapshot or proposal.origin != "inferred":
        raise ValueError("stale or invalid proposal")
    if not suffix or proposal.relation in suffix:
        raise ValueError("expected an independent path suffix")
    if not proposal.choices or proposal.status == "no_support":
        return ()
    values = set()
    for candidate in proposal.choices:
        value, _ = _follow(world, proposal.scope, candidate, suffix)
        if value is None:
            return ()
        values.add(value)
    return tuple(sorted(values))
