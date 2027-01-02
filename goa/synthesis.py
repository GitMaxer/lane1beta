"""G11. Build coordinates from observed response fields. No access to test labels."""
from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement
from math import isfinite
import numpy as np

from hkb.core import digest, _names
from hkb.coordinates import Axis
from hkb.panels import Origin
from hkb.witness import Source, Unresolved
from .boundary import oblique, quadratic


def rows(x):
    return tuple(map(tuple, np.asarray(x, dtype=float).tolist()))


def matrix(x, width):
    a = np.asarray(x, float)
    if a.ndim != 2 or not len(a) or a.shape[1] != width or not np.isfinite(a).all():
        raise ValueError("finite rows of declared width required")
    return a


@dataclass(frozen=True)
class Task:
    name: str
    context: str
    inputs: tuple
    output: Axis

    def __post_init__(self):
        _names(self.name, self.context)
        if (type(self.inputs) is not tuple or not self.inputs
                or len({a.name for a in self.inputs}) != len(self.inputs)
                or any(a.geometry != "line" for a in (*self.inputs, self.output))):
            raise ValueError("distinct Cartesian blocks required")
        if any(a.name == self.output.name for a in self.inputs):
            raise ValueError("target in input")

    @property
    def width(self):
        return sum(a.width for a in self.inputs)


@dataclass(frozen=True)
class Samples:
    task: Task
    source: Source
    ids: tuple
    x: tuple
    y: tuple

    def __post_init__(self):
        if not isinstance(self.source, Source) or type(self.ids) is not tuple:
            raise ValueError("expected source and immutable entity IDs")
        _names(*self.ids)
        x = matrix(self.x, self.task.width)
        y = matrix(self.y, self.task.output.width)
        if (len(x) != len(y) or len(self.ids) != len(x) or len(set(self.ids)) != len(x)
                or len(np.unique(x, axis=0)) != len(x)):
            raise ValueError("one distinct setting and response per entity")
        object.__setattr__(self, "x", rows(x))
        object.__setattr__(self, "y", rows(y))

    @property
    def origin(self):
        return Origin(self.source.groups, frozenset(self.ids),
                      frozenset(digest([v+0. for v in x]) for x in self.x))

    @property
    def pin(self):
        return digest(asdict(self))

    def arrays(self, task):
        if task != self.task:
            raise ValueError("task, units or version changed")
        return np.asarray(self.x), np.asarray(self.y)


def independent(task, block, previous):
    x, y = block.arrays(task)
    return x, y, previous.separate(block.origin)


def _distance(x, points):
    # Avoid an n*m*d temporary for nearest-neighbour support.
    return np.sqrt(np.maximum(0., (x*x).sum(1)[:, None]+(points*points).sum(1)-2*x@points.T))


@dataclass(frozen=True)
class Support:
    offset: tuple
    scale: tuple
    points: tuple
    radius: float

    @classmethod
    def fit(cls, x):
        offset, scale = x.mean(0), x.std(0)
        if (scale < 1e-10).any():
            raise Unresolved("an input was not excited")
        z = (x-offset)/scale
        d = _distance(z, z)
        radius = float(1.6*np.quantile(np.partition(d, 3, axis=1)[:, 3], .95))
        return cls(tuple(offset.tolist()), tuple(scale.tolist()), rows(z), radius)

    def normalize(self, x):
        return (x-self.offset)/self.scale

    def accepts(self, z):
        p = np.asarray(self.points)
        inside = ((z >= p.min(0)-.16) & (z <= p.max(0)+.16)).all(axis=1)
        return inside & (np.min(_distance(z, p), axis=1) <= self.radius)


def partitions(n):
    """Enumerate all disjoint groupings for small tasks, bound the large case."""
    separate = tuple((i,) for i in range(n))
    if n > 5:
        yield separate
        yield (tuple(range(n)),)
        for i in range(min(n-1, 16)):
            yield separate[:i]+((i, i+1),)+separate[i+2:]
        return

    def extend(i, groups):
        if i == n:
            yield groups
            return
        yield from extend(i+1, (*groups, (i,)))
        for j, subset in enumerate(groups):
            yield from extend(i+1, groups[:j]+((*subset, i),)+groups[j+1:])
    yield from extend(0, ())


def _centers(x, count):
    """Farthest-first landmarks, using only training covariates."""
    d = _distance(x, x)
    pick = [int(np.argmin(d.mean(1)))]
    nearest = d[:, pick[0]]
    for _ in range(1, count):
        pick.append(int(np.argmax(nearest)))
        nearest = np.minimum(nearest, d[:, pick[-1]])
    return x[pick], max(float(np.median(d))*.6, 1e-6)


@dataclass(frozen=True)
class Dictionary:
    kind: str
    groups: tuple
    radial: tuple = ()

    @classmethod
    def build(cls, kind, groups, x):
        radial = []
        if kind == "radial":
            for g in groups:
                k = min(12*len(g), len(x)//(2*len(groups)))
                c, width = _centers(x[:, g], k)
                radial.append((rows(c), width))
        return cls(kind, groups, tuple(radial))

    def apply(self, x):
        columns = [np.ones((len(x), 1)), x]
        if self.kind in ("quadratic", "cubic"):
            pairs = [p for g in self.groups for p in combinations_with_replacement(g, 2)]
            i, j = zip(*pairs)
            columns.append(x[:, i]*x[:, j])
            if self.kind == "cubic":
                triples = [p for g in self.groups for p in combinations_with_replacement(g, 3)]
                i, j, k = zip(*triples)
                columns.append(x[:, i]*x[:, j]*x[:, k])
        elif self.kind == "radial":
            for g, (points, width) in zip(self.groups, self.radial, strict=True):
                d = _distance(x[:, g], np.asarray(points))
                columns.append(np.exp(-.5*(d/width)**2))
        elif self.kind != "linear":
            raise ValueError("unknown feature family")
        return np.column_stack(columns)


@dataclass(frozen=True)
class Patch:
    basis: Dictionary
    coefficients: tuple
    support: Support

    def evaluate(self, x):
        z = self.support.normalize(x)
        return self.basis.apply(z)@self.coefficients, self.support.accepts(z)


@dataclass(frozen=True)
class Cut:
    axis: int | None
    threshold: float
    direction: tuple = ()

    def regions(self, x):
        v = x@self.direction if self.direction else x[:, self.axis]
        return (v > self.threshold).astype(int)


def _cuts(x, y, nonlinear=False):
    """Propose one boundary per axis by improvement of local fits."""
    if nonlinear:
        z = (x-x.mean(0))/np.maximum(x.std(0), 1e-10)
        expanded = quadratic(z)
    for axis in range(x.shape[1]):
        order = np.argsort(x[:, axis])
        v = x[order, axis]
        lo = max(16, len(v)//4, expanded.shape[1]+3 if nonlinear else 0)
        scores = []
        for i in range(lo, len(v)-lo+1):
            if v[i-1] == v[i]:
                continue
            cost = 0.
            for ix in (order[:i], order[i:]):
                a = expanded[ix] if nonlinear else np.column_stack((np.ones(len(ix)), x[ix]))
                beta = np.linalg.lstsq(a, y[ix], rcond=1e-9)[0]
                cost += float(np.sum((a@beta-y[ix])**2))
            scores.append((cost, i))
        if scores:
            _, i = min(scores)
            yield Cut(axis, float((v[i-1]+v[i])/2))


@dataclass(frozen=True)
class Frame:
    """A common orthonormal response basis keeps both sides of a cut comparable."""
    task: Task
    patches: tuple
    cut: Cut | None
    center: tuple
    decoder: tuple
    spread: float

    @property
    def rank(self):
        return len(self.decoder)

    @property
    def parameters(self):
        return (sum(len(p.coefficients)*self.rank +
                    sum(len(c)*len(g)+1 for g, (c, _) in zip(p.basis.groups, p.basis.radial))
                    + 2*len(p.support.scale) for p in self.patches)
                + len(self.center)*(self.rank+1) + (1+len(self.cut.direction) if self.cut else 0))

    def evaluate(self, points):
        x = matrix(points, self.task.width)
        group = self.cut.regions(x) if self.cut else np.zeros(len(x), int)
        z, mask = np.empty((len(x), self.rank)), np.zeros(len(x), bool)
        for j, patch in enumerate(self.patches):
            where = group == j
            if where.any():
                z[where], mask[where] = patch.evaluate(x[where])
        y = z@self.decoder+self.center
        if not np.isfinite(y).all():
            raise Unresolved("projection overflow")
        return z, y, mask, group


@dataclass(frozen=True)
class _Fit:
    basis: Dictionary
    support: Support
    beta: np.ndarray
    fitted: np.ndarray
    validation: np.ndarray


def _fit(x, y, u, groups, family, support):
    z = support.normalize(x)
    basis = Dictionary.build(family, groups, z)
    table = basis.apply(z)
    if table.shape[1] >= len(x):
        return None
    left, s, right = np.linalg.svd(table, full_matrices=False)
    ridge = (1e-6 if family == "radial" else 1e-10)*s[0]**2
    beta = (right.T*(s/(s*s+ridge)))@(left.T@y)
    return _Fit(basis, support, beta, table@beta, basis.apply(support.normalize(u))@beta)


def _models(x, y, u, v, policy, spread):
    support = Support.fit(x)
    p = x.shape[1]
    solo = tuple((i,) for i in range(p))
    whole = (tuple(range(p)),)
    yield _fit(x, y, u, solo, "linear", support)
    if policy == "precise":
        yield _fit(x, y, u, whole, "quadratic", support)
        yield _fit(x, y, u, whole, "cubic", support)
        yield _fit(x, y, u, whole, "radial", support)
        return
    if policy == "linear":
        return
    groups = [solo] if policy == "solo" else [whole] if policy == "joint" else list(partitions(p))
    best = None
    for g in groups:
        fit = _fit(x, y, u, g, "quadratic", support)
        if fit is None:
            continue
        yield fit
        cost = float(np.mean((fit.validation-v)**2))/spread**2 + .00012*len(fit.beta)
        if best is None or cost < best[0]:
            best = cost, g
    # Nonlinear landmarks are more expensive. Screen with the quadratic model.
    selected = [solo, whole] if policy in ("groups", "auto", "refined") else list(groups)
    if best:
        selected.append(best[1])
    for g in dict.fromkeys(selected):
        yield _fit(x, y, u, g, "radial", support)


def _choose_patch(x, y, u, v, policy, spread):
    best, count = None, 0
    for fit in _models(x, y, u, v, policy, spread):
        if fit is None:
            continue
        count += 1
        penalty = 1e-10 if policy == "precise" else .00012
        score = float(np.mean((fit.validation-v)**2))/spread**2 + penalty*len(fit.beta)
        if best is None or score < best[0]:
            best = score, fit
    if not best:
        raise Unresolved("no identifiable feature map")
    return best[1], count


def _compress(task, cut, parts, center, spread, precise):
    fitted = np.concatenate([fit.fitted for fit, _ in parts])
    _, s, axes = np.linalg.svd(fitted-center, full_matrices=False)
    if s[0] < 1e-10:
        raise Unresolved("no learned contrasts")
    # Use the same decoder for all patches. Compare absolute projected effects
    # even when different regions use different input coordinates.
    validation = np.concatenate([fit.validation for fit, _ in parts])-center
    reference = np.concatenate([v for _, v in parts])-center
    best, rank = float("inf"), None
    for k in range(1, int(np.sum(s > s[0]*1e-8))+1):
        reconstruction = (validation@axes[:k].T)@axes[:k]
        score = float(np.mean((reference-reconstruction)**2))/spread**2+(1e-10 if precise else .00015)*k
        if score < best:
            best, rank = score, k
    if rank is None:
        raise Unresolved("nonfinite coordinate fit")
    patches = []
    for fit, _ in parts:
        beta = fit.beta.copy()
        beta[0] -= center
        patches.append(Patch(fit.basis, rows(beta@axes[:rank].T), fit.support))
        best += (1e-10 if precise else .00012)*len(beta)
    frame = Frame(task, tuple(patches), cut, tuple(center.tolist()), rows(axes[:rank]), spread)
    return best+.0015*(len(parts)-1), frame


@dataclass(frozen=True)
class Quality:
    relative: float | None
    coverage: float
    supported: int
    region: int


def assess(frame, sample):
    x, y = sample.arrays(frame.task)
    _, estimate, valid, region = frame.evaluate(x)
    result = []
    for j in range(len(frame.patches)):
        inside = region == j
        kept = inside & valid
        n = int(kept.sum())
        loss = float(np.sqrt(np.mean((estimate[kept]-y[kept])**2))/frame.spread) if n else None
        result.append(Quality(loss, n/max(1, int(inside.sum())), n, j))
    return tuple(result)


@dataclass(frozen=True)
class Draft:
    frame: Frame
    origin: Origin
    key: str
    policy: str
    trials: int
    score: float
    stamps: tuple

    def __post_init__(self):
        if self.key != _frame_key(self.frame, self.origin, self.policy, self.stamps):
            raise ValueError("altered proposal")

    def audit(self, panel, *, tolerance=.12, coverage=.85):
        if not isfinite(tolerance) or tolerance <= 0 or not 0 < coverage <= 1:
            raise ValueError("invalid admission limits")
        _, _, origin = independent(self.frame.task, panel, self.origin)
        quality = assess(self.frame, panel)
        if any(q.supported < 6 or q.coverage < coverage or q.relative is None or
               not isfinite(q.relative) or q.relative > tolerance for q in quality):
            raise Unresolved("coordinate system failed independent audit")
        stamps = self.key, panel.pin, tolerance, coverage
        key = _frame_key(self.frame, origin, "admitted", stamps, quality)
        return Chart(self.frame, origin, quality, key, stamps)


def _frame_key(frame, origin, status, stamps, quality=()):
    return digest(["goa.g11/1", status, stamps, asdict(frame), sorted(origin.groups),
                   sorted(origin.subjects), sorted(origin.facts), [asdict(q) for q in quality]])


@dataclass(frozen=True)
class Chart:
    frame: Frame
    origin: Origin
    quality: tuple
    key: str
    stamps: tuple

    def __post_init__(self):
        if self.key != _frame_key(self.frame, self.origin, "admitted", self.stamps, self.quality):
            raise ValueError("altered admitted chart")

    @property
    def axis(self):
        task = self.frame.task
        return Axis("derived/"+task.name, self.key, "line", task.output.unit, self.frame.rank)

    def encode(self, points, *, task, withdrawn=()):
        if task != self.frame.task or self.origin.groups.intersection(withdrawn):
            raise Unresolved("retired or incompatible coordinate system")
        z, _, valid, _ = self.frame.evaluate(points)
        if not valid.all():
            raise Unresolved("outside supported chart")
        return z


def synthesize(training, selection, *, policy="auto"):
    """Build a proposal without seeing either independent audit or terminal responses."""
    if policy not in ("linear", "solo", "joint", "groups", "auto", "precise", "refined"):
        raise ValueError("unknown search policy")
    task = training.task
    x, y = training.arrays(task)
    u, v, origin = independent(task, selection, training.origin)
    if len(x) < max(24, 2*task.width+4) or len(u) < 12:
        raise ValueError("insufficient training or selection examples")
    center = y.mean(0)
    spread = float(np.sqrt(np.mean((y-center)**2)))
    if not isfinite(spread) or spread < 1e-10:
        raise Unresolved("no effect variation")
    cuts = [None]
    if policy == "auto":
        cuts.extend(_cuts(x, y))
    elif policy == "refined":
        starts = list(_cuts(x, y, nonlinear=True))
        cuts.extend(starts)
        cuts.extend(oblique(x, y, starts))
    best, trials = None, 0
    for cut in cuts:
        left = cut.regions(x) if cut else np.zeros(len(x), int)
        right = cut.regions(u) if cut else np.zeros(len(u), int)
        parts = []
        for j in range(2 if cut else 1):
            a, b = left == j, right == j
            if b.sum() < 6:
                break
            try:
                fit, count = _choose_patch(x[a], y[a], u[b], v[b], policy, spread)
            except Unresolved:
                break
            trials += count
            parts.append((fit, v[b]))
        else:
            score, frame = _compress(task, cut, parts, center, spread, policy == "precise")
            if best is None or score < best[0]:
                best = score, frame
    if best is None:
        raise Unresolved("no supported patch")
    score, frame = best
    stamps = training.pin, selection.pin
    key = _frame_key(frame, origin, policy, stamps)
    return Draft(frame, origin, key, policy, trials, score, stamps)
