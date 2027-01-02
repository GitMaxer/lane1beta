"""Discover conditional residual laws around groups of U12 forecast collisions."""
from dataclasses import dataclass, field
import numpy as np
from .core import digest
from .panels import Origin
from .refutation import Region
from .validity import Sample, matrix
from .witness import Unresolved


@dataclass(frozen=True)
class Evidence:
    """Distinct interventions only. Pin the complete source before a study."""
    sample: Sample
    origin: Origin = field(init=False)
    key: str = field(init=False)

    def __post_init__(self):
        origin = self.sample.origin
        if len(origin.subjects) != len(self.sample.inputs):
            raise ValueError("duplicate intervention")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "key", digest([sorted(origin.groups), sorted(origin.facts),
                                              self.sample.mode, self.sample.units]))


@dataclass(frozen=True)
class ExceptionRecord:
    index: int
    point: tuple
    predicted: float
    observed: float
    delta: float
    supported: bool
    archive: str

    @property
    def key(self):
        return digest([self.archive, self.index])


@dataclass(frozen=True)
class Archive:
    """Probing outside the empirical chart is not permission to issue a prediction."""
    parent: Region
    opening: Evidence
    events: tuple = field(init=False)
    key: str = field(init=False)
    origin: Origin = field(init=False)

    def __post_init__(self):
        chart, data = self.parent.chart, self.opening.sample
        if self.parent.approved is not None:
            raise ValueError("a tiled parent requires its original partition")
        if data.units != chart.units or data.mode != chart.mode:
            raise ValueError("different experiment context")
        origin = chart.origin.separate(self.opening.origin)
        key = digest([chart.key, self.opening.key])
        x = matrix(data.inputs, 2)
        pred = self.parent.model.predict(x)
        delta = data.outputs-pred
        idx = np.flatnonzero(abs(delta) > chart.tolerance).tolist()
        inside = chart.inspect(x[idx], units=data.units, mode=data.mode).accepted if idx else ()
        events = tuple(ExceptionRecord(i, data.inputs[i], float(pred[i]), data.outputs[i],
                                       float(delta[i]), bool(ok), key) for i, ok in zip(idx, inside))
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "origin", origin)

    def check(self, block, seen):
        chart = self.parent.chart
        if block.sample.units != chart.units or block.sample.mode != chart.mode:
            raise ValueError("different units or observer")
        return seen.separate(block.origin)


def squared(x, y):
    return (x[:, None, 0]-y[None, :, 0])**2 + (x[:, None, 1]-y[None, :, 1])**2


def clusters(points, residuals, radius, *, signed=True, minimum=4):
    """Density-connected cores. Border points join the closest core only."""
    if len(points) == 0:
        return ()
    points = matrix(points, 2)
    v = np.asarray(residuals, float)
    if (v.shape != (len(points),) or not np.isfinite(v).all() or
            not np.isfinite(radius) or radius <= 0 or type(minimum) is not int or minimum < 2):
        raise ValueError("invalid density problem")
    distances = squared(points, points)
    near = distances <= radius**2
    if signed:
        near &= np.signbit(v)[:, None] == np.signbit(v)[None, :]
    core = near.sum(axis=1) >= minimum
    labels = np.full(len(points), -1, int)
    ordered = np.lexsort((points[:, 1], points[:, 0]))
    n = 0
    for i in ordered[core[ordered]]:
        if labels[i] >= 0:
            continue
        labels[i] = n
        queue = [i]
        while queue:
            nxt = np.flatnonzero(near[queue.pop()] & core & (labels < 0))
            labels[nxt] = n
            queue.extend(nxt.tolist())
        n += 1
    for i in ordered[~core[ordered]]:
        choices = ordered[near[i, ordered] & core[ordered]]
        if len(choices):
            labels[i] = labels[choices[np.argmin(distances[i, choices])]]
    return tuple(tuple(ordered[labels[ordered] == j].tolist()) for j in range(n))


def design(x):
    a, b = x.T
    return np.column_stack((np.ones(len(x)), a, b, a*a, a*b, b*b))


@dataclass(frozen=True)
class Correction:
    center: tuple
    scale: tuple
    coefficients: tuple
    cap_sign: int
    limit: float

    def predict(self, x):
        phi = design((x-self.center)/self.scale)
        delta = phi[:, :len(self.coefficients)]@self.coefficients
        if self.cap_sign:
            delta = self.cap_sign*np.maximum(0., self.cap_sign*delta)
        return delta


def fit(points, delta, tolerance, constant):
    """Nested local polynomial models. No access to witnesses or process labels."""
    if len(points) < 8:
        return None
    center = points.mean(axis=0)
    scale = points.std(axis=0)
    scale = np.where(scale > 0, scale, 1.)
    table = design((points-center)/scale)
    best = None
    for size in ((1,) if constant else (1, 3, 6)):
        if len(points) < 2*size:
            continue
        x = table[:, :size]
        coef, _, rank, _ = np.linalg.lstsq(x, delta, rcond=1e-8)
        if rank != size:
            continue
        noise = max(float(np.mean((x@coef-delta)**2)), (.1*tolerance)**2)
        score = len(x)*np.log(noise)+size*np.log(len(x))
        sign = 0
        if size == 6:
            h, k, v = coef[3:]
            orientation = int(np.sign(coef[0]))
            if max(np.linalg.eigvalsh(orientation*np.array([[2*h, k], [k, 2*v]]))) < 0:
                sign = orientation
        if best is None or score < best[0]:
            best = (score, Correction(tuple(center.tolist()), tuple(scale.tolist()),
                                      tuple(coef.tolist()), sign, 2.*float(max(abs(delta)))))
    return best[1] if best else None


@dataclass(frozen=True)
class Family:
    archive: Archive
    mode: str
    groups: tuple           # indices into the original opening sample
    models: tuple           # None keeps an underpowered group visible
    scale: tuple
    radius: float
    key: str = field(init=False)

    def __post_init__(self):
        pin = digest([self.archive.key, self.mode, self.groups, self.scale, self.radius,
                      [vars(m) if m else None for m in self.models]])
        object.__setattr__(self, "key", pin)

    @property
    def unassigned(self):
        used = {i for group in self.groups for i in group}
        return tuple(e.index for e in self.archive.events if e.index not in used)

    def route(self, x):
        """Frozen disjoint domains, computed from inputs alone, before any audit."""
        x = matrix(x, 2)
        owner = np.full(len(x), -1, int)
        delta = np.zeros(len(x))
        if not any(self.models):
            return owner, delta
        points = np.asarray(self.archive.opening.sample.inputs)
        labels = np.full(len(points), -1, int)
        for j, indices in enumerate(self.groups):
            labels[list(indices)] = j
        # Chunk the query side so a large held-out grid need not be materialized.
        for start in range(0, len(x), 256):
            part = x[start:start+256]
            d = squared(part/self.scale, points/self.scale)
            nearest = np.argpartition(d, 2, axis=1)[:, :3]
            votes = labels[nearest]
            claims = np.zeros(len(part), int)
            selected = owner[start:start+len(part)]
            adjustments = delta[start:start+len(part)]
            for j, (g, model) in enumerate(zip(self.groups, self.models)):
                if model is None:
                    continue
                value = model.predict(part)
                active = d[:, g].min(axis=1) <= self.radius**2
                if not model.cap_sign:
                    active &= (votes == j).sum(axis=1) >= 2
                active &= (abs(value) <= model.limit) & (abs(value) > 0.)
                claims += active
                selected[active] = j
                adjustments[active] = value[active]
            selected[claims > 1] = -2
            adjustments[claims > 1] = 0.
        return owner, delta

    def evaluate(self, block):
        """Per-group audit ledger. All membership decisions precede scoring."""
        x = matrix(block.sample.inputs, 2)
        owners, delta = self.route(x)
        before = block.sample.outputs-self.archive.parent.model.predict(x)
        after = before-delta
        return tuple(score(before[owners == j], after[owners == j], self.archive.parent.chart.tolerance)
                     for j in range(len(self.groups)))

    def audit(self, first, second):
        seen = self.archive.check(first, self.archive.origin)
        seen = self.archive.check(second, seen)
        a, b = self.evaluate(first), self.evaluate(second)
        return Adjudication(self, seen, (first.key, second.key), tuple(zip(a, b)))


def discover_children(archive, *, mode="signed"):
    if mode not in ("single", "unsigned", "constant", "signed"):
        raise ValueError("unknown grouping strategy")
    x = np.asarray(archive.opening.sample.inputs)
    bounds = np.ptp(x, axis=0)
    if len(x) < 12 or min(bounds) <= 0:
        raise ValueError("insufficient two-dimensional exploration")
    radius = 1.75/np.sqrt(len(x))
    events = archive.events
    indices = [e.index for e in events]
    delta = np.array([e.delta for e in events])
    if mode == "single" and indices:
        parts = (tuple(range(len(indices))),)
    else:
        parts = clusters(x[indices]/bounds, delta, radius, signed=mode != "unsigned")
    groups, models = [], []
    for part in parts:
        g = tuple(indices[i] for i in part)
        groups.append(g)
        models.append(fit(x[list(g)], delta[list(part)], archive.parent.chart.tolerance,
                          mode == "constant"))
    return Family(archive, mode, tuple(groups), tuple(models), tuple(bounds.tolist()), float(radius))


@dataclass(frozen=True)
class Check:
    n: int
    fixed: int
    broken: int
    rms_before: float | None
    rms_after: float | None
    state: str


def score(before, after, tolerance):
    n = len(before)
    if n == 0:
        return Check(0, 0, 0, None, None, "insufficient")
    old, new = abs(before) <= tolerance, abs(after) <= tolerance
    fixed, broken = int(sum(new & ~old)), int(sum(old & ~new))
    a, b = (float(np.sqrt(np.mean(v**2))) for v in (before, after))
    passed = fixed >= 6 and broken <= .1*n and b <= min(a/2, tolerance)
    state = "insufficient" if n < 8 else "passed" if passed else "failed"
    return Check(n, fixed, broken, a, b, state)


@dataclass(frozen=True)
class ChildLaw:
    key: str
    parent: str
    family: str
    group: int
    operator: Correction
    units: tuple
    mode: str
    tolerance: float
    sources: tuple
    witnesses: tuple


@dataclass(frozen=True)
class Adjudication:
    family: Family
    origin: Origin
    witnesses: tuple
    checks: tuple
    children: tuple = field(init=False)

    def __post_init__(self):
        f = self.family
        chart = f.archive.parent.chart
        children = []
        for j, pair in enumerate(self.checks):
            if all(c.state == "passed" for c in pair):
                key = digest([f.key, j, self.witnesses])
                children.append(ChildLaw(key, chart.key, f.key, j, f.models[j],
                                         chart.units, chart.mode, chart.tolerance,
                                         tuple(sorted(self.origin.groups)), self.witnesses))
        object.__setattr__(self, "children", tuple(children))

    def predict(self, x, *, units, mode, withdrawn=(), probe=False):
        """Probe permits scoring the raw parent outside support, never a factual write."""
        parent = self.family.archive.parent
        chart = parent.chart
        if chart.origin.groups.intersection(withdrawn):
            raise Unresolved("withdrawn_parent")
        if tuple(units) != chart.units or mode != chart.mode:
            raise Unresolved("incompatible_context")
        x = matrix(x, 2)
        y = parent.model.predict(x)
        owners, delta = self.family.route(x)
        allowed = {c.group for c in self.children if not set(c.sources).intersection(withdrawn)}
        active = np.isin(owners, list(allowed))
        y[active] += delta[active]
        if not probe:
            ok = chart.inspect(x, units=units, mode=mode).accepted
            y[~ok & ~active] = np.nan
        return y, np.where(active, owners, -1)

    def transfer(self, test):
        """The terminal score never adds a law, selects an alternative or refits."""
        archive = self.family.archive
        archive.check(test, self.origin)
        data = test.sample
        prediction, owner = self.predict(data.inputs, units=data.units, mode=data.mode, probe=True)
        before = data.outputs-archive.parent.model.predict(data.inputs)
        after = data.outputs-prediction
        t = archive.parent.chart.tolerance
        checks = tuple((c.key, score(before[owner == c.group], after[owner == c.group], t))
                       for c in self.children)
        confirmed = {c.group for c, (_, s) in zip(self.children, checks) if s.state == "passed"}
        events = archive.events
        credited = ()
        if events:
            assignment, delta = self.family.route([e.point for e in events])
            credited = tuple(e.index for e, j, v in zip(events, assignment, delta)
                             if j in confirmed and e.index in self.family.groups[j]
                             and abs(e.delta-v) <= t)
        return Transfer(test.key, checks, credited, score(before, after, t),
                        int(sum(abs(before) > t)), int(sum(owner >= 0)))


@dataclass(frozen=True)
class Transfer:
    test: str
    checks: tuple
    credited: tuple
    performance: Check
    test_collisions: int
    applied: int
