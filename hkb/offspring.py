"""Discover conditional residual laws around groups of U12 forecast collisions."""
from dataclasses import dataclass, field
import numpy as np
from .core import digest
from .panels import Origin
from .refutation import Region
from .validity import Sample, matrix
from .witness import Source, Unresolved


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
    second: tuple = ()

    def predict(self, x):
        phi = design((x-self.center)/self.scale)
        delta = phi[:, :len(self.coefficients)]@self.coefficients
        if self.cap_sign:
            delta = self.cap_sign*np.maximum(0., self.cap_sign*delta)
            if self.second:
                delta += self.cap_sign*np.maximum(0., self.cap_sign*(phi@self.second))
        return delta


def _two_caps(points, table, delta, floor):
    """Fit a sum of two positive parts. Initialize on opposing outer slices."""
    n = len(delta)
    sign = int(np.sign(np.median(delta)))
    if n < 36 or not np.all(sign*delta > 0):
        return None
    target = sign*delta
    centered = points-points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    best = None

    def quadratic(weights):
        a, b, c = weights[3:]
        return a < 0 and 4*a*c > b*b

    def solve(x, y):
        v, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-8)
        return v if rank == x.shape[1] else None

    for angle in np.linspace(0., np.pi, 6, endpoint=False):
        order = np.argsort(centered@(np.cos(angle)*axes[0]+np.sin(angle)*axes[1]))
        cut = n//3
        sides = (order[:cut], order[-cut:])
        seed = [solve(table[ix], target[ix]) for ix in sides]
        if any(c is None or not quadratic(c) for c in seed):
            continue
        terms = np.column_stack(seed)
        for _ in range(12):
            active = (table@terms) > 0
            if min(active.sum(axis=0)) < 8:
                break
            x = np.column_stack([table*mask[:, None] for mask in active.T])
            c = solve(x, target)
            if c is None or not quadratic(c[:6]) or not quadratic(c[6:]):
                break
            terms = c.reshape(2, 6).T
            values = table@terms
            error = np.maximum(0., values).sum(axis=1)-target
            score = n*np.log(max(float(np.mean(error**2)), floor))+12*np.log(n)
            if best is None or score < best[0]:
                best = (score, sign, tuple((sign*c[:6]).tolist()), tuple((sign*c[6:]).tolist()))
            if np.array_equal(active, values > 0):
                break
    return best


def fit(points, delta, tolerance, constant, flexible=False):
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
    if flexible and best and best[0] > len(points)*np.log((.25*tolerance)**2):
        combination = _two_caps(points, table, delta, (.1*tolerance)**2)
        if combination and combination[0] < best[0]:
            _, sign, first, second = combination
            return Correction(tuple(center.tolist()), tuple(scale.tolist()), first, sign,
                              2.*float(max(abs(delta))), second)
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
            if any(m and not m.cap_sign for m in self.models):
                d = squared(part/self.scale, points/self.scale)
                k = 6 if self.mode == "flexible" else 3
                nearest = np.argpartition(d, k-1, axis=1)[:, :k]
                votes = labels[nearest]
            claims = np.zeros(len(part), int)
            selected = owner[start:start+len(part)]
            adjustments = delta[start:start+len(part)]
            for j, (g, model) in enumerate(zip(self.groups, self.models)):
                if model is None:
                    continue
                value = model.predict(part)
                distances = squared(part/self.scale, points[list(g)]/self.scale)
                active = distances.min(axis=1) <= self.radius**2
                if not model.cap_sign:
                    minimum = 6 if self.mode == "flexible" and len(model.coefficients) <= 3 else 2
                    active &= (votes[:, :6 if minimum == 6 else 3] == j).sum(axis=1) >= minimum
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
    if mode not in ("single", "unsigned", "constant", "signed", "flexible"):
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
                          mode == "constant", mode == "flexible"))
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
    probes: tuple = ()
    children: tuple = field(init=False)

    def __post_init__(self):
        f = self.family
        chart = f.archive.parent.chart
        children = []
        for j, pair in enumerate(self.checks):
            if self.probes and not any(g.group == j and g.accepted for g in self.probes):
                continue
            if all(c.state == "passed" for c in pair):
                key = digest([f.key, j, self.witnesses, [vars(g) for g in self.probes]])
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

    def explain(self, index, *, withdrawn=()):
        """Trace one original exception to its witnesses or its explicit refusal."""
        f = self.family
        event = next((e for e in f.archive.events if e.index == index), None)
        if event is None:
            raise ValueError("not an archived exception")
        group = next((j for j, g in enumerate(f.groups) if index in g), None)
        parent = f.archive.parent
        owner, _ = f.route([event.point])
        record = dict(event=vars(event), event_key=event.key, parent=parent.chart.key,
                      parent_model=vars(parent.model), tolerance=parent.chart.tolerance,
                      family=f.key, group=group, child=None)
        if parent.chart.origin.groups.intersection(withdrawn):
            return dict(record, status="withdrawn_parent")
        if group is None:
            return dict(record, status="isolated")
        record.update(checks=[vars(c) for c in self.checks[group]],
                      probes=[vars(c) for c in self.probes if c.group == group])
        if f.models[group] is None:
            return dict(record, status="insufficient_opening")
        child = next((c for c in self.children if c.group == group), None)
        if child is None:
            return dict(record, status="not_admitted")
        if set(child.sources).intersection(withdrawn):
            return dict(record, status="withdrawn_evidence")
        if owner[0] != group:
            return dict(record, status="conflict" if owner[0] == -2 else "outside_child")
        pred, _ = self.predict([event.point], units=child.units, mode=child.mode)
        record.update(status="conditional", child=child.key, operator=vars(child.operator),
                      sources=child.sources, witnesses=child.witnesses, prediction=float(pred[0]))
        return record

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


@dataclass(frozen=True)
class ProbeCheck:
    group: int
    indices: tuple
    predicted: tuple
    measured: tuple
    accepted: bool


def screen_transfer(decision, menu, source, read, *, policy="targeted", seed=0):
    """Test a fixed child in a new setting. Only the application set may shrink."""
    if policy not in ("targeted", "random") or decision.probes:
        raise ValueError("invalid or repeated transfer screen")
    x = matrix(menu, 2)
    f = decision.family
    parent = f.archive.parent
    chart = parent.chart
    if not isinstance(source, Source):
        raise ValueError("unbound source")
    # Bind the whole design before reading any sensor. No placeholder observations.
    ids = frozenset(digest([chart.mode, chart.units, [v+0. for v in row]]) for row in x.tolist())
    if len(ids) != len(x):
        raise ValueError("repeated question")
    design = Origin(source.groups, ids, frozenset())
    decision.origin.separate(design)
    ids, delta = f.route(x)
    rng = np.random.default_rng(seed)
    plan = []
    for c in decision.children:
        ix = np.flatnonzero(ids == c.group)
        if len(ix) < 4:
            plan.append((c.group, ()))
            continue
        order = (rng.permutation(len(ix)) if policy == "random" else
                 np.argsort(-abs(delta[ix]), kind="stable"))
        plan.append((c.group, tuple(ix[order[:4]].tolist())))

    indices = [i for _, ix in plan for i in ix]
    responses = {i: float(read(i)) for i in indices}
    origin = decision.origin
    witnesses = decision.witnesses
    if indices:
        sample = Sample.read(source, x[indices], list(responses.values()), chart.units, chart.mode)
        evidence = Evidence(sample)
        origin = f.archive.check(evidence, origin).merge(design)
        witnesses += (digest([evidence.key, x.tolist(), policy]),)
    receipts = []
    for j, ix in plan:
        if not ix:
            receipts.append(ProbeCheck(j, (), (), (), False))
            continue
        baseline = parent.model.predict(x[list(ix)])
        proposed = baseline+delta[list(ix)]
        measured = tuple(responses[i] for i in ix)
        result = score(measured-baseline, measured-proposed, chart.tolerance)
        accepted = result.fixed >= 3 and result.rms_after <= chart.tolerance
        receipts.append(ProbeCheck(j, ix, tuple(proposed.tolist()), measured, accepted))
    return Adjudication(f, origin, witnesses, decision.checks, tuple(receipts))
