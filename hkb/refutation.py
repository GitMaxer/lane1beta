"""Look for a weak rival even if U11 returned one simple explanation."""
from dataclasses import dataclass, replace
import numpy as np
from .core import digest
from .language import Language, _search, _used, _values
from .temporal import rms
from .theories import FIT
from .validity import Chart, Sample, distance, matrix
from .witness import Source, Unresolved

POWERS = tuple((n-j, j) for n in range(1, 9) for j in range(n+1))


def features(x):
    return np.column_stack([x[:, 0]**a*x[:, 1]**b for a, b in POWERS])


@dataclass(frozen=True)
class Formula:
    expression: tuple
    intercept: float
    slope: float
    power: tuple = ()
    weight: float = 0.

    def predict(self, x):
        x = matrix(x, 2)
        out = self.intercept+self.slope*_values(self.expression, x)
        if self.power:
            a, b = self.power
            out += self.weight*x[:, 0]**a*x[:, 1]**b
        if not np.isfinite(out).all():
            raise ValueError("nonfinite prediction")
        return out

    @property
    def key(self):
        return digest(vars(self))


def single(sample, language=None, budget=12000):
    """Run the actual U11 search without accessing any audit or challenge."""
    language = Language() if language is None else language
    if sample.source.groups & language.excluded:
        raise Unresolved("withdrawn_opening")
    status, count, tree, coef, _ = _search(language, matrix(sample.inputs, 2),
                                           np.asarray(sample.outputs), budget, True, None)
    if status != "conditional":
        raise Unresolved(status)
    ancestors = frozenset(g for k in _used(tree) for g in language.live[k].origin.groups)
    return Formula(language.expand(tree), *coef), count, ancestors


def integrated_gain(shared, rivals, noise):
    """Mean reduction of predictive variance after one noisy response.

    shared @ shared.T gives the common standardized covariance of the two
    original regressors. Each column z contributes one rival z @ z.T.
    Evaluate the squared column norms without forming a full menu kernel.
    """
    base = np.sum((shared@(shared.T@shared))*shared, axis=1, keepdims=True)
    cross = 2*rivals*(shared@(shared.T@rivals))
    extra = rivals**2*np.sum(rivals**2, axis=0)
    leverage = (shared**2).sum(axis=1, keepdims=True)+rivals**2
    reduction = np.maximum(0., base+cross+extra)/(1+leverage)
    return noise**2*reduction.mean(axis=1)/len(shared)


def contest(base, x, y, menu, noise, *, integrated=False):
    """Residualize each extra monomial against the intercept and original feature."""
    n = len(x)
    design = np.column_stack((np.ones(n), _values(base.expression, x)))
    reference = np.column_stack((np.ones(len(menu)), _values(base.expression, menu)))
    pinv = np.linalg.pinv(design)
    coeff = pinv@y
    residual = y-design@coeff
    phi = features(x)
    projection = pinv@phi
    delta = phi-design@projection
    norm = np.sum(delta**2, axis=0)
    weights = (residual@delta)/np.maximum(norm, 1e-14)
    improvement = np.where(norm > 1e-12, weights**2*norm/noise**2, -np.inf)
    penalty = np.log(n)+2*np.log(len(POWERS))
    best = int(improvement.argmax())
    if improvement[best] > penalty:
        c = coeff-projection[:, best]*weights[best]
        rival = Formula(base.expression, *c.tolist(), POWERS[best], float(weights[best]))
    else:
        rival = Formula(base.expression, *coeff.tolist())
    # Approximate expected squared disagreement. Include coefficient uncertainty
    # so a barely excited direction can be probed before it wins.
    keep = (norm > 1e-12) & (improvement >= max(0., improvement[best]-2*penalty))
    gap = features(menu)[:, keep]-reference@projection[:, keep]
    if integrated:
        standardized = gap/np.sqrt(norm[keep]) if keep.any() else np.zeros((len(menu), 1))
        return rival, integrated_gain(reference@pinv, standardized, noise)
    variance = (noise**2/np.maximum(norm[keep], 1e-14))
    risk = np.mean(gap**2*(weights[keep]**2+variance), axis=1) if keep.any() else np.zeros(len(menu))
    return rival, risk


@dataclass(frozen=True)
class Proposal:
    opening: Sample
    extra: Sample | None
    original: Formula
    candidate: Formula
    indices: tuple
    cost: float
    tested: int
    stopped: str

    @property
    def surprises(self):
        if not self.extra:
            return ()
        errors = self.extra.outputs-self.original.predict(self.extra.inputs)
        return tuple((i, float(e)) for i, e in zip(self.indices, errors) if abs(e) > FIT)

    def verify(self, inside, outside=(), *, partition=False):
        """Both candidates are frozen. Audits never alter terms or coefficients."""
        seen = self.opening.origin
        if self.extra:
            seen = self.opening.independent(self.extra)
        for group in (inside, outside):
            if group and (len(group) != 2 or any(len(set(b.inputs)) < 12 for b in group)):
                raise ValueError("two sufficiently large witness panels required")
            for b in group:
                if b.units != self.opening.units or b.mode != self.opening.mode:
                    raise ValueError("audit context mismatch")
                seen = seen.separate(b.origin)
        if not inside:
            raise ValueError("missing original witnesses")
        regions = []
        for label, blocks in (("center", inside), ("extension", outside)):
            if not blocks:
                continue
            for model in ((self.original, self.candidate) if label == "center" else (self.candidate,)):
                errors = tuple(rms(model.predict(b.inputs)-b.outputs) for b in blocks)
                approved = None
                if label == "extension" and partition:
                    support = set(range(16))-{5, 6, 9, 10}
                    for block in blocks:
                        ids = tiles(self.opening, block.inputs)
                        residual = model.predict(block.inputs)-block.outputs
                        support &= {k for k in support if np.sum(ids == k) >= 12 and
                                    rms(residual[ids == k]) <= FIT}
                    approved = tuple(sorted(support))
                    if not approved:
                        continue
                elif max(errors) > FIT:
                    continue
                anchors = (self.opening, *blocks)
                if (label == "extension" or model != self.original) and self.extra:
                    anchors += (self.extra,)
                chart = Chart.fit(model.key, anchors, model.predict, FIT)
                regions.append(Region(label, model, chart, errors, approved))
                break
        return Revision(self, tuple(regions))


@dataclass(frozen=True)
class Region:
    name: str
    model: Formula
    chart: Chart
    errors: tuple
    approved: tuple | None = None

    def __post_init__(self):
        if self.model.key != self.chart.law:
            raise ValueError("mismatched formula and support")


@dataclass(frozen=True)
class Revision:
    plan: Proposal
    regions: tuple

    @property
    def key(self):
        return digest([self.plan.original.key, self.plan.candidate.key,
                       [(r.name, r.chart.key, r.approved) for r in self.regions]])

    def explain(self, point, *, units, mode, withdrawn=()):
        """A JSON-safe conditional reading. No write path to the fact map."""
        x = matrix([point], 2)
        prediction, (label,) = self.read(x, units=units, mode=mode, withdrawn=withdrawn)
        report = dict(revision=self.key, point=x[0].tolist(), units=list(units), mode=mode,
                      status="unsupported", value=None, evidence=[])
        for r in self.regions:
            revoked = sorted(r.chart.origin.groups.intersection(withdrawn))
            item = dict(region=r.name, law=r.model.key, chart=r.chart.key, withdrawn=revoked)
            if not revoked:
                check = r.chart.inspect(x, units=units, mode=mode)
                item.update(groups=sorted(r.chart.origin.groups), radius=r.chart.radius,
                            nearby=int(check.density[0]), local_rms=float(check.local_rms[0]),
                            tolerance=r.chart.tolerance, global_rms=r.errors, approved=r.approved,
                            counterexamples=len(r.chart.counterexamples))
            report["evidence"].append(item)
        if label != "unsupported":
            report.update(status="conditional", region=label, value=float(prediction[0]))
        return report

    def read(self, x, *, units, mode, withdrawn=()):
        x = matrix(x, 2)
        bounds = np.asarray(self.plan.opening.inputs)
        center = np.all((x >= bounds.min(axis=0)) & (x <= bounds.max(axis=0)), axis=1)
        prediction = np.full(len(x), np.nan)
        reason = np.full(len(x), "unsupported", dtype=object)
        for region in self.regions:
            if region.chart.origin.groups.intersection(withdrawn):
                continue
            response = region.chart.inspect(x, units=units, mode=mode)
            selection = response.accepted & (center if region.name == "center" else ~center)
            if region.approved is not None:
                selection &= np.isin(tiles(self.plan.opening, x), region.approved)
            if selection.any():
                prediction[selection] = region.model.predict(x[selection])
                reason[selection] = region.name
        return prediction, tuple(reason)


def explore(opening, menu, source, read, *, policy="adaptive", cap=12, budget=12.,
            cost=None, available=None, seed=0, noise=.00015, floor=0.,
            language=None, search_limit=12000, stable=False):
    """Plan without witnesses. Only read(index) yields a response for that row."""
    if (opening.units != ("1", "1") or len(opening.inputs) < 12 or
            policy not in ("random", "cover", "adaptive", "frozen", "variance") or
            type(cap) is not int or cap < 0 or budget < 0 or floor < 0 or noise <= 0 or
            not np.isfinite([noise, budget, floor]).all() or source.groups & opening.source.groups):
        raise ValueError("invalid experiment or dependent acquisition")
    if type(stable) is not bool or (stable and policy != "variance"):
        raise ValueError("the stability guard requires variance selection")
    menu = matrix(menu, 2).copy()
    n = len(menu)
    prices = np.ones(n) if cost is None else np.asarray(cost, float)
    left = np.ones(n, bool) if available is None else np.array(available, copy=True)
    if (prices.shape != (n,) or not np.isfinite(prices).all() or np.any(prices <= 0)
            or left.shape != (n,) or left.dtype != bool):
        raise ValueError("invalid availability or cost")
    rows = set(map(tuple, menu.tolist()))
    if len(rows) != n or rows.intersection(opening.inputs):
        raise ValueError("repeated question")
    if type(search_limit) is not int or not 2 <= search_limit <= 500000:
        raise ValueError("invalid syntax budget")
    if language is not None and language.excluded & source.groups:
        raise Unresolved("withdrawn_experiment")
    base, tested, inherited = single(opening, language, search_limit)
    if inherited:
        if inherited & (opening.source.groups | source.groups):
            raise ValueError("dependent parent and observations")
        origin = Source(opening.source.name, tuple(sorted(inherited.union(opening.source.lineage))))
        opening = replace(opening, source=origin)
    chosen, answers, spent = [], [], 0.
    x, y = np.asarray(opening.inputs), np.asarray(opening.outputs)
    initial_span = np.ptp(x, axis=0)
    scale = np.where(initial_span > 0, initial_span, 1.)
    rng = np.random.default_rng(seed)
    stop = "cap"
    model = base
    for _ in range(cap):
        eligible = np.flatnonzero(left & (prices <= budget-spent))
        if not len(eligible):
            stop = "unavailable" if not left.any() else "cost"
            break
        if policy == "random":
            i = int(rng.choice(eligible))
        else:
            novelty = distance(menu[eligible]/scale, x/scale).min(axis=1)
            utility = novelty**2
            if policy == "variance":
                current, utility = contest(base, x, y, menu[eligible], noise, integrated=True)
                tested += len(POWERS)+1
            elif policy in ("adaptive", "frozen"):
                _, risk = contest(base, x, y, menu[eligible], noise)
                tested += len(POWERS)+1
                utility *= 1+np.log1p(risk/FIT**2)
            gain = utility/prices[eligible]
            if gain.max() <= floor:
                ready = not stable or len(chosen) >= 4
                if stable and ready:
                    for omitted in range(len(opening.inputs), len(x)):
                        partial, _ = contest(base, np.delete(x, omitted, axis=0),
                                             np.delete(y, omitted), menu[:1], noise)
                        tested += len(POWERS)+1
                        if partial.power != current.power:
                            ready = False
                            break
                if ready:
                    stop = "stable" if stable else "low_gain"
                    break
            i = int(eligible[gain.argmax()])
        value = float(read(i))
        if not np.isfinite(value):
            raise ValueError("invalid reply")
        left[i] = False
        spent += float(prices[i])
        chosen.append(i)
        answers.append(value)
        x = np.vstack((x, menu[i]))
        y = np.append(y, value)
    extra = None
    if chosen:
        extra = Sample.read(source, menu[chosen], answers, opening.units, opening.mode)
        if policy != "frozen":
            model, _ = contest(base, x, y, menu[:1], noise)
            tested += len(POWERS)+1
    return Proposal(opening, extra, base, model, tuple(chosen), spent, tested, stop)


def tiles(opening, x):
    """Fixed partition, with the original box occupying cells 5, 6, 9 and 10."""
    values = np.asarray(opening.inputs)
    low, high = values.min(axis=0), values.max(axis=0)
    if np.any(low >= high):
        raise ValueError("degenerate opening")
    u = matrix(x, 2)
    cell = (u >= (low+high)/2).astype(int) + (u >= low) + (u > high)
    return 4*cell[:, 0]+cell[:, 1]
