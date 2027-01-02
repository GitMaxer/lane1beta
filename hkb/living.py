"""Multi-root discovery. Targets calibrate a readout only after mechanism search."""
from dataclasses import dataclass
import numpy as np
from .composition import grammar, predict_all, _worst
from .core import digest, _names
from .decomposition import Structure, identify, isolate
from .experimental import Gap, Query, Setup, TargetReadings, accept, setting, locations
from .formation import TOLERANCE
from .inheritance import choose, challenge_indices
from .panels import Origin
from .temporal import rms
from .witness import Unresolved


def features(z):
    products = [z[:, a]*z[:, b] for a in range(z.shape[1]) for b in range(a, z.shape[1])]
    return np.column_stack((np.ones(len(z)), z, *products))


def calibration_points(graph, opening, clamps):
    """Select targets from already observed states using only the covariates."""
    states = np.vstack((graph.recover(opening.views), graph.recover(clamps.views)))
    rows = opening.rows+clamps.rows
    table = features(states)
    indices = []
    information = np.eye(table.shape[1])*1e-5
    for _ in range(16):
        gain = ((table@np.linalg.inv(information))*table).sum(axis=1)
        gain[indices] = -1.
        i = int(gain.round(7).argmax())
        indices.append(i)
        information += np.outer(table[i], table[i])
    return tuple(rows[i] for i in indices), states[indices]


def readout(z, y):
    x = features(z)
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-8)
    if (rank != x.shape[1] or np.linalg.cond(x) > 400 or
            rms(x@coef-y) > .012 or np.std(y) < .05):
        raise Gap("unsupported_readout", "independent_target_calibration")
    return tuple(coef.tolist())


@dataclass(frozen=True)
class Theory:
    setup: Setup
    graph: Structure
    kernels: tuple
    expressions: tuple
    response: tuple
    origin: Origin
    parents: tuple

    def forcing(self, rows):
        self.setup.subjects(rows)
        # Different interventions may deliberately share a pair of port values.
        points = locations(rows)
        unique = tuple(dict.fromkeys(points))
        lookup = {p: i for i, p in enumerate(unique)}
        values = np.column_stack([predict_all(k.shift, (expr,), unique)[:, 0]
                                  for k, expr in zip(self.kernels, self.expressions)])
        return values[[lookup[p] for p in points]]

    def predict(self, rows):
        z = self.graph.solve(self.forcing(rows), rows)
        return z, features(z) @ self.response

    def audit(self, first, second):
        origin, errors = self.origin, []
        for i, batch in enumerate((first, second)):
            if (batch.setup != self.setup or batch.target is None or len(batch.rows) < 8
                    or any(bool(fix) != bool(i) for _, _, fix in batch.rows)):
                raise ValueError("need natural then interventional replication")
            if i and any(len(fix) < min(2, len(self.graph.names)) for _, _, fix in batch.rows):
                raise ValueError("joint intervention required")
            origin = origin.separate(batch.origin)
            z, y = self.predict(batch.rows)
            views = self.graph.decode(batch.views)
            errors.append(tuple(rms(projected[:, j]-z[:, j])
                                for projected in views for j in range(z.shape[1]))
                          +(rms(y-batch.target),))
        return Ruling(self, origin, tuple(errors))


@dataclass(frozen=True)
class Ruling:
    model: Theory
    origin: Origin
    errors: tuple

    @property
    def passed(self):
        return len(self.errors) == 2 and all(
            len(block) == 1+len(self.model.setup.groups)*len(self.model.graph.names)
            and min(block) >= 0 and max(block) <= TOLERANCE and np.isfinite(block).all() for block in self.errors)

    @property
    def key(self):
        m = self.model
        return digest(["living.17", vars(m.setup), vars(m.graph), m.expressions,
                       [(k.shift.key, k.source, k.stride) for k in m.kernels],
                       m.response, m.parents, self.errors, sorted(self.origin.facts),
                       sorted(self.origin.groups)])


@dataclass(frozen=True)
class ResearchResult:
    reason: str
    request: str | None
    questions: tuple
    rank: int
    graph: Structure | None
    remaining: tuple
    theory: Theory | None
    extensions: tuple


def _joint_index(predictions):
    # Minimize a bound on the number of surviving joint theories. The root
    # sets are factorized, so we never materialize the Cartesian product.
    worst = np.column_stack([_worst(np.sort(p, axis=1), TOLERANCE) for p in predictions])
    variance = sum(np.var(p, axis=1) for p in predictions)
    return int(np.lexsort((np.arange(len(worst)), -variance.round(8),
                           worst.sum(axis=1), worst.prod(axis=1)))[0])


def discover(opening, calibration, menu, measure, *, budget=5, rng=None, donors=(),
             policy="local", extend=False, horizon=None, challenge_rng=None):
    """Only requests go to measure. Audits and tests are absent from this API."""
    setup, origin = opening.setup, opening.origin
    n = len(opening.rows)
    if (type(budget) is not int or budget < 1 or n < 16 or opening.target is not None
            or opening.rows != tuple(setting(x, 0) for x in range(n))):
        raise ValueError("complete unlabelled axis and positive question budget required")
    if policy not in ("local", "reuse", "evolve") or horizon not in (None, "random", "active"):
        raise ValueError("invalid transfer policy")
    if not callable(calibration):
        if (calibration.mode != setup.mode or calibration.units != ("1", "1")
                or len(calibration.inputs) < 12 or len(set(calibration.inputs)) != len(calibration.inputs)
                or not set(calibration.inputs) <= set(locations(opening.rows))
                or calibration.origin.groups & origin.groups):
            raise ValueError("independent aligned target readings required")
        origin = origin.merge(calibration.origin)
    parents, library = [], []
    for ruling in donors:
        if not ruling.passed or ruling.model.setup.mode == setup.mode:
            raise ValueError("audited external donor required")
        origin = origin.separate(ruling.origin)
        parents.append(ruling.key)
        library.extend((ruling.key, k.shift.step) for k in ruling.model.kernels)
    available = [setting(*p) for p in menu]
    if not available or setup.subjects(tuple(available)) & origin.subjects:
        raise ValueError("fresh settings required in the menu")
    questions, extensions = [], []
    rank, graph, options = 0, None, ()

    def ask(question):
        nonlocal origin
        receipt = measure(question)
        origin = accept(receipt, setup, question, origin)
        questions.append(question)
        return receipt

    def result(reason, request=None, model=None):
        return ResearchResult(reason, request, tuple(questions), rank, graph,
                              tuple(options), model, tuple(extensions))

    try:
        space = isolate(opening.views)
        rank = space.rank
        clamps = ask(space.request(setup))
        graph = identify(space, clamps)
        drives = graph.drives(opening.views)
        alternatives = []
        check = None
        try:
            kernels = tuple(choose(v, library, policy, alternatives=alternatives) for v in drives.T)
            if horizon and n < 64:
                indices = challenge_indices(alternatives, horizon, challenge_rng)
                check = ask(Query("continuation_check", tuple(setting(i, 0) for i in indices)))
                observed = graph.drives(check.views)

                def contradicts(models):
                    expected = np.column_stack([k.shift.values(127)[list(indices)] for k in models])
                    return np.max(abs(expected-observed)) > .012

                if contradicts(kernels):
                    raise Gap("continuation_error", "longer_axis")
        except Gap as gap:
            if not extend or gap.request != "longer_axis" or n >= 64:
                raise
            extensions.append(gap.args[0])
            tail = ask(Query("longer_axis", tuple(setting(i, 0) for i in range(n, 64))))
            drives = np.vstack((drives, graph.drives(tail.views)))
            kernels = tuple(choose(v, library, policy) for v in drives.T)
            if check is not None and contradicts(kernels):
                raise Gap("unresolved_continuation", "new_operator")
        options = [grammar() for _ in kernels]
        for _ in range(budget):
            if all(len(group) == 1 for group in options) or not available:
                break
            predictions = [predict_all(k.shift, group, locations(available))
                           for k, group in zip(kernels, options)]
            ix = _joint_index(predictions) if rng is None else int(rng.integers(len(available)))
            batch = ask(Query("separate_laws", (available.pop(ix),)))
            actual = graph.drives(batch.views)[0]
            options = [tuple(expr for expr, value in zip(group, p[ix])
                             if abs(value-signal) <= TOLERANCE)
                       for group, p, signal in zip(options, predictions, actual)]
            if not all(options):
                raise Gap("unexplained_drive", "new_operator")
        if not all(len(group) == 1 for group in options):
            raise Gap("indistinguishable", "joint_intervention")
        if callable(calibration):
            rows, selected = calibration_points(graph, opening, clamps)
            request = Query("target_calibration", rows)
            readings = calibration(request)
            if (not isinstance(readings, TargetReadings) or readings.setup != setup or
                    readings.rows != rows or origin.groups & readings.source.groups):
                raise ValueError("target selection changed or reused an instrument")
            questions.append(request)
            origin = origin.merge(readings.origin)
            y = readings.values
        else:
            selected = graph.recover(opening.views)[[int(x) for x, _ in calibration.inputs]]
            y = calibration.outputs
        response = readout(selected, np.array(y))
        model = Theory(setup, graph, kernels, tuple(g[0] for g in options),
                       response, origin, tuple(parents))
        return result("ready", model=model)
    except Gap as gap:
        return result(str(gap), gap.request)
    except Unresolved as exc:
        return result(str(exc), "shorter_horizon")


class LivingBook:
    """Track complete source ancestry, including consulted but rejected donors."""
    def __init__(self):
        self._editions = {}
        self._retired = set()

    def register(self, ruling):
        if not isinstance(ruling, Ruling) or not ruling.passed:
            raise Unresolved("unsupported_edition")
        for parent in ruling.model.parents:
            if not self.active(parent).origin.groups <= ruling.origin.groups:
                raise ValueError("lost ancestor")
        self.require_sources(ruling.origin.groups)
        if self._editions.setdefault(ruling.key, ruling) != ruling:
            raise ValueError("inconsistent evidence for the same key")
        return ruling.key

    def active(self, key):
        edition = self._editions[key]
        if self._retired & edition.origin.groups:
            raise Unresolved("withdrawn_evidence")
        return edition

    def research(self, *args, parents=(), **kwargs):
        return discover(*args, donors=tuple(self.active(k) for k in parents), **kwargs)

    def require_sources(self, groups):
        if self._retired.intersection(groups):
            raise Unresolved("withdrawn_evidence")

    def withdraw(self, source):
        _names(source)
        self._retired.add(source)
        return tuple(k for k, edition in self._editions.items() if source in edition.origin.groups)
