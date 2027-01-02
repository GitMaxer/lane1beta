"""Form a theory, interrogate its rivals, then freeze before replication."""
from dataclasses import dataclass, replace
from itertools import combinations
import numpy as np
from .composition import SUM, grammar, ports, predict_all, separate
from .compound import products
from .core import _names, digest
from .induction import CommonAxis, Shift, Polynomial, induce, intersection, quartic
from .panels import Origin
from .temporal import rms
from .validity import Sample
from .witness import Source, Unresolved

TOLERANCE = .03


@dataclass(frozen=True)
class Design:
    """One intervention namespace. Heads identify specific versions of laws."""
    mode: str
    pairs: tuple
    target: str

    def __post_init__(self):
        if (type(self.pairs) is not tuple or not 2 <= len(self.pairs) <= 8 or
                any(type(p) is not tuple or len(p) != 2 for p in self.pairs)):
            raise ValueError("two to eight pairs of laws required")
        names = sum(self.pairs, ())+(self.target,)
        _names(self.mode, *names)
        if len(set(names)) != len(names):
            raise ValueError("distinct law versions required")

    def read(self, sources, rows, views, target=None):
        """One source per pair. A probe cannot carry the target."""
        points = ports(rows)
        sources, views = tuple(sources), tuple(views)
        if (len(views) != len(self.pairs) or len(sources) != len(views)+(target is not None)
                or not all(isinstance(s, Source) for s in sources)
                or any(a.groups & b.groups for a, b in combinations(sources, 2))):
            raise ValueError("distinct instruments and ancestry required")
        data = np.asarray(views, dtype=float)
        if data.shape != (len(views), len(points), 2) or not np.isfinite(data).all():
            raise ValueError("one finite residual per setting and law required")
        arrays = tuple(tuple(map(tuple, x.tolist())) for x in data)
        answer = None if target is None else Sample.read(sources[-1], points, target, mode=self.mode)
        return Readings(self, sources[:len(views)], tuple(map(tuple, points.tolist())), arrays, answer)


@dataclass(frozen=True)
class Readings:
    design: Design
    sources: tuple
    rows: tuple
    views: tuple
    target: Sample | None

    def __post_init__(self):
        if (not isinstance(self.design, Design) or type(self.rows) is not tuple or
                type(self.views) is not tuple or type(self.sources) is not tuple or
                len(self.views) != len(self.design.pairs) or len(self.sources) != len(self.views)
                or any(type(p) is not tuple for p in self.rows)
                or any(type(v) is not tuple or any(type(row) is not tuple for row in v)
                       for v in self.views)
                or np.shape(self.views) != (len(self.views), len(self.rows), 2)
                or not np.isfinite(self.views).all()):
            raise ValueError("invalid or mutable law measurements")
        ports(self.rows)
        sources = self.sources
        if self.target is not None:
            if (self.target.mode != self.design.mode or self.target.inputs != self.rows
                    or self.target.units != ("1", "1")):
                raise ValueError("mismatched target")
            sources += (self.target.source,)
        if (not all(isinstance(s, Source) for s in sources) or
                any(a.groups & b.groups for a, b in combinations(sources, 2))):
            raise ValueError("linked sources")

    @property
    def origin(self):
        groups = frozenset().union(*(s.groups for s in self.sources))
        subjects = frozenset(digest([self.design.mode, ("1", "1"), [float(v) for v in p]])
                             for p in self.rows)
        base = Origin(groups, subjects, frozenset([digest([self.rows, self.views])]))
        return base if self.target is None else base.merge(self.target.origin)

    @property
    def key(self):
        return digest([vars(self.design), self.rows, self.views, [vars(s) for s in self.sources],
                       None if self.target is None else
                       [vars(self.target.source), self.target.outputs]])


def _response(z, y):
    """Select the smallest supported readout, including a possible quadratic."""
    for degree in (1, 2):
        table = np.vander(z, degree+1, increasing=True)
        weights, _, rank, _ = np.linalg.lstsq(table, y, rcond=1e-8)
        if (rank == degree+1 and np.linalg.cond(table) < 200 and
                np.std(y) > .05 and rms(table@weights-y) <= .012):
            return tuple(weights.tolist())
    raise Unresolved("unsupported_readout")


@dataclass(frozen=True)
class Question:
    version: str
    point: tuple
    predictions: tuple


@dataclass(frozen=True)
class Trial:
    question: Question
    measured: tuple
    eliminated: tuple
    evidence: str


@dataclass(frozen=True)
class Contest:
    design: Design
    axis: CommonAxis
    symbol: Shift | Polynomial
    response: tuple
    candidates: tuple
    trials: tuple
    origin: Origin
    key: str
    parent: str | None
    peak: float
    revised_at: int = 0

    def revise(self):
        """Use contradictions once to grow a cross-term in learned coordinates."""
        if self.candidates or not self.trials or self.revised_at:
            raise Unresolved("not_a_new_refutation")
        rows = [t.question.point for t in self.trials]
        observed = np.asarray([t.measured for t in self.trials])
        x, y = ports(rows).T
        values = self.symbol.values(int(max(x.max(), y.max())))
        u, v = values[x]-values[0], values[y]-values[0]
        bases = grammar()
        residuals = observed.mean(axis=1)[:, None]-predict_all(self.symbol, bases, rows)
        options = []
        for i, j in products(4):
            if not (i and j):
                continue  # preserve both single-port identities
            feature = u**i*v**j
            if np.linalg.norm(feature) < .05:
                continue
            gains = feature @ residuals/(feature @ feature)
            for k, gain in enumerate(gains):
                if not 1e-4 < abs(gain) <= 4.:
                    continue
                residual = residuals[:, k]-feature*gain
                error = observed-observed.mean(axis=1)[:, None]+residual[:, None]
                if np.max(abs(error)) <= TOLERANCE:
                    options.append(("interaction", bases[k], i, j, float(gain)))
        if not options:
            raise Unresolved("no_supported_extension")
        return replace(self, candidates=tuple(options), revised_at=len(self.trials),
                       key=digest(["revision.16", self.key, options]))

    def ask(self, menu, *, rng=None, plan=False, challenge=False):
        if not self.candidates:
            raise Unresolved("all_refuted")
        rows = ports(menu)
        rows = np.array([p for p in rows if digest([self.design.mode, ("1", "1"),
                         list(map(float, p))]) not in self.origin.subjects])
        if not len(rows):
            raise Unresolved("empty_menu")
        predictions = predict_all(self.symbol, self.candidates, rows)
        if rng is not None:
            i = int(rng.integers(len(rows)))
        elif challenge and len(self.candidates) == 1 and not self.revised_at:
            # Even a single survivor can be wrong. Excite the lowest-degree
            # omitted cross-term without changing the model or seeing labels.
            u = self.symbol.values(int(rows.max()))
            leverage = abs((u[rows[:, 0]]-u[0])*(u[rows[:, 1]]-u[0]))
            i = int(leverage.round(9).argmax())
        else:
            i = separate(predictions, TOLERANCE, plan=plan)
        return Question(self.key, tuple(rows[i].tolist()), tuple(predictions[i].tolist()))

    def answer(self, question, observation):
        if (question.version != self.key or observation.design != self.design or
                observation.target is not None or
                observation.rows != (question.point,) or self.ask([question.point]) != question):
            raise ValueError("unmatched or stale probe")
        origin = self.origin.separate(observation.origin)
        z = self.axis.project(observation.views)[0]
        errors = abs(z[:, None]-question.predictions)
        keep = np.max(errors, axis=0) <= TOLERANCE
        survivors = tuple(e for e, ok in zip(self.candidates, keep) if ok)
        lost = tuple(e for e, ok in zip(self.candidates, keep) if not ok)
        trial = Trial(question, tuple(z.tolist()), lost, observation.key)
        key = digest([self.key, question.point, observation.key, survivors])
        return replace(self, origin=origin, candidates=survivors, key=key,
                       trials=self.trials+(trial,))

    def _infer(self, rows):
        if len(self.candidates) != 1:
            raise Unresolved("need_one_survivor")
        z = predict_all(self.symbol, self.candidates, rows)[:, 0]
        return z, np.polynomial.polynomial.polyval(z, self.response)

    def audit(self, first, second):
        if len(self.candidates) != 1 or len(self.trials) <= self.revised_at:
            raise Unresolved("untested_or_ambiguous")
        origin, errors = self.origin, []
        for batch in (first, second):
            if batch.design != self.design or batch.target is None or len(batch.rows) < 8:
                raise ValueError("need a complete matching replication")
            origin = origin.separate(batch.origin)
            z, y = self._infer(batch.rows)
            inferred = self.axis.project(batch.views)
            errors.append(tuple(rms(column-z) for column in inferred.T)+(rms(y-batch.target.outputs),))
        key = digest(["audited.16", self.key, first.key, second.key])
        peak = max(self.peak, *(abs(v) for b in (first, second) for v in b.target.outputs))
        return Verdict(self, key, origin, tuple(errors), peak)


@dataclass(frozen=True)
class Verdict:
    model: Contest
    key: str
    origin: Origin
    errors: tuple
    peak: float

    def __post_init__(self):
        if (len(self.errors) != 2 or any(len(row) != len(self.model.design.pairs)+1
                for row in self.errors) or not np.isfinite(self.errors).all()
                or np.min(self.errors) < 0 or self.peak < self.model.peak):
            raise ValueError("invalid review")

    @property
    def passed(self):
        return all(error <= TOLERANCE for panel in self.errors for error in panel)


def form(axis, calibration, *, variant="full", donor=None):
    """Calibration may label only an axis subset, using a distinct instrument."""
    if axis.target is not None or len(axis.rows) < 12:
        raise ValueError("unlabelled opening required")
    if axis.rows != tuple((i, 0) for i in range(len(axis.rows))):
        raise ValueError("need a complete ordered single-port sweep from zero")
    if (calibration.mode != axis.design.mode or calibration.units != ("1", "1") or
            len(calibration.inputs) < 8 or not set(calibration.inputs) <= set(axis.rows)
            or len(set(calibration.inputs)) != len(calibration.inputs) or
            calibration.origin.groups & axis.origin.groups):
        raise ValueError("separate target source on distinct opening settings required")
    if variant not in ("full", "fixed", "single", "quartic"):
        raise ValueError("unknown control")
    origin = axis.origin.merge(calibration.origin)
    inherited = parent = None
    if donor is not None:
        if (not donor.passed or not isinstance(donor.model.symbol, Shift) or
                donor.model.design.mode == axis.design.mode):
            raise ValueError("need an admitted operator from another setting")
        origin = origin.separate(donor.origin)
        inherited, parent = donor.model.symbol.step, donor.key
    coordinate, z = intersection(axis.views, single=variant == "single")
    symbol = quartic(z) if variant == "quartic" else induce(z, inherited=inherited)
    selected = z[[int(x) for x, _ in calibration.inputs]]
    response = _response(selected, np.array(calibration.outputs))
    candidates = (SUM,) if variant == "fixed" else grammar()
    key = digest(["formation.16", axis.key, vars(calibration.source), calibration.inputs,
                  calibration.outputs, parent, variant, vars(symbol), coordinate.weights,
                  response, candidates])
    return Contest(axis.design, coordinate, symbol, response, candidates, (), origin, key, parent,
                   max(map(abs, calibration.outputs)))
