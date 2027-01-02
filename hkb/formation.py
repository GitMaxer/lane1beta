"""Form a theory, interrogate its rivals, then freeze before replication."""
from dataclasses import dataclass, replace
from itertools import combinations
import numpy as np
from .composition import SUM, grammar, ports, predict_all, separate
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

    def ask(self, menu, *, rng=None):
        if not self.candidates:
            raise Unresolved("all_refuted")
        rows = ports(menu)
        rows = np.array([p for p in rows if digest([self.design.mode, ("1", "1"),
                         list(map(float, p))]) not in self.origin.subjects])
        if not len(rows):
            raise Unresolved("empty_menu")
        predictions = predict_all(self.symbol, self.candidates, rows)
        i = separate(predictions, TOLERANCE) if rng is None else int(rng.integers(len(rows)))
        return Question(self.key, tuple(rows[i].tolist()), tuple(predictions[i].tolist()))

    def answer(self, question, observation):
        if (observation.design != self.design or observation.target is not None or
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
        if len(self.candidates) != 1 or not self.trials:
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
        return Verdict(self, key, origin, tuple(errors))


@dataclass(frozen=True)
class Verdict:
    model: Contest
    key: str
    origin: Origin
    errors: tuple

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
    return Contest(axis.design, coordinate, symbol, response, candidates, (), origin, key, parent)
