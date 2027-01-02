"""Append-only decisions, transferable steps and prospective predictions."""
from dataclasses import dataclass
import numpy as np
from .composition import ports
from .core import _names, digest
from .formation import Verdict, form
from .temporal import rms
from .validity import Sample
from .witness import Unresolved


def crossing(values):
    """First strict change of sign within the ordered path (zero-based)."""
    a = np.asarray(values)
    changes = np.flatnonzero(a[1:]*a[:-1] < 0)
    return int(changes[0]+1) if len(changes) else None


@dataclass(frozen=True)
class Forecast:
    theory: str
    rows: tuple
    predicted: tuple

    @property
    def event(self):
        return crossing(self.predicted)

    @property
    def key(self):
        return digest(["forecast.16", self.theory, self.rows, self.predicted])


@dataclass(frozen=True)
class Outcome:
    forecast: str
    observation: str
    error: float
    event: int | None


class TheoryBook:
    """A ruling remains readable after withdrawal but loses permission to act."""
    def __init__(self):
        self._rulings = {}
        self._retired = set()
        self._forecasts = {}
        self._outcomes = {}

    def record(self, ruling):
        if not isinstance(ruling, Verdict):
            raise ValueError("two audits required")
        if ruling.model.parent is not None:
            parent = self.active(ruling.model.parent)
            if not parent.origin.groups <= ruling.origin.groups:
                raise ValueError("missing ancestry")
        if self._rulings.setdefault(ruling.key, ruling) != ruling:
            raise ValueError("edition changed")
        return ruling.key

    def active(self, key):
        edition = self._rulings[key]
        if self._retired & edition.origin.groups or not edition.passed:
            raise Unresolved("inactive_edition")
        return edition

    def withdraw(self, source):
        _names(source)
        self._retired.add(source)
        return tuple(k for k, v in self._rulings.items() if source in v.origin.groups)

    def transfer(self, key, axis, calibration):
        return form(axis, calibration, donor=self.active(key))

    def seal(self, key, rows):
        edition = self.active(key)
        coords = tuple(map(tuple, ports(rows).tolist()))
        for x, y in coords:
            if digest([edition.model.design.mode, ("1", "1"),
                       [float(x), float(y)]]) in edition.origin.subjects:
                raise ValueError("forecast must be new")
        _, values = edition.model._infer(coords)
        frozen = Forecast(key, coords, tuple(values.tolist()))
        self._forecasts[frozen.key] = frozen
        return frozen

    def score(self, prediction, observed):
        if self._forecasts.get(prediction.key) != prediction or prediction.key in self._outcomes:
            raise ValueError("new sealed forecast required")
        edition = self.active(prediction.theory)
        if (not isinstance(observed, Sample) or observed.inputs != prediction.rows or
                observed.units != ("1", "1") or observed.mode != edition.model.design.mode):
            raise ValueError("wrong experiment, order or units")
        edition.origin.separate(observed.origin)
        result = Outcome(prediction.key, digest([vars(observed.source), observed.outputs]),
                         rms(np.array(prediction.predicted)-observed.outputs),
                         crossing(observed.outputs))
        self._outcomes[prediction.key] = result
        return result

    @property
    def history(self):
        return tuple(self._rulings.values()), tuple(self._forecasts.values()), tuple(self._outcomes.values())

    def adapt(self, key, axis, calibration):
        """Select on the short axis alone, before interventions and audits."""
        parent = self.active(key)
        try:
            return self.transfer(key, axis, calibration)
        except Unresolved:
            # Even a failed suggestion informed this strategy. Retain its origin.
            from dataclasses import replace
            local = form(axis, calibration)
            return replace(local, origin=local.origin.separate(parent.origin), parent=key,
                           key=digest(["local-after-rejection.16", key, local.key]))
