"""One context, one issued law. Observe only after returning the prediction."""
from dataclasses import dataclass, replace
from math import isfinite

from hkb.core import digest, canonical
from hkb.witness import Source, Unresolved
from .discovery import Study, Case, _intervention


@dataclass(frozen=True)
class Reading:
    source: Source
    value: float

    def __post_init__(self):
        if not isfinite(self.value):
            raise ValueError("finite meter reading required")


@dataclass(frozen=True)
class Watch:
    study: Study
    interval: int
    count: int = 0
    status: str = "active"
    seen: frozenset = frozenset()
    sources: frozenset = frozenset()
    pending: Case | None = None
    dispute: tuple = ()

    def __post_init__(self):
        if type(self.interval) is not int or self.interval < 0:
            raise ValueError("nonnegative interval required")

    def step(self, case, *, withdrawn=()):
        if self.pending is not None or self.status != "active":
            raise Unresolved("awaiting observation or suspended")
        if self.sources.intersection(withdrawn):
            raise Unresolved("withdrawn monitor")
        pin = _intervention(case)
        if (case.key in self.study.origin.subjects or pin in self.study.origin.facts or
                case.key in self.seen or pin in self.seen):
            raise ValueError("replayed case")
        value, = self.study.issue((case,), withdrawn).predictions
        if value is None:
            raise Unresolved("insufficient history")
        due = self.interval and (self.count+1) % self.interval == 0
        return value, replace(self, count=self.count+1, pending=case if due else None,
                              seen=self.seen.union((case.key, pin)))

    def measure(self, reading):
        """The second path repeats the pending case, not a second training example."""
        if self.pending is None or self.status != "active":
            raise Unresolved("no pending sample")
        if reading.source.groups.intersection(self.study.origin.groups):
            raise ValueError("monitor linked to calibration")
        expected = self.study.model.predict(self.pending)
        groups = self.sources.union(reading.source.groups)
        if abs(reading.value-expected) <= self.study.tolerance:
            return replace(self, pending=None, sources=groups)
        return replace(self, status="awaiting_repeat", sources=groups,
                       dispute=(expected, reading))

    def repeat(self, second):
        if self.status != "awaiting_repeat":
            raise Unresolved("no open collision")
        if second.source.groups.intersection(self.sources | self.study.origin.groups):
            raise ValueError("independent path required")
        expected, first = self.dispute
        tol = self.study.tolerance
        status = "ambiguous"
        if abs(first.value-second.value) > 2*tol:
            status = "instrument_disagreement"
        elif abs(second.value-expected) > tol:
            status = "replicated_residual"
        return replace(self, status=status, sources=self.sources.union(second.source.groups),
                       dispute=(expected, first, second))

    def record(self, builder, handle):
        if not self.dispute:
            raise Unresolved("no dispute")
        row = builder.rows[handle]
        if (row.kind != "conditional" or row.payload != canonical(self.study.descriptor())
                or frozenset(row.sources) != self.study.origin.groups):
            raise ValueError("different law")
        expected, *meters = self.dispute
        key = builder.register("monitor", digest([self.pending.key, _intervention(self.pending)]),
                               "setting")
        readings = [("observed", builder.bind("measurement", [("setting", key)],
                                             r.value, r.source.groups)) for r in meters]
        return builder.bind("collision", [("expected", handle), *readings],
                            [self.status, expected, self.study.tolerance])
