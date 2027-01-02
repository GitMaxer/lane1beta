"""Immutable multichannel measurements and intervention identities for U17."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .core import _names, digest
from .panels import Origin
from .witness import Source, Unresolved


class Gap(Unresolved):
    """Failure paired with a concrete next experiment."""
    def __init__(self, reason, request):
        super().__init__(reason)
        self.request = request


def frozen(a):
    return tuple(map(tuple, np.asarray(a).tolist()))


def setting(x, y, *fix):
    if any(type(p) is not tuple or len(p) != 2 for p in fix):
        raise ValueError("a clamp binds a name to a scalar")
    _names(*(k for k, v in fix))
    if (type(x) is not int or type(y) is not int or min(x, y) < 0 or max(x, y) > 127
            or len({k for k, _ in fix}) != len(fix)
            or any(not np.isfinite(v) or abs(v) > 2 for _, v in fix)):
        raise ValueError("invalid point or conflicting intervention")
    return x, y, tuple(sorted((k, float(v)+0.) for k, v in fix))


def locations(rows):
    return tuple((x, y) for x, y, _ in rows)


@dataclass(frozen=True)
class Setup:
    mode: str
    groups: tuple
    switches: tuple
    target: str

    def __post_init__(self):
        if (type(self.switches) is not tuple or not 1 <= len(self.switches) <= 8 or
                type(self.groups) is not tuple or len(self.groups) < 2 or
                any(type(g) is not tuple or not g for g in self.groups)):
            raise ValueError("immutable groups and interventions required")
        names = sum(self.groups, ()) + self.switches + (self.target,)
        _names(self.mode, *names)
        if len(set(names)) != len(names):
            raise ValueError("distinct role names required")

    def subjects(self, rows):
        if type(rows) is not tuple or not rows or len(set(rows)) != len(rows):
            raise ValueError("distinct immutable settings required")
        ids = set()
        for row in rows:
            x, y, fix = row
            if (setting(x, y, *fix) != row or
                    any(k not in self.switches for k, _ in fix)):
                raise ValueError("unknown or noncanonical clamp")
            ids.add(digest([self.mode, setting(x, y, *fix)]))
        return frozenset(ids)

    def read(self, rows, sources, views, target=None):
        return Survey(self, tuple(rows), tuple(sources), tuple(frozen(v) for v in views),
                      None if target is None else tuple(map(float, target)))


@dataclass(frozen=True)
class Survey:
    setup: Setup
    rows: tuple
    sources: tuple
    views: tuple
    target: tuple | None

    def __post_init__(self):
        self.setup.subjects(self.rows)
        if (type(self.sources) is not tuple or type(self.views) is not tuple or
                len(self.views) != len(self.setup.groups) or
                len(self.sources) != len(self.views)+(self.target is not None) or
                any(not isinstance(s, Source) for s in self.sources) or
                any(a.groups & b.groups for a, b in combinations(self.sources, 2))):
            raise ValueError("independent paths required")
        for group, values in zip(self.setup.groups, self.views):
            if (type(values) is not tuple or any(type(v) is not tuple for v in values)
                    or np.shape(values) != (len(self.rows), len(group))
                    or not np.isfinite(values).all()):
                raise ValueError("bad group readings")
        if self.target is not None and (type(self.target) is not tuple or
                np.shape(self.target) != (len(self.rows),) or not np.isfinite(self.target).all()):
            raise ValueError("invalid target")

    @property
    def origin(self):
        return Origin(frozenset().union(*(s.groups for s in self.sources)),
                      self.setup.subjects(self.rows),
                      frozenset([digest([self.rows, self.views, self.target])]))


@dataclass(frozen=True)
class Query:
    purpose: str
    rows: tuple


def accept(batch, setup, question, origin, *, target=False):
    if (batch.setup != setup or batch.rows != question.rows or
            (batch.target is not None) != target):
        raise ValueError("unmatched apparatus, order, clamps or target availability")
    return origin.separate(batch.origin)


@dataclass(frozen=True)
class TargetReadings:
    setup: Setup
    rows: tuple
    source: Source
    values: tuple

    def __post_init__(self):
        self.setup.subjects(self.rows)
        if (not isinstance(self.source, Source) or type(self.values) is not tuple
                or np.shape(self.values) != (len(self.rows),)
                or not np.isfinite(self.values).all()):
            raise ValueError("one finite target per requested point required")

    @property
    def origin(self):
        return Origin(self.source.groups, self.setup.subjects(self.rows),
                      frozenset([digest([self.rows, self.values])]))
