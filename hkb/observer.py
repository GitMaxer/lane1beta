"""Finite observer models. Agreement leaves all compatible causes live."""
from dataclasses import dataclass, replace
from math import isfinite
from .core import _names
from .witness import Source, Unresolved


@dataclass(frozen=True)
class Path:
    source: Source
    response: tuple  # dimensionless contrast for each hypothesis, in declared order
    price: float = 1.
    available: bool = True

    def __post_init__(self):
        if (not isinstance(self.source, Source) or type(self.response) is not tuple
                or not self.response or not all(map(isfinite, self.response))
                or not isfinite(self.price) or self.price <= 0 or type(self.available) is not bool):
            raise ValueError("invalid observer path")


@dataclass(frozen=True)
class Observer:
    causes: tuple
    margin: float
    records: tuple = ()
    excluded: frozenset = frozenset()
    reference: frozenset = frozenset()

    def __post_init__(self):
        _names(*self.causes)
        if (type(self.causes) is not tuple or len(set(self.causes)) != len(self.causes)
                or not self.causes or not isfinite(self.margin) or self.margin < 0):
            raise ValueError("invalid hypotheses or tolerance")

    @property
    def groups(self):
        return self.excluded.union(*(p.source.groups for p, _ in self.records))

    @property
    def compatible(self):
        if self.reference & self.excluded:
            return tuple(range(len(self.causes)))
        return tuple(i for i in range(len(self.causes)) if all(
            path.source.groups & self.excluded or abs(path.response[i]-value) <= self.margin
            for path, value in self.records))

    @property
    def alternatives(self):
        return tuple(self.causes[i] for i in self.compatible)

    @property
    def status(self):
        n = len(self.compatible)
        return "unexplained" if not n else "conditional" if n == 1 else "indistinguishable"

    def without(self, group):
        _names(group)
        return replace(self, excluded=self.excluded | {group})

    def _usable(self, path):
        if self.reference & self.excluded:
            return False
        if len(path.response) != len(self.causes):
            raise ValueError("response signature does not match vocabulary")
        return path.available and not self.groups.intersection(path.source.groups)

    def record(self, path, value):
        if not self._usable(path) or not isfinite(value):
            raise ValueError("unavailable, repeated or malformed observation")
        return replace(self, records=self.records+((path, float(value)),))

    def choose(self, paths, budget, min_gain=0.):
        """Expected fraction of ordered pairs separated, per cost, uniform prior."""
        if not isfinite(budget) or budget < 0 or not isfinite(min_gain) or min_gain < 0:
            raise ValueError("invalid measurement budget")
        ix = self.compatible
        best, choice = min_gain, None
        for path in paths:
            if len(ix) < 2 or not self._usable(path) or path.price > budget:
                continue
            separated = sum(abs(path.response[i]-path.response[j]) > 2*self.margin
                            for i in ix for j in ix)
            gain = separated/(len(ix)**2*path.price)
            if gain > best:
                best, choice = gain, path
        return choice


def from_stream(result, causes, signatures, sources, margin=.15):
    """Interpret a stable U11 signal under explicit alternative path responses."""
    if result.estimate is None or len(result.windows) != 2:
        raise Unresolved("unstable_or_unidentified")
    if result.groups != frozenset().union(*(s.groups for s in sources)):
        raise ValueError("wrong stream sources")
    values = tuple((a+b)/2 for a, b in zip(result.windows[0].effect, result.windows[1].effect))
    if abs(values[0]) < .08:
        raise Unresolved("no_reference_contrast")
    view = Observer(causes, margin, reference=sources[0].groups)
    for source, response, v in zip(sources, signatures, values, strict=True):
        view = view.record(Path(source, response), v/values[0])
    return view
