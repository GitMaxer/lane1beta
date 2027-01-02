"""Chronological, independent regime checks for U16 and U17 rulings."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from .composition import ports
from .core import digest
from .decomposition import propagate
from .experimental import setting
from .diagnostics import sentinel, confirmations
from .formation import TOLERANCE, Verdict
from .living import Ruling, features
from .feedback import Edition, projected
from .panels import Origin
from .validity import Sample


@lru_cache(maxsize=256)
def _feedback_table(network, setup, points):
    # Only deterministic predictions are cached. No incoming observations.
    table = np.column_stack([projected(network, setup, points, off)
                             for off in (None, 0, 1, 2)])
    table.setflags(write=False)
    return table


def hypotheses(ruling, points):
    """Predictions of single changes, generated without test or control labels."""
    if isinstance(ruling, Verdict):
        z, base = ruling.model._infer(points)
        reverse = np.polynomial.polynomial.polyval(-z, ruling.model.response)
        return ("base", "reverse.0"), np.column_stack((base, reverse))
    if isinstance(ruling, Edition):
        table = _feedback_table(ruling.model.network, ruling.model.setup, tuple(points))
        return ("base", "off.0", "off.1", "off.2"), table.copy()
    if not isinstance(ruling, Ruling):
        raise ValueError("unrecognized hypothesis")
    m = ruling.model
    graph = m.graph
    rows = tuple(setting(x, y) for x, y in points)
    drives = m.forcing(rows)
    edges = np.asarray(graph.edges)
    values = {"base": graph.solve(drives, rows)}
    for j in range(len(graph.names)):
        modified = drives.copy()
        modified[:, j] *= -1
        values[f"reverse.{j}"] = graph.solve(modified, rows)
    for i, j in zip(*np.nonzero(edges)):
        cut = edges.copy()
        cut[i, j] = 0.
        values[f"cut.{i}.{j}"] = propagate(drives, graph.names, cut, rows)
    return tuple(values), np.column_stack([features(v)@m.response for v in values.values()])


def _identity(ruling, points):
    if isinstance(ruling, Verdict):
        return frozenset(digest([ruling.model.design.mode, ("1", "1"), [float(x), float(y)]])
                         for x, y in points)
    return ruling.model.setup.subjects(tuple(setting(x, y) for x, y in points))


def _choose(table, count):
    """Cover pairs of regimes repeatedly. One failed path must not decide."""
    i, j = np.triu_indices(table.shape[1], 1)
    diff = abs(table[:, i]-table[:, j])
    separated = diff > 2*TOLERANCE
    support = np.zeros(len(i), dtype=int)
    chosen = []
    for _ in range(count):
        gain = (separated/(1+support)**2).sum(axis=1)
        gain[chosen] = -1
        margin = np.minimum(diff, 1.).sum(axis=1)
        ix = int(np.lexsort((np.arange(len(table)), -margin.round(8), -gain.round(8)))[0])
        support += separated[ix]
        chosen.append(ix)
    return chosen


@dataclass(frozen=True)
class Decision:
    block: int
    controls: tuple
    readings: tuple
    agreements: tuple
    regimes: tuple
    selected: str | None
    rows: tuple
    prediction: tuple
    origin: Origin
    offset: float = 0.


class LiveMonitor:
    """Commit each decision before the next block. Never takes a test reader."""
    def __init__(self, book, key, path, *, reserve=4, distinguish=False, evidence=None,
                 targeted=False):
        if type(reserve) is not int or reserve < 0 or type(distinguish) is not bool:
            raise ValueError("invalid adaptive policy")
        if type(targeted) is not bool or (targeted and not distinguish):
            raise ValueError("targeted checks require discrimination")
        self.targeted = targeted
        self.distinguish = distinguish
        self.book, self.key = book, key
        self.path = tuple(map(tuple, ports(path).tolist()))
        ruling = book.active(key)
        self.mode = (ruling.model.design.mode if isinstance(ruling, Verdict)
                     else ruling.model.setup.mode)
        self._future = _identity(ruling, self.path)
        if self._future & ruling.origin.subjects:
            raise ValueError("forecast overlaps training")
        self._origin = ruling.origin if evidence is None else ruling.origin.separate(evidence)
        book.require_sources(self._origin.groups)
        self._history = ()
        self._position = 0
        self._reserve = reserve
        self._adaptive = None

    @property
    def history(self):
        return self._history

    def advance(self, block, size, menu, observe, *, count=3, adaptive=False):
        if (type(block) is not int or block != len(self.history) or type(size) is not int
                or size < 1 or self._position+size > len(self.path)
                or type(count) is not int or count < 3 or type(adaptive) is not bool
                or (adaptive and count != 3)
                or self._adaptive not in (None, adaptive)):
            raise ValueError("out-of-order block, size or budget")
        ruling = self.book.active(self.key)
        self.book.require_sources(self._origin.groups)
        choices = tuple(map(tuple, ports(menu).tolist()))
        if (len(choices) < count or
                _identity(ruling, choices) & (self._origin.subjects | self._future)):
            raise ValueError("reserve enough fresh controls outside the entire test path")
        names, table = hypotheses(ruling, choices)
        indices = _choose(table, count)
        origin = self._origin
        readings = []

        def read(j):
            nonlocal origin
            p = choices[indices[j]]
            sample = observe(block, j, p)
            if (not isinstance(sample, Sample) or sample.mode != self.mode
                    or sample.units != ("1", "1") or sample.inputs != (p,)):
                raise ValueError("wrong control reading")
            self.book.require_sources(sample.origin.groups)
            ids = _identity(ruling, (p,))
            receipt = Origin(sample.origin.groups, ids, sample.origin.facts)
            origin = origin.separate(receipt)
            readings.append(sample.outputs[0])

        previous = self.history[-1] if self.history else None
        prior = previous.selected if previous else "base"
        offset = previous.offset if previous else 0.
        if self.targeted and adaptive and prior is not None:
            current = names.index(prior) if prior in names else 0
            indices[0] = sentinel(table, current, offset)
        read(0)
        if adaptive:
            prior_ix = names.index(prior) if prior in names else 0
            surprise = prior is None or abs(readings[0]-table[indices[0], prior_ix]-offset) > TOLERANCE
            if not surprise or self._reserve < 2:
                indices = indices[:1]
            elif self.targeted:
                indices[1:] = confirmations(table, indices[0], readings[0])
            elif self.distinguish:
                # The first response defines an offset rival. Only held-out
                # controls can reject or corroborate this new parameter.
                delta = readings[0]-table[indices[0], 0]
                enhanced = np.column_stack((table, table[:, 0]+delta))
                rest = np.delete(np.arange(len(table)), indices[0])
                chosen = _choose(enhanced[rest], 2)
                indices[1:] = rest[chosen].tolist()
        for j in range(1, len(indices)):
            read(j)
        matches = (abs(table[indices]-np.array(readings)[:, None]) <= TOLERANCE).sum(axis=0)
        rows = self.path[self._position:self._position+size]
        selected = None
        if adaptive and len(indices) == 1:
            if not surprise:
                selected = prior
        else:
            offset = 0.
            # One outlier is tolerated, but ties never become decisions.
            allowed = np.flatnonzero(matches >= count-1)
            if len(allowed) == 1:
                selected = names[allowed[0]]
            if adaptive:
                residuals = np.asarray(readings)-table[indices, 0]
                # Only the first measurement can set the new parameter.
                shift = residuals[0]
                if abs(shift) > TOLERANCE and np.max(abs(residuals[1:]-shift)) <= TOLERANCE:
                    if not len(allowed):
                        selected, offset = "offset", float(shift)
                    else:
                        selected = None
        prediction = (0.,)*size
        if selected is not None:
            i = names.index(selected) if selected != "offset" else 0
            prediction = tuple((hypotheses(ruling, rows)[1][:, i]+offset).tolist())
        controls = tuple(choices[i] for i in indices)
        decision = Decision(block, controls, tuple(readings), tuple(matches.tolist()), names,
                            selected, rows, prediction, origin, offset)
        self.book.active(self.key)
        self.book.require_sources(origin.groups)
        self._adaptive = adaptive
        if adaptive:
            self._reserve -= len(indices)-1
        self._history += (decision,)
        self._origin = origin
        self._position += size
        return decision

    def hold(self, block, size=1):
        """Advance without a check, carrying forward only the last decision."""
        if (not self.history or type(block) is not int or block != len(self.history)
                or type(size) is not int or size < 1 or self._position+size > len(self.path)):
            raise ValueError("a prior decision and a fresh block are required")
        ruling = self.book.active(self.key)
        self.book.require_sources(self._origin.groups)
        previous = self.history[-1]
        rows = self.path[self._position:self._position+size]
        names, table = hypotheses(ruling, rows)
        prediction = (0.,)*size
        if previous.selected is not None:
            i = names.index(previous.selected) if previous.selected != "offset" else 0
            prediction = tuple((table[:, i]+previous.offset).tolist())
        decision = Decision(block, (), (), (), names, previous.selected,
                            rows, prediction, self._origin, previous.offset)
        self._position += size
        self._history += (decision,)
        return decision
