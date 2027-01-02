"""Chronological monitoring of a conditional response without relabeling the past."""
from dataclasses import dataclass, field
import numpy as np
from .core import digest
from .offspring import Adjudication, Evidence
from .panels import Origin
from .validity import Sample, matrix
from .witness import Source, Unresolved


@dataclass(frozen=True)
class Window:
    step: int
    indices: tuple
    predicted: tuple
    readings: tuple
    matches: int
    reversed: int
    status: str
    alternatives: tuple
    evidence: str


@dataclass(frozen=True)
class Sentinel:
    law: Adjudication
    windows: tuple = ()
    receipts: tuple = ()
    origin: Origin = field(init=False)

    def __post_init__(self):
        if len(self.law.children) != 1 or len(self.windows) != len(self.receipts):
            raise ValueError("need one admitted child and complete monitor history")
        origin = self.law.origin
        for step, (w, receipt) in enumerate(zip(self.windows, self.receipts)):
            if w.step != step:
                raise ValueError("nonsequential windows")
            origin = origin.separate(receipt)
        object.__setattr__(self, "origin", origin)

    @property
    def key(self):
        return digest(["sentinel.15", self.law.children[0].key, [vars(w) for w in self.windows]])

    @property
    def active(self):
        return not self.windows or self.windows[-1].status == "active"

    def observe(self, step, menu, source, read):
        if type(step) is not int or step != len(self.windows) or not isinstance(source, Source):
            raise ValueError("stale step or unbound source")
        x = matrix(menu, 2)
        archive = self.law.family.archive
        chart = archive.parent.chart
        ids = frozenset(digest([chart.mode, chart.units, [z+0. for z in row]]) for row in x.tolist())
        if len(ids) != len(x) or len(ids) < 4:
            raise ValueError("need four distinct questions")
        design = Origin(source.groups, ids, frozenset())
        self.origin.separate(design)
        candidate, owner = self.law.predict(x, units=chart.units, mode=chart.mode, probe=True)
        parent = archive.parent.model.predict(x)
        delta = candidate-parent
        ok = (owner >= 0) & (abs(delta) > 2*chart.tolerance)
        ranked = np.argsort(-abs(delta), kind="stable")
        # A weak menu still records four control readings, never a confirmation.
        ix = ranked[:4]
        y = np.array([float(read(int(i))) for i in ix])
        evidence = Evidence(Sample.read(source, x[ix], y, chart.units, chart.mode))
        good = int(sum(abs(y-candidate[ix]) <= chart.tolerance))
        flip = int(sum(abs(y-(parent[ix]-delta[ix])) <= chart.tolerance))
        prior = self.windows[-1].status if self.windows else "active"
        if not ok[ix].all():
            status, alternatives = "insufficient", ("weak_menu",)
        elif good >= 3:
            status = "active" if prior in ("active", "recovering") else "recovering"
            alternatives = ("compatible", "unseen_change")
        else:
            status = "quarantined" if prior in ("suspect", "quarantined") else "suspect"
            alternatives = (("response_reversed", "instrument_reversed") if flip >= 3
                            else ("new_regime", "fault", "model_error"))
        w = Window(step, tuple(ix.tolist()), tuple(candidate[ix].tolist()), tuple(y.tolist()),
                   good, flip, status, alternatives, digest([evidence.key, x.tolist()]))
        return Sentinel(self.law, self.windows+(w,), self.receipts+(design.merge(evidence.origin),))

    def predict(self, x, *, units, mode, withdrawn=(), probe=False):
        if self.origin.groups.intersection(withdrawn):
            raise Unresolved("withdrawn_monitor")
        if self.active:
            return self.law.predict(x, units=units, mode=mode, probe=probe)
        parent = self.law.family.archive.parent
        if tuple(units) != parent.chart.units or mode != parent.chart.mode:
            raise Unresolved("incompatible_context")
        y = parent.model.predict(x)
        if not probe:
            ok = parent.chart.inspect(x, units=units, mode=mode).accepted
            y[~ok] = np.nan
        return y, np.full(len(y), -1, int)

    def evaluate(self, block):
        self.law.family.archive.check(block, self.origin)
        s = block.sample
        return self.predict(s.inputs, units=s.units, mode=s.mode, probe=True)[0]

    def factor(self, policy):
        """Conditional scenario only. Never edit the admitted law or past windows."""
        if policy not in ("frozen", "immediate", "confirm", "hedge"):
            raise ValueError("unknown monitoring policy")
        if policy == "frozen":
            return 1.
        if policy == "immediate" or self.active:
            return float(self.active)
        current = self.windows[-1]
        if current.status == "insufficient":
            return 0.
        if current.matches >= 3:
            # One clean window cancels an isolated alert. Two are required
            # after consecutive conflicting windows.
            return 1. if len(self.windows) >= 2 and self.windows[-2].status == "suspect" else 0.
        if current.reversed >= 3:
            if len(self.windows) >= 2 and self.windows[-2].reversed >= 3 and (
                    self.windows[-2].status != "insufficient"):
                return -1.
            return 1. if policy == "confirm" else .5
        return 0.

    def scenario(self, block, policy, *, withdrawn=()):
        """Score a version on fresh coordinates. Only covariates enter prediction."""
        archive = self.law.family.archive
        archive.check(block, self.origin)
        if self.origin.groups.intersection(withdrawn):
            raise Unresolved("withdrawn_monitor")
        x = block.sample.inputs
        baseline = archive.parent.model.predict(x)
        original = self.law.predict(x, units=block.sample.units,
                                    mode=block.sample.mode, probe=True)[0]
        return baseline+self.factor(policy)*(original-baseline)
