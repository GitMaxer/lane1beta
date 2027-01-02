"""Promote a frozen rival only after a separate old-answer retention panel."""
from dataclasses import dataclass, replace
import numpy as np
from .core import digest
from .offspring import Adjudication
from .temporal import rms
from .witness import Unresolved


@dataclass(frozen=True)
class Comparison:
    key: str
    gained: int
    lost: int
    error: float
    confirmed: bool
    eligible: bool


@dataclass(frozen=True)
class Promotion:
    versions: tuple
    checks: tuple
    selected: int
    panel: str
    decision: Adjudication

    @property
    def key(self):
        return digest(["promotion.15", self.panel, self.selected, [vars(c) for c in self.checks]])

    def predict(self, x, *, units, mode, withdrawn=(), probe=False):
        if self.decision.origin.groups.intersection(withdrawn):
            raise Unresolved("withdrawn_promotion")
        return self.decision.predict(x, units=units, mode=mode, probe=probe)


def promote(previous, rivals, panel):
    versions = (previous, *rivals)
    if not rivals or len({v.key for v in versions}) != len(versions):
        raise ValueError("distinct frozen versions required")
    archive = previous.decision.family.archive
    if any(v.decision.family.archive.key != archive.key for v in versions):
        raise ValueError("different experiment versions")
    # Candidates can share observations. The retention panel must be new to all.
    seen = previous.decision.origin.merge(*(v.decision.origin for v in rivals))
    combined = archive.check(panel, seen)
    t = archive.parent.chart.tolerance
    s = panel.sample
    checks = []
    for i, v in enumerate(versions):
        d = v.decision
        forecast, _ = d.predict(s.inputs, units=s.units, mode=s.mode, probe=True)
        error = abs(s.outputs-forecast)
        current = error <= t
        if not i:
            old, before = current, rms(error)
        gained, lost = int(sum(current & ~old)), int(sum(old & ~current))
        report = d.transfer(panel)
        confirmed = bool(report.checks) and all(c.state == "passed" for _, c in report.checks)
        valid = confirmed and gained >= 6 and not lost and rms(error) < before
        checks.append(Comparison(v.key, gained, lost, rms(error), confirmed, valid))
    selected = min((i for i, c in enumerate(checks) if c.eligible),
                   key=lambda i: (-checks[i].gained, checks[i].error, i), default=0)
    d = versions[selected].decision
    receipt = digest([panel.key, [vars(c) for c in checks], selected])
    released = replace(d, origin=combined, witnesses=d.witnesses+(receipt,))
    return Promotion(versions, tuple(checks), selected, panel.key, released)
