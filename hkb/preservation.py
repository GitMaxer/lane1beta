"""Selection and local repair precede both audits. Keep the unmodified versions."""
from dataclasses import dataclass, replace
import numpy as np
from .compound import complexity
from .core import digest
from .offspring import Family, squared
from .panels import Origin
from .validity import matrix


def errors(family, selection):
    x = np.asarray(selection.sample.inputs)
    y = selection.sample.outputs-family.archive.parent.model.predict(x)
    _, delta = family.route(x)
    return y, y-delta


def assess(family, selection):
    """Selection loss in equivalent violations plus a cost per coefficient."""
    family.archive.check(selection, family.archive.origin)
    t = family.archive.parent.chart.tolerance
    before, after = errors(family, selection)
    lost = int(np.sum((abs(before) <= t) & (abs(after) > t)))
    size = sum(map(complexity, family.models))
    loss = np.sum(np.minimum((after/t)**2, 9.)) + 4*lost + .35*size
    return float(loss), lost, size


@dataclass(frozen=True)
class Revision(Family):
    previous: Family
    proposed: Family
    selection: str
    provenance: Origin
    reasons: tuple
    repairs: tuple  # selection index, coordinate, parent or prior
    witnesses: tuple

    def __post_init__(self):
        object.__setattr__(self, "key", digest(["revision.15", self.previous.key,
                            self.proposed.key, self.selection, self.reasons,
                            self.repairs, self.witnesses]))

    def route(self, x):
        x = matrix(x, 2)
        owner, delta = self.proposed.route(x)
        if not self.repairs:
            return owner, delta
        old, prior = self.previous.route(x)
        points = np.asarray([p for _, p, _ in self.repairs])/self.scale
        codes = np.array([use_prior for _, _, use_prior in self.repairs])
        for start in range(0, len(x), 256):
            d = squared(x[start:start+256]/self.scale, points)
            j = d.argmin(axis=1)
            rows = np.flatnonzero(d[np.arange(len(d)), j] <= (.55*self.radius)**2)
            use_prior = codes[j[rows]]
            ix = start+rows
            owner[ix] = np.where(use_prior, old[ix], -1)
            delta[ix] = np.where(use_prior, prior[ix], 0.)
        return owner, delta

    def audit(self, first, second):
        self.archive.check(second, self.archive.check(first, self.provenance))
        result = super().audit(first, second)
        return replace(result, origin=result.origin.merge(self.provenance),
                       witnesses=result.witnesses+(self.selection, *self.witnesses))


def revise(previous, proposed, selection, *, protect, reasons=(), history=None):
    """Restore a known good prediction only where the new one violated tolerance."""
    if (previous.archive.key != proposed.archive.key or previous.groups != proposed.groups
            or type(protect) is not bool):
        raise ValueError("unaligned revision")
    archive = previous.archive
    origin = archive.check(selection, archive.origin)
    witnesses = ()
    if history is not None:
        origin = origin.separate(history.origin)
        witnesses = (history.key,)
    repairs = []
    if protect:
        t = archive.parent.chart.tolerance
        parent, prior = errors(previous, selection)
        _, fresh = errors(proposed, selection)
        fail = (abs(fresh) > t) & ((abs(prior) <= t) | (abs(parent) <= t))
        for i in np.flatnonzero(fail).tolist():
            repairs.append((i, selection.sample.inputs[i], bool(abs(prior[i]) <= t)))
    return Revision(archive, proposed.mode, proposed.groups, proposed.models, proposed.scale,
                    proposed.radius, previous, proposed, selection.key, origin, tuple(reasons),
                    tuple(repairs), witnesses)
