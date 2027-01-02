"""Learn an inter-chart change of coordinates, with independently fitted inverse."""
from dataclasses import asdict, dataclass
from math import isfinite
import numpy as np

from hkb.core import digest
from hkb.witness import Source, Unresolved
from hkb.panels import Origin
from .synthesis import Samples, Task, synthesize, matrix, rows, Chart
from .transport import Anchors


def _samples(task, anchors, reverse=False):
    if not anchors.groups:
        raise ValueError("missing anchor provenance")
    source = Source(anchors.groups[0], tuple(anchors.groups[1:]))
    x, y = (anchors.y, anchors.x) if reverse else (anchors.x, anchors.y)
    if len(set(map(tuple, x))) != len(x):
        raise Unresolved("non-injective anchors")
    return Samples(task, source, anchors.ids, x, y)


def _cycle(first, second, x):
    _, y, a, _ = first.evaluate(x)
    _, restored, b, _ = second.evaluate(y)
    return y, np.linalg.norm(restored-x, axis=1), a & b


@dataclass(frozen=True)
class Transition:
    forward: Chart
    inverse: Chart
    versions: tuple
    pin: str
    error: float
    tolerance: float
    coverage: float
    required: float

    def __post_init__(self):
        if self.pin != digest(["g11.transition", self.versions, self.forward.key,
                               self.inverse.key, self.required, self.tolerance, self.error, self.coverage]):
            raise ValueError("altered transition")

    @classmethod
    def learn(cls, left, right, training, selection, audit, *, tolerance=.04,
              coverage=.85, policy="auto"):
        """Both anchors and the seam test are independent of future queries.

        Absolute tolerance presupposes comparable normalized coordinate scales.
        """
        if not isfinite(tolerance) or tolerance <= 0 or not 0 < coverage <= 1:
            raise ValueError("invalid limits")
        a = Task("forward", "alignment", (left,), right)
        b = Task("reverse", "alignment", (right,), left)
        proposals = []
        for reverse, task in enumerate((a, b)):
            fit, choose = [_samples(task, panel, reverse) for panel in (training, selection)]
            proposals.append(synthesize(fit, choose, policy=policy))
        # Neither direction gets to adjust after seeing the common audit.
        f, g = (draft.audit(_samples(draft.frame.task, audit, rev), coverage=coverage)
                for rev, draft in enumerate(proposals))
        x, y, _ = audit.matrices()
        p, e, valid_a = _cycle(f.frame, g.frame, x)
        q, h, valid_b = _cycle(g.frame, f.frame, y)
        valid = valid_a & valid_b
        if valid.mean() < coverage or valid.sum() < 6:
            raise Unresolved("unsupported overlap")
        errors = [e, h, np.linalg.norm(p-y, axis=1), np.linalg.norm(q-x, axis=1)]
        worst = float(max(row[valid].max() for row in errors))
        if not isfinite(worst) or worst > tolerance:
            raise Unresolved("inconsistent forward / reverse map")
        versions = (digest(asdict(left)), digest(asdict(right)))
        pin = digest(["g11.transition", versions, f.key, g.key, coverage, tolerance, worst, float(valid.mean())])
        return cls(f, g, versions, pin, worst, tolerance, float(valid.mean()), coverage)

    def transfer(self, value, *, versions, withdrawn=()):
        """Compatible with Interpreter.rank(..., bridge=...)."""
        if tuple(versions) == self.versions:
            first, second = self.forward, self.inverse
        elif tuple(versions) == self.versions[::-1]:
            first, second = self.inverse, self.forward
        else:
            raise Unresolved("different coordinate versions")
        if first.origin.groups.intersection(withdrawn) or second.origin.groups.intersection(withdrawn):
            raise Unresolved("withdrawn anchor")
        x = matrix([value], first.frame.task.width)
        y, loss, valid = _cycle(first.frame, second.frame, x)
        if not valid[0] or loss[0] > self.tolerance or not isfinite(loss[0]):
            raise Unresolved("unsafe chart transition")
        return tuple(y[0].tolist()), float(loss[0]), self.error


@dataclass(frozen=True)
class Confirmation:
    """Read permit tied to the mapping, its checked anchors and revision."""
    link: Transition
    source: Source
    pin: str
    errors: tuple
    origin: Origin

    def transfer(self, value, *, versions, withdrawn=()):
        if self.source.groups.intersection(withdrawn):
            raise Unresolved("retired comparison")
        return self.link.transfer(value, versions=versions, withdrawn=withdrawn)


@dataclass(frozen=True)
class Request:
    link: Transition
    indices: tuple
    ids: tuple
    points: tuple
    source: Source

    def confirm(self, observed):
        xs = self.points
        y = matrix(observed, self.link.inverse.frame.task.width)
        if len(y) != len(xs):
            raise ValueError("one answer per selected anchor")
        checked = Anchors(self.ids, xs, rows(y), (self.source.name, *self.source.lineage))
        a = _samples(self.link.forward.frame.task, checked)
        b = _samples(self.link.inverse.frame.task, checked, True)
        origin = self.link.forward.origin.separate(a.origin)
        self.link.inverse.origin.separate(b.origin)
        diffs = []
        for point, target in zip(xs, y, strict=True):
            f = self.link.transfer(point, versions=self.link.versions)[0]
            g = self.link.transfer(target, versions=self.link.versions[::-1])[0]
            diffs.append(float(max(np.linalg.norm(target-f), np.linalg.norm(np.asarray(point)-g))))
        if max(diffs) > self.link.tolerance:
            raise Unresolved("current calibration disagrees")
        return Confirmation(self.link, self.source, digest([self.link.pin, a.pin]), tuple(diffs), origin)


def request(link, ids, points, source, *, count=3, seed=None, withdrawn=()):
    """Farthest-first on supported inputs. No destination coordinates here."""
    if type(count) is not int or count < 1:
        raise ValueError("positive anchor budget required")
    x = matrix(points, link.forward.frame.task.width)
    if len(ids) != len(x) or len(set(ids)) != len(ids) or len(set(rows(x))) != len(x):
        raise ValueError("distinct requests required")
    if (source.groups.intersection(link.forward.origin.groups) or
            set(ids).intersection(link.forward.origin.subjects) or
            (source.groups | link.forward.origin.groups).intersection(withdrawn)):
        raise Unresolved("dependent or retired anchor")
    eligible = []
    for i, point in enumerate(x):
        if digest((point+0.).tolist()) in link.forward.origin.facts:
            raise ValueError("repeated setting")
        try:
            link.transfer(point, versions=link.versions)
        except Unresolved:
            continue
        eligible.append(i)
    if len(eligible) < count:
        raise Unresolved("too few supported probes")
    if seed is not None:
        picks = np.random.default_rng(seed).choice(eligible, count, replace=False).tolist()
    else:
        z = x[eligible]
        scale = np.maximum(z.std(0), 1e-10)
        z = (z-z.mean(0))/scale
        chosen = [int(np.argmax(np.linalg.norm(z, axis=1)))]
        for _ in range(1, count):
            d = np.linalg.norm(z[:, None, :]-z[chosen], axis=2).min(1)
            d[chosen] = -1.
            chosen.append(int(np.argmax(d)))
        picks = [eligible[k] for k in chosen]
    return Request(link, tuple(picks), tuple(ids[i] for i in picks), rows(x[picks]), source)
