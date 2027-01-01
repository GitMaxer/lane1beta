"""Read collision geometry from measured HKB cases, keeping compatible controls."""
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
import numpy as np
from .core import digest
from .measurement import UNITS, Assessment, Collision
from .registry import CollisionJournal


@dataclass(frozen=True)
class Origin:
    groups: frozenset
    subjects: frozenset
    facts: frozenset

    def merge(self, *others):
        def union(field):
            return getattr(self, field).union(*(getattr(o, field) for o in others))
        return Origin(union("groups"), union("subjects"), union("facts"))

    def separate(self, other):
        if (self.groups & other.groups or self.subjects & other.subjects
                or self.facts & other.facts):
            raise ValueError("overlapping sources, lineage, subjects or observations")
        return self.merge(other)


def canonical_unit(measurement):
    if measurement.unit not in UNITS:
        return None
    dim = UNITS[measurement.unit][0]
    return next(u for u, spec in UNITS.items() if spec == (dim, 1., 0.))


@dataclass(frozen=True)
class Point:
    assessment: Assessment
    inputs: tuple  # role, SI unit, value, fact, release, uncertainty
    origin: Origin
    head_groups: frozenset

    @classmethod
    def read(cls, law, case, journal=None):
        layer, scope, subject, corr = case
        a = layer.evaluate(law, scope, subject, corr)
        if a.status not in ("collision", "compatible", "inferred") or a.expected <= 0:
            raise ValueError("need a positive baseline and a complete uncertainty budget")
        if isinstance(a, Collision) and journal is not None:
            journal.record(layer, a)
        world = layer.world
        groups, ids, inputs = set(), set(), []
        head = world.lookup(scope, subject, law.head)
        blocked = {law.head, *(k for k, v in law.conditions)}
        for role, schema in world.schema.items():
            fs = world.lookup(scope, subject, role)
            for f in fs:
                groups.add(f.source)
                ids.add(f.key)
                if f.key in layer.readings:
                    groups.update(layer.readings[f.key].lineage)
            if role in blocked or not schema.functional or len(fs) != 1:
                continue
            f = fs[0]
            m = layer.readings.get(f.key)
            if not m or (head and head[0].obj == f.obj):
                continue
            unit = canonical_unit(m)
            if unit is None or (head and f.key not in corr.facts):
                continue
            x, u = m.si(unit)
            if x > 0:
                inputs.append((role, unit, x, f.key, m.release, u))
        if not set(law.operator.inputs) <= {p[0] for p in inputs}:
            raise ValueError("invalid or unbudgeted predictor")
        origin = Origin(frozenset(groups), frozenset([subject]), frozenset(ids))
        heads = frozenset([head[0].source, *a.readings[-1].lineage]) if head else frozenset()
        return cls(a, tuple(sorted(inputs)), origin, heads)


class Panel:
    """One law, ordered subjects, either fully masked or fully observed."""
    def __init__(self, law, cases, *, journal=None):
        self.law = law
        self.points = tuple(Point.read(law, c, journal) for c in cases)
        if not self.points:
            raise ValueError("empty panel")
        obs = tuple(p.assessment for p in self.points)
        self.subjects = tuple(a.subject for a in obs)
        if len(set(self.subjects)) != len(obs):
            raise ValueError("repeated subject")
        self.blind = obs[0].observed is None
        if any((a.observed is None) != self.blind for a in obs):
            raise ValueError("partially masked panel")
        self.origin = self.points[0].origin.merge(*(p.origin for p in self.points[1:]))
        self.key = digest([law.key, [(a.snapshot, a.scope, a.subject,
                           None if a.correlations is None else vars(a.correlations)) for a in obs]])
        rows = [{(k, u): x for k, u, x, *_ in p.inputs} for p in self.points]
        keys = set(rows[0]).intersection(*rows[1:])
        self.columns = MappingProxyType({k: tuple(row[k] for row in rows) for k in sorted(keys)})
        self.base = tuple(a.expected for a in obs)
        if not self.blind:
            self.ratio = tuple(1 + a.residual/a.expected for a in obs)
            self.limit = tuple(a.threshold/a.expected for a in obs)
            self.scale = tuple(max(1e-6, a.uncertainty/a.expected,
                                   law.tolerance/a.expected) for a in obs)
            self.collisions = tuple(isinstance(a, Collision) for a in obs)
            if not all(map(isfinite, self.ratio + self.scale + self.limit)):
                raise ValueError("nonfinite normalized geometry")

    @classmethod
    def capture(cls, law, cases):
        journal = CollisionJournal()
        return cls(law, cases, journal=journal), journal

    def predict(self, law):
        if law != self.law and (law.parent != self.law.key or law.head != self.law.head
                               or law.conditions != self.law.conditions
                               or law.domain != self.law.domain):
            raise ValueError("wrong law family or domain")
        try:
            values = [self.columns[k] for k in law.operator.arguments]
        except KeyError as e:
            raise ValueError("missing or ambiguous input") from e
        return np.array([law.operator.evaluate(row)[0] for row in zip(*values)])


@dataclass(frozen=True)
class Audit:
    fixed: int
    broken: int
    compatible: float
    before: float
    after: float

    @property
    def passed(self):
        changed = self.fixed + self.broken
        return (changed >= 8 and self.fixed > self.broken and self.fixed >= .65*changed
                and self.after <= .75*self.before and self.compatible >= .8)


def compare(panel, ratio):
    """Same original interval for both models, including over-precise proposals."""
    ratio = np.asarray(ratio)
    if panel.blind or ratio.shape != (len(panel.points),) or not np.isfinite(ratio).all():
        raise ValueError("need a complete, observed audit")
    errors = abs(np.asarray(panel.ratio)-ratio)
    new = errors <= panel.limit
    old = ~np.asarray(panel.collisions)
    return Audit(int(sum(new & ~old)), int(sum(old & ~new)), float(new.mean()),
                 float(np.mean(abs(np.asarray(panel.ratio)-1))), float(errors.mean()))
