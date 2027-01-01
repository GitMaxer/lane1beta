"""Numerical laws over immutable HKB facts. Units and tolerances use SI internally."""
from dataclasses import asdict, dataclass
from math import isfinite, prod, sqrt
from types import MappingProxyType
import numpy as np
from .core import _names, digest

# Exponents in kg, m, s, mol, K. A reading uses scale*x + offset,
# a standard uncertainty uses scale*u, never the offset.
UNITS = MappingProxyType({
    "1": ((0, 0, 0, 0, 0), 1., 0.),
    "mol": ((0, 0, 0, 1, 0), 1., 0.),
    "mmol": ((0, 0, 0, 1, 0), .001, 0.),
    "K": ((0, 0, 0, 0, 1), 1., 0.),
    "degC": ((0, 0, 0, 0, 1), 1., 273.15),
    "m": ((0, 1, 0, 0, 0), 1., 0.),
    "m3": ((0, 3, 0, 0, 0), 1., 0.),
    "L": ((0, 3, 0, 0, 0), .001, 0.),
    "Pa": ((1, -1, -2, 0, 0), 1., 0.),
    "kPa": ((1, -1, -2, 0, 0), 1000., 0.),
    "bar": ((1, -1, -2, 0, 0), 100000., 0.),
    "J/(mol K)": ((1, 2, -2, -1, -1), 1., 0.),
})


def _number(*values):
    if any(type(x) not in (int, float) or not isfinite(x) for x in values):
        raise ValueError("finite real values required")


def _dimension(unit):
    if unit not in UNITS or UNITS[unit][1:] != (1., 0.):
        raise ValueError("laws must declare canonical units")
    return UNITS[unit][0]


@dataclass(frozen=True)
class Product:
    """A fixed coefficient times powers of positive input quantities."""
    coefficient: float
    unit: str
    terms: tuple  # (role, canonical unit, integer power)

    def __post_init__(self):
        _number(self.coefficient)
        _dimension(self.unit)
        if (type(self.terms) is not tuple or not self.terms or
                any(type(t) is not tuple or len(t) != 3 for t in self.terms)):
            raise ValueError("invalid terms")
        for role, unit, power in self.terms:
            _names(role)
            _dimension(unit)
            if type(power) is not int or not 1 <= abs(power) <= 8:
                raise ValueError("invalid exponent")
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("repeated input")

    @property
    def arguments(self):
        return tuple((k, u) for k, u, _ in self.terms)

    @property
    def inputs(self):
        return tuple(t[0] for t in self.terms)

    @property
    def dimension(self):
        return tuple(d + sum(_dimension(unit)[j]*p for _, unit, p in self.terms)
                     for j, d in enumerate(_dimension(self.unit)))

    def evaluate(self, values):
        if len(values) != len(self.terms) or any(x <= 0 for x in values):
            raise ValueError("positive input required")
        try:
            y = self.coefficient * prod(x**p for x, (_, _, p) in zip(values, self.terms))
            jac = tuple(y*p/x for x, (_, _, p) in zip(values, self.terms))
        except (OverflowError, ZeroDivisionError) as err:
            raise ValueError("unstable operator") from err
        _number(y, *jac)
        return y, jac


@dataclass(frozen=True)
class Expansion:
    """Base product times a sparse dimensionless sum. Coefficients are frozen."""
    base: Product
    intercept: float
    components: tuple[Product, ...]

    def __post_init__(self):
        _number(self.intercept)
        if (type(self.base) is not Product or type(self.components) is not tuple
                or not self.components or any(type(c) is not Product or c.unit != "1"
                or any(c.dimension) for c in self.components)):
            raise ValueError("dimensionless product corrections required")
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("inconsistent units on shared inputs")

    @property
    def arguments(self):
        return tuple(dict.fromkeys(pair for op in (self.base, *self.components)
                                   for pair in op.arguments))

    @property
    def inputs(self):
        return tuple(k for k, unit in self.arguments)

    @property
    def dimension(self):
        return self.base.dimension

    def evaluate(self, values):
        if len(values) != len(self.inputs):
            raise ValueError("incorrect number of inputs")
        positions = dict(zip(self.inputs, range(len(values))))
        base, gradient = self.base.evaluate(values[:len(self.base.inputs)])
        ratio = self.intercept
        jac = [0.] * len(values)
        for part in self.components:
            ix = [positions[k] for k in part.inputs]
            term, derivative = part.evaluate([values[j] for j in ix])
            ratio += term
            for j, slope in zip(ix, derivative):
                jac[j] += base * slope
        for j, slope in enumerate(gradient):
            jac[j] += ratio * slope
        y = base * ratio
        _number(y, *jac)
        return y, tuple(jac)


@dataclass(frozen=True)
class NumericalLaw:
    name: str
    conditions: tuple  # categorical (role, entity)
    operator: Product | Expansion
    head: str
    unit: str
    tolerance: float  # absolute model allowance in the output unit
    coverage: float   # experimental uncertainty multiplier
    domain: tuple     # (input role, lower, upper) inclusive, in SI
    sources: tuple    # upstream provenance groups
    version: str
    parent: str = ""

    def __post_init__(self):
        if (not self.sources or any(type(a) is not tuple for a in
                                    (self.conditions, self.domain, self.sources))
                or any(type(x) is not tuple for x in self.conditions+self.domain)):
            raise ValueError("immutable conditions, bounds and provenance required")
        _names(self.name, self.head, self.version, *self.sources)
        _number(self.coverage, self.tolerance)
        if self.tolerance < 0 or self.coverage <= 0 or self.operator.dimension != _dimension(self.unit):
            raise ValueError("invalid tolerance or dimensionally inconsistent operator")
        names = (self.head,) + self.operator.inputs + tuple(k for k, v in self.conditions)
        if len(set(names)) != len(names) or len({r for r, _, _ in self.domain}) != len(self.domain):
            raise ValueError("reused role or circular law")
        for k, v in self.conditions:
            _names(k, v)
        for k, lo, hi in self.domain:
            _number(lo, hi)
            if k not in self.operator.inputs or lo > hi:
                raise ValueError("invalid applicability bounds")

    @property
    def key(self):
        return digest(asdict(self))


@dataclass(frozen=True)
class Measurement:
    fact: str
    value: float
    unit: str
    u: float  # standard uncertainty
    release: str
    lineage: tuple = ()

    def __post_init__(self):
        _number(self.value, self.u)
        if self.u < 0 or type(self.lineage) is not tuple:
            raise ValueError("invalid uncertainty or lineage")
        _names(self.fact, self.release, self.unit, *self.lineage)

    def si(self, expected):
        if self.unit not in UNITS or UNITS[self.unit][0] != _dimension(expected):
            raise ValueError("unrecognized or incompatible unit")
        _, scale, offset = UNITS[self.unit]
        pair = (scale*self.value + offset, scale*self.u)
        _number(*pair)
        return pair


@dataclass(frozen=True)
class Correlations:
    """Key the matrix by fact identity. An omitted cross-term is not assumed zero."""
    facts: tuple
    matrix: tuple

    def __post_init__(self):
        if (type(self.facts) is not tuple or not self.facts or len(set(self.facts)) != len(self.facts)
                or type(self.matrix) is not tuple or any(type(r) is not tuple for r in self.matrix)):
            raise ValueError("unique fact references and immutable matrix required")
        _names(*self.facts)
        for row in self.matrix:
            _number(*row)
        r = np.asarray(self.matrix, dtype=float)
        if (r.shape != (len(self.facts),)*2 or not np.array_equal(r, r.T)
                or not np.all(r.diagonal() == 1) or np.any(abs(r) > 1)
                or np.linalg.eigvalsh(r)[0] < -1e-12):
            raise ValueError("invalid correlation matrix")

    @classmethod
    def independent(cls, facts):
        facts = tuple(facts)
        return cls(facts, tuple(tuple(row) for row in np.eye(len(facts)).tolist()))

    def propagate(self, facts, u, jac):
        if len(set(facts)) != len(facts) or not len(facts) == len(u) == len(jac):
            raise ValueError("incorrect uncertainty budget")
        _number(*u, *jac)
        if min(u) < 0:
            raise ValueError("negative uncertainty")
        pos = [self.facts.index(k) for k in facts]
        r = np.array(self.matrix)[np.ix_(pos, pos)]
        terms = np.asarray(u, float)*jac
        variance = float(terms @ r @ terms)
        _number(variance)
        if variance < -1e-12*float(terms @ terms):
            raise ValueError("negative propagated variance")
        return sqrt(max(0., variance))


@dataclass(frozen=True)
class Assessment:
    law: NumericalLaw
    snapshot: str
    scope: str
    subject: str
    status: str
    evidence: tuple
    sources: tuple
    readings: tuple
    correlations: Correlations | None
    expected: float | None = None
    observed: float | None = None
    residual: float | None = None
    uncertainty: float | None = None
    threshold: float | None = None
    sensitivities: tuple = ()

    @property
    def key(self):
        return digest(asdict(self))


@dataclass(frozen=True)
class Collision(Assessment):
    """Signed residual, original measurements and a complete uncertainty budget."""
    hypotheses: tuple = ("instrument_or_unit", "incomplete", "outside",
                         "latent_variable", "law_defect")


class MeasurementMap:
    """A read-only numeric layer. Every number is bound to an existing observation."""
    def __init__(self, world, readings, laws):
        readings, laws = tuple(readings), tuple(laws)
        numeric = {m.fact: m for m in readings}
        if len(numeric) != len(readings) or not numeric.keys() <= world.records.keys():
            raise ValueError("ambiguous or unbound measurement")
        if len({(law.name, law.version) for law in laws}) != len(laws):
            raise ValueError("duplicate law version")
        inverse = {}
        for law in laws:
            roles = (law.head,) + law.operator.inputs + tuple(k for k, v in law.conditions)
            if any(k not in world.schema or not world.schema[k].functional for k in roles):
                raise ValueError("expected functional relations")
            if len({world.schema[k].domain for k in roles}) != 1 or any(
                    world.entities.get(v) != world.schema[k].target for k, v in law.conditions):
                raise ValueError("incompatible map types")
            for role in roles:
                inverse.setdefault(role, []).append(law)
        self.world = world
        self.readings = MappingProxyType(numeric)
        self.laws = MappingProxyType({law.key: law for law in laws})
        self.index = MappingProxyType({k: tuple(v) for k, v in inverse.items()})
        self.version = digest([world.version, [asdict(numeric[k]) for k in sorted(numeric)]])

    def related(self, fact, correlations=None):
        """Observation → all laws using it as premise, guard or predicted relation."""
        f = self.world.records[fact]
        return tuple(self.evaluate(l, f.scope, f.subject, correlations)
                     for l in self.index.get(f.role, ()))

    def evaluate(self, law, scope, subject, correlations=None):
        if (law.key not in self.laws or
                self.world.entities.get(subject) != self.world.schema[law.head].domain):
            raise ValueError("unregistered law or invalid subject")
        refs, readings, groups = [], [], set(law.sources)

        def finish(status, *numbers):
            cls = Collision if status == "collision" else Assessment
            return cls(law, self.version, scope, subject, status, tuple(refs), tuple(sorted(groups)),
                       tuple(readings), correlations, *numbers)

        def lookup(role):
            fs = self.world.lookup(scope, subject, role)
            refs.extend(f.key for f in fs)
            groups.update(f.source for f in fs)
            return fs

        for role, entity in law.conditions:
            fs = lookup(role)
            if len(fs) != 1:
                return finish("map_conflict" if fs else "unknown_condition")
            if fs[0].obj != entity:
                return finish("inactive")
        values, uncertainties = [], []
        terms = law.operator.arguments + ((law.head, law.unit),)
        for role, unit in terms:
            fs = lookup(role)
            if len(fs) > 1:
                return finish("map_conflict")
            if not fs and role == law.head:
                break
            if not fs or fs[0].key not in self.readings:
                return finish("missing_input")
            m = self.readings[fs[0].key]
            readings.append(m)
            groups.update(m.lineage)
            try:
                x, u = m.si(unit)
            except ValueError:
                return finish("unit_error")
            values.append(x)
            uncertainties.append(u)
        inputs = law.operator.inputs
        xs = values[:len(inputs)]
        if any(x <= 0 for x in xs) or any(not lo <= xs[inputs.index(k)] <= hi
                                         for k, lo, hi in law.domain):
            return finish("outside")
        y, jac = law.operator.evaluate(xs)
        if len(values) == len(inputs):
            return finish("inferred", y)
        observed = values[-1]
        delta = observed-y
        _number(delta)
        ids = tuple(m.fact for m in readings)
        if correlations is None or not set(ids) <= set(correlations.facts):
            return finish("unknown_dependence", y, observed, delta)
        gradient = tuple(-d for d in jac)+(1.,)
        u = correlations.propagate(ids, uncertainties, gradient)
        limit = law.tolerance + law.coverage*u
        _number(limit)
        return finish("collision" if abs(delta) > limit else "compatible",
                      y, observed, delta, u, limit, gradient)
