"""Competing explanations of residuals with frozen, source-separated evaluation."""
from dataclasses import dataclass, asdict, replace
from math import isfinite
import json
import numpy as np
from hkb.core import digest, _names
from hkb.panels import Origin
from hkb.witness import Source, Unresolved
from .topology import displacement


@dataclass(frozen=True)
class Case:
    key: str
    trace: tuple
    load: float
    mode: int

    def __post_init__(self):
        _names(self.key)
        if not isfinite(self.load) or self.mode not in (0, 1) or type(self.trace) is not tuple:
            raise ValueError("invalid input")
        displacement(self.trace, "raw")


def _intervention(r):
    return digest([r.trace, float(r.load), int(r.mode)])


@dataclass(frozen=True)
class Block:
    source: Source
    cases: tuple
    outputs: tuple

    @property
    def origin(self):
        if (len(self.cases) < 8 or len(self.outputs) != len(self.cases) or
                not all(map(isfinite, self.outputs))):
            raise ValueError("complete block required")
        keys = frozenset(r.key for r in self.cases)
        interventions = frozenset(_intervention(r) for r in self.cases)
        if len(keys) != len(self.cases) or len(interventions) != len(keys):
            raise ValueError("repeated intervention")
        return Origin(self.source.groups, keys, interventions)


@dataclass(frozen=True)
class Model:
    route: str
    period: float
    step: float
    correction: str = "none"
    coefficient: float = 0.

    def parts(self, case):
        d = displacement(case.trace, self.route, self.period, self.step)
        if self.correction == "none":
            return d, 0.
        if self.correction == "variable":
            return d, case.load
        if self.correction == "regime":
            return d, float(case.mode)
        if self.correction == "curvature":
            return d, d*abs(d)/self.period
        raise ValueError("unknown correction")

    def predict(self, case):
        base, feature = self.parts(case)
        return base + self.coefficient*feature


def _forecast(model, cases):
    for case in cases:
        try:
            yield model.predict(case)
        except Unresolved:
            yield None


@dataclass(frozen=True)
class Forecast:
    model: Model
    subjects: str
    predictions: tuple

    def errors(self, block):
        if self.subjects != _pin(block.cases):
            raise ValueError("reordered or replaced cases")
        return tuple(abs(y-p) if p is not None else float("inf")
                     for y, p in zip(block.outputs, self.predictions, strict=True))


def _pin(cases):
    return digest([asdict(c) for c in cases])


def forecast(model, cases):
    """No observed outputs available to the predictor."""
    return Forecast(model, _pin(cases), tuple(_forecast(model, cases)))


@dataclass(frozen=True)
class Study:
    model: Model
    topology: str
    origin: Origin
    opening: str
    tolerance: float
    alternatives: tuple
    checks: tuple = ()
    probe: str = ""

    @property
    def admitted(self):
        return len(self.checks) == 2 and all(ok for _, ok in self.checks)

    def verify(self, block):
        if len(self.checks) >= 2:
            raise ValueError("already frozen")
        new = self.origin.separate(block.origin)
        before = forecast(self.model, block.cases)
        passed = max(before.errors(block)) <= self.tolerance
        return replace(self, origin=new,
                       checks=(*self.checks, (digest(asdict(block)), passed)))

    def issue(self, cases, withdrawn=()):
        if not self.admitted or self.origin.groups.intersection(withdrawn):
            raise Unresolved("unsupported transfer")
        return forecast(self.model, cases)

    def record(self, builder, domain):
        """Attach a versioned hypothesis or verified conditional model, never a fact."""
        return builder._bind("conditional" if self.admitted else "hypothesis",
                             [("domain", domain)], self.descriptor(), self.origin.groups)

    def descriptor(self):
        return [asdict(self.model), self.topology, self.opening, self.tolerance,
                self.checks, self.alternatives, self.probe]

    def credit(self, opening, hidden, predictions):
        if digest(asdict(opening)) != self.opening:
            raise ValueError("different opening")
        self.origin.separate(hidden.origin)
        if predictions != forecast(self.model, hidden.cases):
            raise ValueError("predictions do not match frozen candidate")
        tol = self.tolerance
        eligible = self.admitted and max(predictions.errors(hidden)) <= tol
        result = dict(total=0, geometry=0, law=0, both=0, union=0)
        for case, truth in zip(opening.cases, opening.outputs, strict=True):
            raw = displacement(case.trace, "raw")
            if abs(raw-truth) <= tol:
                continue
            result["total"] += 1
            if not eligible or abs(self.model.predict(case)-truth) > tol:
                continue
            # Ablations keep every other coefficient and input fixed.
            no_chart = replace(self.model, route="raw").predict(case)
            no_law = replace(self.model, correction="none").predict(case)
            geometry = abs(no_chart-truth) > tol
            law = abs(no_law-truth) > tol
            result["geometry"] += int(geometry)
            result["law"] += int(law)
            result["both"] += int(geometry and law)
            result["union"] += int(geometry or law)
        return result


def investigate(topology, opening, *, tolerance):
    """A finite, declared library. Selection has no access to the two audits or test."""
    origin = topology.origin.separate(opening.origin)
    if topology.geometry != "circle" or not isfinite(tolerance) or tolerance <= 0:
        raise Unresolved("need one supported periodic coordinate and a tolerance")
    period, = topology.periods
    choices = []
    for route in ("raw", "phase", "lift"):
        for feature in ("none", "variable", "regime", "curvature"):
            model = Model(route, period, topology.step, feature)
            try:
                base, x = np.asarray([model.parts(r) for r in opening.cases]).T
            except Unresolved:
                continue
            if feature != "none":
                if x@x <= 1e-12:
                    continue
                beta = float(x@(opening.outputs-base)/(x@x))
                model = replace(model, coefficient=beta)
            err = forecast(model, opening.cases).errors(opening)
            # Prefer the simplest explanation within measurement resolution.
            choices.append(((sum(e > tolerance for e in err), int(feature != "none"),
                             ("raw", "phase", "lift").index(route), max(err)), model))
    best = min(choices, key=lambda pair: pair[0])[1]
    return Study(best, topology.key, origin, digest(asdict(opening)), tolerance,
                 tuple((m.route, m.correction, score[0]) for score, m in choices))


@dataclass(frozen=True)
class Probe:
    study: Study
    source: Source
    case: Case
    predicted: float
    contrast: float

    def restrict(self, observed):
        """Freeze before requesting one response. A miss can only suspend."""
        if not isfinite(observed):
            raise ValueError("invalid probe")
        if abs(observed-self.predicted) > self.study.tolerance:
            raise Unresolved("new regime or incompatible reading")
        witness = Origin(self.source.groups, frozenset([self.case.key]),
                         frozenset([_intervention(self.case)]))
        return replace(self.study, origin=self.study.origin.separate(witness),
                       probe=digest([self.source.name, asdict(self.case), observed]))


def challenge(study, menu, source, *, random_seed=None):
    if not study.admitted or study.probe or study.origin.groups.intersection(source.groups):
        raise Unresolved("unqualified challenge")
    choices = []
    m = study.model
    rival = (replace(m, correction="none") if m.correction != "none"
             else replace(m, route="raw"))
    for case in menu:
        if case.key in study.origin.subjects or _intervention(case) in study.origin.facts:
            raise ValueError("repeated challenge")
        try:
            value = m.predict(case)
            choices.append(Probe(study, source, case, value, abs(value-rival.predict(case))))
        except Unresolved:
            continue
    if not choices:
        raise Unresolved("no applicable challenge")
    if random_seed is not None:
        return choices[int(np.random.default_rng(random_seed).integers(len(choices)))]
    return max(choices, key=lambda p: p.contrast)


@dataclass(frozen=True)
class Inference:
    snapshot: str
    domain: str
    law: str | None
    status: str
    value: float | None = None
    tolerance: float | None = None


def interpret(graph, domain, case, state):
    """Select a conditional operator by query domain; never resolve conflict by order."""
    keys = [k for _, k in graph.incident(domain, "domain") if graph.rows[k].kind == "conditional"]
    if len(keys) != 1:
        return Inference(graph.version, domain, None, "ambiguous" if keys else "missing")
    key, = keys
    payload = json.loads(graph.rows[key].payload)
    model = Model(**payload[0])
    roles = {"object", "relation"}
    if model.route == "lift" or model.correction != "none":
        roles.add("context")
    if len(roles) > state.budget or not roles.issubset(dict(state.gains)):
        return Inference(graph.version, domain, key, "unavailable_role")
    try:
        value = model.predict(case)
    except Unresolved:
        return Inference(graph.version, domain, key, "missing_history")
    return Inference(graph.version, domain, key, "prediction", value, payload[3])
