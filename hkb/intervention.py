"""Paired interventions. The environment sees requests, never the hypotheses."""
from dataclasses import dataclass
import numpy as np
from .core import digest
from .grounding import Anchor, Study
from .measurement import NumericalLaw
from .panels import Origin

PAIRS = 8
MARGIN = .04


@dataclass(frozen=True)
class Request:
    study: str
    witness: int
    kind: str
    role: str
    unit: str
    levels: tuple
    signs: tuple  # +1: low then high, -1: reversed

    @property
    def key(self):
        return digest(vars(self))

    def subjects(self, chain):
        return tuple(f"{self.key}.{chain}.{i}" for i in range(2*PAIRS))

    def assignments(self):
        return np.array([self.levels[::s] for s in self.signs]).ravel()


@dataclass(frozen=True)
class Check:
    request: Request
    primary: str
    reference: str
    state: str
    delta: tuple
    reference_delta: tuple
    bound: float
    reference_bound: float
    fit_error: float | None


def _design(study, request, first, second):
    """Check assignments in SI, including the other knobs and nominal inputs."""
    keys = set(study.premises) | {(a.role, a.unit) for a in study.anchors}
    for joint, chain in ((first, "work"), (second, "ref")):
        if (joint.laws != study.coordinate.laws or joint.target.blind
                or joint.target.subjects != request.subjects(chain)):
            raise ValueError("answer does not match request, order or law versions")
        if not keys <= joint.target.columns.keys():
            raise ValueError("missing controlled input")
        for point in joint.target.points:
            if any(u != 0 for k, unit, *_, u in point.inputs if (k, unit) in keys):
                raise ValueError("this protocol requires exact settings")
    for key in keys:
        x = np.asarray(first.target.columns[key])
        if not np.allclose(x, second.target.columns[key], rtol=1e-10, atol=0):
            raise ValueError("unmatched reference settings")
        if key == (request.role, request.unit):
            if not np.allclose(x, request.assignments(), rtol=1e-10, atol=0):
                raise ValueError("intervention not delivered")
        elif not np.allclose(x[::2], x[1::2], rtol=1e-10, atol=0):
            raise ValueError("off-target intervention")
    for a in study.anchors:
        if not np.allclose(first.target.columns[a.nominal, a.unit], a.scale,
                           rtol=1e-10, atol=0):
            raise ValueError("changed nominal")


def _differences(values, request):
    return (values[1::2] - values[::2])*np.asarray(request.signs)[:, None]


def _bound(diff, floor):
    # Simultaneously cap coherent offsets and effects cancelling across pairs.
    mean = np.abs(diff.mean(axis=0))
    se = np.maximum(diff.std(axis=0, ddof=1)/np.sqrt(PAIRS), floor)
    return float(max(np.max(mean + 3*se), np.max(np.sqrt(np.mean(diff**2, axis=0)))))


def _effect(joint, request, expected, gains):
    panels = (joint.target, *joint.aux)
    levels = np.array([p.ratio for p in panels]).T - 1
    scales = np.array([p.scale for p in panels])
    floor = np.linalg.norm(scales, axis=1)/PAIRS
    diff = _differences(levels, request)
    delta = diff.mean(axis=0)
    quiet = _bound(diff, floor)
    fit = None
    if expected is not None:
        residual = levels-expected
        fit = max(_bound(_differences(residual, request), floor),
                  float(np.max(np.sqrt(np.mean(residual**2, axis=0)))))
    # An electronics-only shift should reproduce the shared pattern, including
    # at least two channels. Projection alone can hide a one-channel failure.
    direction = np.asarray(gains)
    amplitude = float(delta @ direction / (direction @ direction))
    aligned = (np.count_nonzero(abs(delta) > 2*MARGIN) >= 2 and
               _bound(diff-amplitude*direction, floor) <= MARGIN)
    return tuple(delta.tolist()), quiet, fit, aligned


def _check(study, request, primary, reference):
    _design(study, request, primary, reference)
    expected = None
    anchor = None
    informative = True
    if request.kind == "do":
        anchor = next(a for a in study.anchors if a.role == request.role)
        expected = study.responses(anchor.project(request.assignments()))
        signal = abs(expected[1]-expected[0])
        informative = signal[0] > 2*MARGIN and np.count_nonzero(signal[1:] > 2*MARGIN) >= 2
    d, q, f, shared = _effect(primary, request, expected, study.gains)
    dr, qr, fr, _ = _effect(reference, request, expected, study.gains)
    fit = None if f is None else max(f, fr)
    state = "unresolved"
    if any(p.linked or p.settings_linked for p in (primary, reference)):
        state = "dependent"
    elif not informative and anchor in study.contenders:
        state = "underpowered"
    elif max(q, qr) <= MARGIN:
        state = "quiet"
    elif request.kind != "sham" and shared and qr <= MARGIN:
        state = "instrument"
    elif (informative and fit is not None and fit <= MARGIN
          and min(abs(d[0]), abs(dr[0])) > MARGIN):
        state = "response"
    return Check(request, primary.key, reference.key, state, d, dr, q, qr, fit)


@dataclass(frozen=True)
class Plan:
    study: Study
    selected: tuple
    seed: int

    def requests(self, witness):
        if witness not in (0, 1, 2):
            raise ValueError("unknown witness")
        knobs = {a.role: a for a in self.study.anchors}
        for kind, role in (("sham", ""), ("meter", ""), *(("do", r) for r in self.selected)):
            # Use a separate deterministic permutation per request, so that
            # two policies selecting the same intervention receive paired data.
            tag = digest([self.seed, witness, kind, role])
            rng = np.random.default_rng(int(tag[:16], 16))
            signs = tuple(rng.permutation([1, -1]*(PAIRS//2)).tolist())
            unit, levels = "", (-1., 1.)
            if kind == "do":
                axis = knobs[role]
                unit = axis.unit
                low, high = axis.bounds
                pad = (high-low)*(.12, .02, .07)[witness]
                levels = (low+pad, high-pad)
            yield Request(self.study.key, witness, kind, role, unit, levels, signs)

    def _collect(self, witnesses, read, origin):
        checks = []
        for witness in witnesses:
            for request in self.requests(witness):
                primary, reference = read(request)
                origin = origin.separate(primary.origin).separate(reference.origin)
                checks.append(_check(self.study, request, primary, reference))
        return tuple(checks), origin

    def audit(self, read):
        checks, origin = self._collect((0, 1), read, self.study.coordinate.origin)
        return _decision(self, checks, origin)

    def confirm(self, read, isolated_read):
        """Withhold positive releases until a third witness has challenged them."""
        candidate = self.audit(read)
        return candidate.recheck(isolated_read) if candidate.revision else candidate


def plan(study, budget, *, seed, policy="active"):
    """Reserve sham and instrument controls in addition to the knob budget."""
    if type(budget) is not int or not 0 <= budget <= len(study.anchors):
        raise ValueError("invalid number of interventions")
    roles = [a.role for a in study.anchors]
    if policy == "random":
        roles.sort()
        # Do not replay a simulator's first permutation of the same role list.
        stream = np.random.SeedSequence(seed, spawn_key=(1,))
        np.random.default_rng(stream).shuffle(roles)
    elif policy != "active":
        raise ValueError("invalid policy")
    return Plan(study, tuple(roles[:budget]), seed)


def _diagnose(plan, checks):
    contenders = {a.role for a in plan.study.contenders}
    if not contenders or not contenders <= set(plan.selected):
        return "incomplete", None
    states = {}
    for c in checks:
        if c.state == "dependent":
            return "dependent", None
        states.setdefault((c.request.kind, c.request.role), set()).add(c.state)
    if any(len(s) != 1 or s & {"unresolved", "underpowered"} for s in states.values()):
        return "inconclusive", None
    if states["sham", ""] != {"quiet"}:
        return "inconclusive", None
    hits = {r for (kind, r), s in states.items() if s == {"response"}}
    if {"instrument"} in states.values():
        return ("mixed" if hits else "instrument"), None
    if not hits:
        return "correlation_only", None
    if len(hits) != 1 or not hits <= contenders:
        return "ambiguous", None
    return "conditional", next(a for a in plan.study.anchors if a.role in hits)


@dataclass(frozen=True)
class Interpretation:
    plan: Plan
    checks: tuple
    origin: Origin
    key: str
    status: str
    anchor: Anchor | None
    revision: NumericalLaw | None
    previous: str = ""

    def recheck(self, read):
        """One further, independent challenge. Can veto but never rescue."""
        if self.revision is None or self.previous:
            raise ValueError("need a first conditional decision")
        new, origin = self.plan._collect((2,), read, self.origin)
        return _decision(self.plan, self.checks + new, origin, self.key)

    def predict(self, panel):
        """Use the setting alone, with pointwise fallback outside support."""
        base = self.plan.study.coordinate.laws[0]
        if not panel.blind or panel.law != base:
            raise ValueError("need the original law and physically absent target")
        self.origin.separate(panel.origin)
        result = np.array(panel.base)
        law = self.revision
        if law is None:
            return result
        for i, point in enumerate(panel.points):
            values = {(k, unit): v for k, unit, v, _, _, u in point.inputs if u == 0}
            if not set(law.operator.arguments) <= values.keys():
                continue
            row = {k: values[k, unit] for k, unit in law.operator.arguments}
            if all(low <= row[k] <= high for k, low, high in law.domain):
                result[i] = law.operator.evaluate(tuple(row.values()))[0]
        return result

    def estimate(self, panel):
        """Read a missing setting in SI from auxiliary heads, never write facts."""
        if self.revision is None or panel.linked or panel.settings_linked:
            raise ValueError("need a conditional interpretation and independent heads")
        self.origin.separate(panel.origin)
        a = self.anchor
        if a.role in panel.observed_roles:
            raise ValueError("expected an absent setting")
        z = self.plan.study.coordinate.project(panel)
        x = a.invert(z)
        lo, hi = self.revision.domain[-1][1:]
        supported = (lo <= x) & (x <= hi)
        for k, low, high in self.plan.study.support:
            unit = dict(panel.laws[0].operator.arguments)[k]
            values = np.asarray(panel.target.columns[k, unit])
            supported &= (low <= values) & (values <= high)
        return np.where(supported, x, np.nan)


def _decision(plan, checks, origin, previous=""):
    state, anchor = _diagnose(plan, checks)
    if previous and state != "conditional":
        state = "revoked"
    key = digest([plan.study.key, previous, state,
                  [(c.request.key, c.primary, c.reference, c.state) for c in checks]])
    revision = None
    if anchor is not None:
        levels = [v for c in checks if c.request.role == anchor.role for v in c.request.levels]
        revision = plan.study._revision(anchor, (min(levels), max(levels)), key, origin)
    return Interpretation(plan, checks, origin, key, state, anchor, revision, previous)
