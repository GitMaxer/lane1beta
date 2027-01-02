"""Inquiry, role rebinding and reversible inheritance of entire feedback systems."""
from dataclasses import dataclass
from itertools import permutations
import numpy as np
from .constitutive import FIT, LINEAR, bind, informative, invent, reverse
from .experimental import Gap, Query, accept, setting
from .feedback import Edition, Feedback, Hypothesis, inputs, orient
from .witness import Unresolved

OPENING = ((-.87, -.31), (-.34, .82), (.44, -.69), (.89, .54), (.16, .37), (-.53, -.68))


def clamp(setup, j, point):
    return setting(64, 64, *((setup.switches[k], value) for k, value in zip(inputs(j), point)))


def rebind(network, roles):
    """roles[new] = old. A reversal also transposes every exponent pair."""
    if sorted(roles) != [0, 1, 2]:
        raise ValueError("one-to-one role assignment required")
    result = []
    for j, old in enumerate(roles):
        order = tuple(roles[k] for k in inputs(j))
        terms = network.operators[old].terms
        result.append(terms if order == inputs(old) else reverse(terms))
    return tuple(result)


def candidates(donors, policy, readings):
    shapes = [{terms: None for terms in LINEAR} for _ in range(3)]
    if policy in ("linear", "scratch"):
        return shapes
    if policy not in ("whole", "modules"):
        raise ValueError("unknown theory search")
    for donor in donors:
        key = donor.key
        for perm in permutations(range(3)):
            forms = rebind(donor.model.network, perm)
            if policy == "whole":
                try:
                    if not all(bind(OPENING, y, terms) for y, terms in zip(readings, forms)):
                        continue
                except Gap:
                    continue
                return [{t: key} for t in forms]
            for catalog, terms in zip(shapes, forms):
                catalog.setdefault(terms, key)
    return shapes


@dataclass(frozen=True)
class Trial:
    node: int
    purpose: str
    point: tuple
    prediction: float | None
    observation: float
    survived: bool


@dataclass(frozen=True)
class Project:
    reason: str
    request: str | None
    history: tuple
    resolved: tuple
    model: Hypothesis | None
    inventions: tuple


class _Task:
    def __init__(self, j, y, forms, menu):
        self.j, self.y, self.forms = j, list(y), forms
        self.points = list(OPENING)
        self.menu = list(menu)
        self.fit = self.found = self.donor = None
        self.confirmed = 0

    def propose(self, linear):
        if self.fit is not None:
            return
        fits = []
        for terms, parent in self.forms.items():
            try:
                model = bind(self.points, self.y, terms)
            except Gap:
                continue
            if model is not None:
                fits.append((model, parent))
        if fits:
            self.fit, self.donor = min(fits, key=lambda item: len(item[0].terms))
        elif linear:
            raise Gap("nonlinear_residual", "grow_language")
        elif len(self.y) >= 16:
            self.fit = invent(self.points, self.y)
            self.found = self.fit.terms

    def priority(self):
        # First resolve cheap validations. Otherwise finish a nearly identified
        # component before spending the remaining budget on the next one.
        return (int(self.fit is not None), self.confirmed, len(self.y), -self.j)

    def choose(self, rng):
        if not self.menu:
            raise Gap("no_distinguishing_setting", "expand_menu")
        if rng is not None:
            index = int(rng.integers(len(self.menu)))
        else:
            gain = informative(self.points, self.menu)
            if self.fit is not None:
                gain /= max(float(gain.max()), 1e-10)
                gain += abs(self.fit.values(self.menu))
            index = int(np.argmax(gain.round(8)))
        return self.menu.pop(index)

    def add(self, point, prediction, measured):
        self.points.append(point)
        self.y.append(measured)
        matched = prediction is not None and abs(prediction-measured) <= FIT
        if matched:
            self.confirmed += 1
        elif prediction is not None:
            self.forms.pop(self.fit.terms, None)
            self.fit = self.found = self.donor = None
            self.confirmed = 0
        return Trial(self.j, "challenge" if prediction is not None else "identify",
                     point, prediction, measured, matched)


def investigate(calibration, menu, measure, *, budget=48, donors=(), policy="modules", rng=None,
                repair=False):
    """The learner has only a reset survey, a finite menu and an intervention callback."""
    menu = tuple(menu)
    if (type(repair) is not bool or type(budget) is not int or budget < 0 or len(set(menu)) != len(menu)
            or set(menu).intersection(OPENING) or np.shape(menu) != (len(menu), 2)
            or not np.isfinite(menu).all() or np.max(np.abs(menu)) > 1):
        raise ValueError("invalid bounded research menu or budget")
    setup, origin = calibration.setup, calibration.origin
    history, tasks, parents = [], [], []
    for donor in donors:
        if not donor.passed or donor.model.setup.mode == setup.mode:
            raise ValueError("need a distinct admitted environment")
        # A family may share ancestors. Compare each donor to this experiment,
        # then merge all related historical evidence without counting votes.
        calibration.origin.separate(donor.origin)
        origin = origin.merge(donor.origin)
        parents.append(donor.key)

    def result(state, request=None, model=None):
        return Project(state, request, tuple(history),
                       tuple(t.j for t in tasks if t.confirmed >= 2), model,
                       tuple(t.j for t in tasks if t.found is not None))

    def observe(rows, purpose):
        nonlocal origin
        query = Query(purpose, rows)
        batch = measure(query)
        origin = accept(batch, setup, query, origin)
        estimates = decoder.decode(batch)
        z = estimates.mean(axis=0)
        for v, (_, _, fix) in zip(z, rows):
            if any(abs(v[setup.switches.index(k)]-target) > .002 for k, target in fix):
                raise Gap("clamp_failed", "independent_actuator")
        return z

    try:
        decoder = orient(calibration)
        rows = tuple(clamp(setup, j, p) for j in range(3) for p in OPENING)
        raw = observe(rows, "isolate").reshape(3, len(OPENING), 3)
        data = [raw[j, :, j] for j in range(3)]
        shapes = candidates(donors, policy, data)
        tasks = [_Task(j, y, catalog, menu) for j, (y, catalog) in enumerate(zip(data, shapes))]
        while True:
            pending = [t for t in tasks if t.confirmed < 2]
            if not pending:
                break
            for t in pending:
                try:
                    t.propose(policy == "linear")
                except Gap as gap:
                    # A near-degenerate fit may become identifiable with more
                    # excitation. Never deploy it pending additional evidence.
                    if (not repair or len(t.y) >= 24 or str(gap) not in
                            ("unresolved_terms", "uncertified_feedback", "unsafe_denominator")):
                        raise
            if len(history) >= budget:
                raise Gap("budget_exhausted", "challenge" if all(t.fit for t in pending)
                          else "independent_clamp")
            chosen = (max(pending, key=_Task.priority) if rng is None
                      else pending[int(rng.integers(len(pending)))])
            point = chosen.choose(rng)
            prediction = None if chosen.fit is None else float(chosen.fit.predict(*point))
            z = observe((clamp(setup, chosen.j, point),), "challenge" if prediction is not None
                        else "identify")
            history.append(chosen.add(point, prediction, float(z[0, chosen.j])))
        model = Hypothesis(decoder, Feedback(tuple(t.fit for t in tasks)), origin,
                           tuple(parents), tuple(t.donor for t in tasks))
        return result("ready", model=model)
    except Gap as gap:
        return result(str(gap), gap.request)


class TheoryHabitat:
    """Immutable editions, composition across donors, explicit splits and retirement."""
    def __init__(self):
        self._editions = {}
        self._withdrawn = set()

    def require_sources(self, groups):
        if self._withdrawn.intersection(groups):
            raise Unresolved("withdrawn_evidence")

    def active(self, key):
        edition = self._editions[key]
        self.require_sources(edition.origin.groups)
        return edition

    def research(self, *args, parents=(), **kw):
        if len(set(parents)) != len(parents):
            raise ValueError("duplicate donor")
        return investigate(*args, donors=tuple(self.active(k) for k in parents), **kw)

    def register(self, edition):
        if not isinstance(edition, Edition) or not edition.passed:
            raise Unresolved("failed_replication")
        self.require_sources(edition.origin.groups)
        for parent in edition.model.parents:
            if not self.active(parent).origin.groups <= edition.origin.groups:
                raise ValueError("missing parent evidence")
        if self._editions.setdefault(edition.key, edition) != edition:
            raise ValueError("conflicting edition")
        return edition.key

    def withdraw(self, source):
        self._withdrawn.add(source)
        return tuple(k for k, e in self._editions.items() if source in e.origin.groups)

    def forecast(self, key, rows, **kwargs):
        edition = self.active(key)
        model = edition.model
        if model.setup.subjects(rows) & edition.origin.subjects:
            raise ValueError("a forecast must concern fresh settings")
        return model.network.simulate(model.setup, rows, **kwargs)
