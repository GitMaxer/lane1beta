"""Choose only relevant dimensions, with no writes to the fact store."""
from collections import OrderedDict
from dataclasses import dataclass, asdict
from math import acos, acosh, dist, hypot, isfinite, remainder, sqrt
from threading import RLock
import json

from hkb.core import digest, _names
from hkb.coordinates import Axis
from hkb.witness import Unresolved


def distance(axis, left, right):
    x, y = axis.values(left), axis.values(right)
    if axis.period:
        return hypot(*(remainder(i-j, p) for i, j, p in zip(x, y, axis.period)))
    if axis.geometry == "ball":
        return acosh(1 + 2*dist(x, y)**2 / ((1-hypot(*x)**2)*(1-hypot(*y)**2)))
    if axis.geometry == "sphere":
        a, b = hypot(*x), hypot(*y)
        return acos(min(1., max(-1., sum((i/a)*(j/b) for i, j in zip(x, y)))))
    return dist(x, y)


@dataclass(frozen=True)
class Term:
    axis: Axis
    weight: float = 1.
    required: bool = False

    def __post_init__(self):
        if not isfinite(self.weight) or self.weight <= 0 or type(self.required) is not bool:
            raise ValueError("positive finite demand required")


@dataclass(frozen=True)
class Question:
    goal: str
    context: str
    terms: tuple
    minimum: float = 1.

    def __post_init__(self):
        _names(self.goal, self.context)
        if (type(self.terms) is not tuple or not self.terms or not 0 < self.minimum <= 1
                or len({t.axis.name for t in self.terms}) != len(self.terms)
                or not isfinite(sum(t.weight for t in self.terms))):
            raise ValueError("invalid question or ambiguous version")


@dataclass(frozen=True)
class State:
    """A read budget and access to roles. Missing roles cannot be forced awake."""
    budget: int
    gains: tuple = (("object", 1.), ("relation", 1.), ("context", 1.))
    receipt: str = "local"

    def __post_init__(self):
        if type(self.budget) is not int or self.budget < 0 or type(self.gains) is not tuple:
            raise ValueError("invalid budget")
        if (len(dict(self.gains)) != len(self.gains) or any(
                k not in ("object", "relation", "context") or not 0 < g <= 1 for k, g in self.gains)):
            raise ValueError("invalid role gains")


@dataclass(frozen=True)
class Candidate:
    target: str
    score: float
    coverage: float
    evidence: tuple
    contributions: tuple


@dataclass(frozen=True)
class Proposal:
    snapshot: str
    request: str
    status: str
    ranked: tuple
    omitted: tuple

    @property
    def best(self):
        return self.ranked[0].target if self.status == "proposal" else None


class LocalCache:
    """Share decoded coordinates by content. Never cache an answer or role activation."""
    def __init__(self, capacity=4096):
        if type(capacity) is not int or capacity < 0:
            raise ValueError("invalid cache size")
        self.capacity = capacity
        self.entries = OrderedDict()
        self.lock = RLock()
        self.hits = self.misses = 0

    def read(self, graph, key):
        # Even cached records have to pass visibility on this particular snapshot.
        if not graph.active(key):
            raise KeyError(key)
        with self.lock:
            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)
                return self.entries[key]
            self.misses += 1
            desc, values = json.loads(graph.rows[key].payload)
            desc["period"] = tuple(desc["period"])
            axis = Axis(**desc)
            item = axis, axis.values(values)
            if self.capacity:
                self.entries[key] = item
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
            return item


class Interpreter:
    def __init__(self, cache=None):
        self.cache = cache if cache is not None else LocalCache()

    def _point(self, graph, key, chosen):
        point = {}
        for _, uid in graph.incident(key, "at"):
            if graph.rows[uid].kind != "coordinate":
                continue
            axis, value = self.cache.read(graph, uid)
            if axis in chosen:
                prior, evidence = point.get(axis, (value, ()))
                # Disagreement in one version fails closed even with a majority.
                point[axis] = (value if prior == value else None, (*evidence, uid))
        return point

    def rank(self, graph, question, state, origin, candidates, *, bridge=None):
        """An optional audited UMK map projects the origin only, in local memory."""
        candidates = tuple(candidates)
        if len(set(candidates)) != len(candidates) or origin in candidates:
            raise ValueError("duplicate or self candidate")
        request = digest([asdict(question), asdict(state), origin, candidates])
        def result(status, rows=(), omitted=()):
            return Proposal(graph.version, request, status, tuple(rows), tuple(omitted))

        if bridge is not None:
            current, destination, alignment = bridge
            request = digest([request, alignment.pin, asdict(current), asdict(destination)])
        gains = dict(state.gains)
        terms = sorted(question.terms, key=lambda t: (
            not t.required, -t.weight*gains.get(t.axis.role, 0), t.axis.name))
        chosen = {t.axis: t for t in [t for t in terms if t.axis.role in gains][:state.budget]}
        if any(t.required and t.axis not in chosen for t in terms):
            return result("unavailable_role", omitted=candidates)
        total = sum(t.weight for t in terms)
        source = self._point(graph, origin, chosen)
        if bridge is not None:
            if (destination not in chosen or current.role not in gains or
                    current.geometry != "line" or destination.geometry != "line"):
                return result("incompatible_frame", omitted=candidates)
            pair = self._point(graph, origin, {current}).get(current)
            if pair is None or pair[0] is None or destination in source:
                return result("missing_or_conflicting_frame", omitted=candidates)
            try:
                projected, _, _ = alignment.transfer(pair[0],
                    versions=(digest(asdict(current)), digest(asdict(destination))),
                    withdrawn=graph.withdrawn)
            except Unresolved:
                return result("unsupported_frame", omitted=candidates)
            source[destination] = destination.values(projected), pair[1]
        rows, omitted = [], []
        for target in candidates:
            point = self._point(graph, target, chosen)
            used, parts, witnesses = [], [], set()
            for axis, term in chosen.items():
                x, a = source.get(axis, (None, ()))
                y, b = point.get(axis, (None, ()))
                if x is None or y is None:
                    continue
                d = distance(axis, x, y) / axis.scale
                used.append(term)
                parts.append((axis.name, d, term.weight*gains[axis.role]))
                witnesses.update((*a, *b))
            coverage = min(1., sum(t.weight for t in used)/total)
            if (not used or coverage+1e-12 < question.minimum
                    or any(t.required and t not in used for t in terms)):
                omitted.append(target)
                continue
            norm = sum(w for _, _, w in parts)
            score = hypot(*(d*sqrt(w/norm) for _, d, w in parts))
            if not isfinite(score):
                raise ValueError("distance overflow")
            rows.append(Candidate(target, score, coverage, tuple(sorted(witnesses)), tuple(parts)))
        rows.sort(key=lambda c: (c.score, -c.coverage, c.target))
        if not rows:
            return result("insufficient", omitted=omitted)
        tie = len(rows) > 1 and rows[1].score - rows[0].score <= 1e-10
        return result("ambiguous" if tie else "proposal", rows, omitted)

    def answer(self, graph, scope, subject, role, *, search=None):
        """For functional relations only. An explicit conflict blocks similarity fallback."""
        schemas = [json.loads(graph.rows[k].payload) for _, k in graph.incident(role, "role")
                   if graph.rows[k].kind == "schema"]
        if len(schemas) != 1 or not schemas[0]["functional"]:
            raise ValueError("one functional role required")
        schema, = schemas
        def kind(uid):
            if not graph.active(uid) or graph.rows[uid].kind != "entity":
                raise ValueError("unknown entity")
            return json.loads(graph.rows[uid].payload)[2]
        if kind(subject) != schema["domain"]:
            raise ValueError("wrong domain")
        rows = graph.lookup(scope, subject, role)
        if rows:
            status = "observed" if len({v for v, _ in rows}) == 1 else "conflict"
            return status, rows
        if search is None:
            return "unknown", ()
        question, state, candidates = search
        candidates = tuple(candidates)
        if (question.context != scope or question.goal != schema["name"] or
                any(kind(k) != schema["target"] for k in candidates)):
            raise ValueError("wrong role, scope or candidate type")
        proposal = self.rank(graph, question, state, subject, candidates)
        return proposal.status, proposal
