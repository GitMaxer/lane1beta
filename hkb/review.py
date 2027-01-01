"""Append-only collision history and bounded fault hypotheses."""
from dataclasses import asdict, dataclass
from itertools import combinations
from .core import Answer, Law, canonical, digest, read


@dataclass(frozen=True)
class Diagnosis:
    alternatives: tuple[tuple[str, ...], ...]
    probe: str | None
    max_faults: int
    truncated: bool
    comparisons: int


def diagnose(traces, *, max_faults=1, budget=20000, include_sources=True):
    """Minimal hitting sets of independent contradictions, conditional on fault budget.

    Faults can be records, laws or (optionally) common upstream suppliers.
    An alternative is a reason
    to recheck the record(s), not permission to change them.
    """
    if not (type(max_faults) is int and max_faults > 0 and type(budget) is int and budget > 0):
        raise ValueError("invalid diagnosis limits")
    conflicts = set()
    snapshots, laws = set(), {}
    for t in traces:
        if t.status != "collision" or not t.independent:
            continue
        snapshots.add(t.snapshot)
        if laws.setdefault(t.law.key, t.law) != t.law or len(snapshots) > 1:
            raise ValueError("diagnose one map and one law revision at a time")
        origins = set(t.law.sources) | {f.source for f in t.premises}
        body = {"law:" + t.law.key} | {"fact:" + f.key for f in t.premises}
        if include_sources:
            body |= {"source:" + f.source for f in t.premises}
        for f in t.observed:
            if f.source not in origins:
                evidence = {"fact:" + f.key}
                if include_sources:
                    evidence.add("source:" + f.source)
                conflicts.add(frozenset(body | evidence))
    if not conflicts:
        return Diagnosis((), None, max_faults, False, 0)
    # Branch only on components of an as-yet uncovered conflict.
    conflicts = sorted(conflicts, key=lambda s: (len(s), sorted(s)))
    todo = [frozenset()]
    solutions, seen = set(), set()
    checks = 0
    while todo:
        s = todo.pop()
        if s in seen or any(t <= s for t in solutions):
            continue
        seen.add(s)
        uncovered = None
        for conflict in conflicts:
            checks += 1
            if checks > budget:
                return Diagnosis((), None, max_faults, True, budget)
            if s.isdisjoint(conflict):
                uncovered = conflict
                break
        if uncovered is None:
            solutions = {t for t in solutions if not s < t}
            solutions.add(s)
        elif len(s) < max_faults:
            todo.extend(s | {x} for x in sorted(uncovered, reverse=True))
    answers = tuple(sorted(tuple(sorted(s)) for s in solutions))
    # Best binary split under equal prior and a reliable remeasurement.
    def score(x):
        size = sum(x in s for s in answers)
        return abs(len(answers) - 2*size), x
    probe = min(set().union(*solutions), key=score) if len(answers) > 1 else None
    return Diagnosis(answers, probe, max_faults, False, checks)


@dataclass(frozen=True)
class Event:
    scope: str
    subject: str
    laws: tuple[Law, ...]
    answer: Answer
    previous: str | None

    @property
    def key(self):
        return digest(asdict(self))


class Journal:
    """Immutable event values. A later observation appends, it cannot rewrite a case."""
    def __init__(self):
        self._events = {}

    @property
    def events(self):
        return tuple(self._events.values())

    def review(self, world, laws, scope, subject, *, previous=None):
        laws = tuple(laws)
        if previous is not None:
            old = self._events[previous]
            if ((scope, subject, laws[0].head) !=
                    (old.scope, old.subject, old.laws[0].head)):
                raise ValueError("cannot replay an unrelated question")
        result = read(world, laws, scope, subject)
        event = Event(scope, subject, laws, result, previous)
        self._events.setdefault(event.key, event)
        return event

    def replay(self, key, world, laws=None):
        old = self._events[key]
        return self.review(world, old.laws if laws is None else laws, old.scope,
                           old.subject, previous=key)

    def jsonl(self):
        return "".join(canonical({"id": key, **asdict(value)}) + "\n"
                       for key, value in self._events.items())

    @classmethod
    def restore(cls, stream, snapshots):
        """Recompute every stored answer from its pinned map, in journal order."""
        import json
        journal = cls()
        for line in stream.splitlines():
            raw = json.loads(line)
            revision = raw["answer"]["traces"][0]["snapshot"]
            world = snapshots[revision]
            event = journal.review(world, [Law.load(d) for d in raw["laws"]],
                                   raw["scope"], raw["subject"], previous=raw["previous"])
            if canonical(raw) != canonical({"id": event.key, **asdict(event)}):
                raise ValueError("journal and evidence disagree")
        return journal
