"""Directed measurements on a frozen PartitionBook. No writes to the fact map."""
from dataclasses import dataclass
import numpy as np
from .bridges import Balance, Origin, balance
from .core import digest
from .partition import contrast, decide
from .semantic import _readonly
from .topology import resolve

SIDES = ("witness", "local")


def outcome(check):
    if check.state in ("active", "blocked", "uncertain"):
        return check.state
    stat = getattr(check, check.state.removesuffix("_failed"))
    return "few" if stat.changed < 8 else "rejected"


@dataclass(frozen=True)
class Gap:
    rule: int
    side: str
    observed: Balance
    available: int

    @property
    def need(self):
        return max(0, 8 - self.observed.changed)

    @property
    def coverage(self):
        if not self.need:
            return "sufficient"
        if not self.available:
            return "absent"
        return "partial" if self.available < self.need else "reachable"

    @property
    def mixed(self):
        return bool(self.observed.fixed and self.observed.spoiled)


@dataclass(frozen=True)
class Revision:
    plan: str
    measurements: tuple
    decision: tuple

    @property
    def key(self):
        return digest([self.plan, self.measurements])

    @property
    def active(self):
        return tuple(d.rule for d in self.decision if d.state == "active")


@dataclass(frozen=True)
class Deployment:
    proposed: Revision
    applied: Revision
    roots: str


class Source:
    """Verified dev and blind pool from one provenance group, reusable across triples."""
    def __init__(self, book, world, dev, pool):
        book._check(world, dev)
        book._check(world, pool)
        self.book = book
        origin = Origin.observed(world, dev)
        if pool != book.view.extract(world, pool.queries):
            raise ValueError("unverified pool")
        refs = {world.records[k].source for row in pool.evidence for k in row}
        subjects = frozenset(q.subject for q in pool.queries)
        if (any(q.scope != origin.scope for q in pool.queries)
                or not refs <= origin.groups or subjects & origin.subjects):
            raise ValueError("wrong source or overlap")
        self.origin = Origin(origin.scope, origin.groups, subjects | origin.subjects)
        if not self.origin.independent(book.origin):
            raise ValueError("training overlap")
        self.pool = pool
        self.key = digest([book.key, origin.scope, [q.subject for q in dev.queries],
                           [q.subject for q in pool.queries]])

        def prepared(panel):
            base, masks = book._prepare(panel)
            return _readonly(base), tuple(_readonly(m) for m in masks)

        self.dev = (*prepared(dev), _readonly(np.asarray(dev.labels)))
        self.blind = prepared(pool)
        base, masks = self.blind
        prefixes = [resolve(base, book.rules, range(k), masks)[0]
                    for k in range(len(book.rules)+1)]
        self.patterns, inverse = np.unique(np.array(prefixes).T, axis=0, return_inverse=True)
        self.patterns = _readonly(self.patterns)
        self.group = _readonly(inverse.ravel())
        self._changes = {}

    def changes(self, rule, enabled):
        key = rule, enabled
        if key not in self._changes:
            base, masks, y = self.dev
            stat = balance(*contrast(self.book.rules, rule, enabled, base, masks), y)
            old, new = contrast(self.book.rules, rule, enabled, *self.blind)
            self._changes[key] = stat, _readonly(old), _readonly(new)
        return self._changes[key]


def _augment(data, samples):
    stat, old, new = data
    changed, fixed, spoiled = stat.changed, stat.fixed, stat.spoiled
    for j, y in samples:
        if old[j] != new[j]:
            changed += 1
            fixed += int(new[j] == y)
            spoiled += int(old[j] == y)
    return Balance(changed, fixed, spoiled)


class Frontier:
    """Keep the original disagreement sets for search. Recompute gates for every revision."""
    def __init__(self, witness, local):
        if (witness.book is not local.book or not witness.origin.independent(local.origin)
                or witness.origin.scope == local.origin.scope):
            raise ValueError("expected separate sources for one book")
        self.sources = witness, local
        self.book = local.book
        self.key = digest(["frontier-05", witness.key, local.key])
        self._training, self._issued, self._contexts = {}, set(), {}
        self.initial = self.review(())
        self.nested = tuple(i for i, r in enumerate(self.book.rules) if r.depth > 1)
        self.deferred = tuple(i for i in self.nested if outcome(self.initial.decision[i]) == "few")
        self.targets = {}
        for i in self.deferred:
            masks = []
            for src in self.sources:
                _, old, new = src.changes(i, self._contexts[i])
                masks.append(_readonly(old != new))
            self.targets[i] = tuple(masks)

    def review(self, measurements):
        """Measurements are trusted observations (source slot, row, class index)."""
        measurements = tuple(tuple(item) for item in measurements)
        samples = ({}, {})
        for side, j, y in measurements:
            if (any(type(x) is not int for x in (side, j, y)) or side not in (0, 1)
                    or not 0 <= j < len(self.sources[side].pool.records)
                    or not 0 <= y < len(self.book.view.classes) or j in samples[side]):
                raise ValueError("invalid or duplicate observation")
            samples[side][j] = y

        return self._issue(self.key, measurements, lambda i: samples)

    def _issue(self, plan, measurements, select, extra=None):
        def evaluate(i, enabled):
            if not measurements:
                self._contexts[i] = enabled
            if (i, enabled) not in self._training:
                base, masks, y = self.book._training
                self._training[i, enabled] = balance(
                    *contrast(self.book.rules, i, enabled, base, masks), y)
            return (self._training[i, enabled],
                    *(_augment(s.changes(i, enabled), obs.items())
                      for s, obs in zip(self.sources, select(i), strict=True)))

        rev = Revision(plan, measurements, decide(self.book.rules, evaluate, extra=extra))
        self._issued.add(rev)
        return rev

    def _verify(self, revision):
        if revision not in self._issued:
            raise ValueError("unknown revision")

    def gaps(self, rule, revision=None):
        """Track both panels on the original contrast, even if a new gate has moved."""
        rev = self.initial if revision is None else revision
        self._verify(rev)
        if type(rule) is not int or rule not in self._contexts:
            raise ValueError("rule not evaluated")
        result = []
        for k, src in enumerate(self.sources):
            data = src.changes(rule, self._contexts[rule])
            obs = [(j, y) for side, j, y in rev.measurements if side == k]
            now = _augment(data, obs)
            available = int((data[1] != data[2]).sum()) - (now.changed - data[0].changed)
            result.append(Gap(rule, SIDES[k], now, available))
        return tuple(result)

    def guard_roots(self, revision):
        """Keep the original reader if targeted evidence would change a broad rule."""
        self._verify(revision)

        def roots(rev):
            return {i for i in rev.active if self.book.rules[i].depth == 1}

        old, new = roots(self.initial), roots(revision)
        if old == new:
            return Deployment(revision, revision, "same")
        reason = "added" if old < new else "removed" if new < old else "replaced"
        return Deployment(revision, self.initial, reason)

    def _prepare_test(self, world, panel):
        book = self.book
        book._check(world, panel)
        if (panel != book.view.extract(world, panel.queries)
                or any(q.scope != self.sources[1].origin.scope or q.subject in book.origin.subjects
                       or any(q.subject in s.origin.subjects for s in self.sources)
                       for q in panel.queries)):
            raise ValueError("unverified, reused or out-of-domain audit")
        return book._prepare(panel)

    def predict(self, world, panel, revision):
        self._verify(revision)
        base, masks = self._prepare_test(world, panel)
        return resolve(base, self.book.rules, revision.active, masks)

    def compare(self, world, panel, earlier, later):
        """Diff is reversible. Split/merge refers to ownership within the frozen graph."""
        self._verify(earlier)
        self._verify(later)
        base, masks = self._prepare_test(world, panel)
        old, a = resolve(base, self.book.rules, earlier.active, masks)
        new, b = resolve(base, self.book.rules, later.active, masks)
        classes = self.book.view.classes
        events = []
        for i in sorted(set(earlier.active) ^ set(later.active)):
            added = i in later.active
            nested = self.book.rules[i].depth > 1
            verb = ("split" if nested else "expand") if added else ("merge" if nested else "shrink")
            events.append((i, verb))
        changed = [(panel.queries[j].subject, classes[old[j]], classes[new[j]], bool(a[j]), bool(b[j]))
                   for j in np.flatnonzero((old != new) | (a != b))]
        return dict(before=earlier.key, after=later.key, events=events, changed=changed)


@dataclass(frozen=True)
class Request:
    plan: str
    step: int
    side: int
    row: int
    rule: int | None


class Search:
    """Budgeted single-use measurements, with independent committee weights per source."""
    policies = ("random", "entropy", "directed")

    def __init__(self, frontier, policy, budget, seed, *, reserved=()):
        self.frontier, self.policy, self.budget = frontier, policy, budget
        n = len(frontier.sources[0].group)
        size = n + len(frontier.sources[1].group)
        if policy not in self.policies or type(budget) is not int or not 0 <= budget <= size:
            raise ValueError("invalid policy or budget")
        self.key = digest([frontier.key, policy, seed, budget])
        self._offset = n
        self._order = np.random.default_rng(seed).permutation(size)
        held = (set(), set())
        for side, j in reserved:
            if (type(side) is not int or side not in (0, 1) or type(j) is not int
                    or not 0 <= j < len(frontier.sources[side].group) or j in held[side]):
                raise ValueError("invalid reservation")
            held[side].add(j)
        if any(held):
            positions = sorted(held[0] | {n+j for j in held[1]})
            allowed = np.ones(size, dtype=bool)
            allowed[positions] = False
            self._order = self._order[allowed[self._order]]
            if len(self._order) < budget:
                raise ValueError("budget exceeds remaining pool")
            self.key = digest([self.key, positions])
        self._log, self._pending = [], None
        self._weights = [np.ones(s.patterns.shape[1]) for s in frontier.sources]
        self._needs = {}
        if policy == "directed":
            for i in frontier.deferred:
                gaps = frontier.gaps(i)
                if all(g.available - sum(int(mask[j]) for j in locked) >= g.need
                       for g, mask, locked in zip(gaps, frontier.targets[i], held)):
                    self._needs[i] = [g.need for g in gaps]

    @property
    def history(self):
        return tuple(self._log)

    def _entropy(self):
        scores = []
        k = len(self.frontier.book.view.classes)
        error = .25/(k-1)
        for src, weight in zip(self.frontier.sources, self._weights):
            p = np.array([error + (.75-error)*((src.patterns == j) @ weight)
                          / weight.sum() for j in range(k)])
            scores.append((-(p*np.log(p)).sum(0)).round(12)[src.group])
        h = np.concatenate(scores)[self._order]
        return int(self._order[h.argmax()])

    def ask(self):
        if self._pending is not None:
            return self._pending
        if len(self._log) >= self.budget:
            return None
        choices = [(sum(need), i) for i, need in self._needs.items() if sum(need)]
        rule = None
        if self.policy == "directed" and choices:
            _, rule = min(choices)
            mask = np.concatenate([m if need else np.zeros_like(m)
                                   for m, need in zip(self.frontier.targets[rule], self._needs[rule])])
            pos = int(self._order[np.flatnonzero(mask[self._order])[0]])
        else:
            pos = int(self._order[0]) if self.policy == "random" else self._entropy()
        side = int(pos >= self._offset)
        self._pending = Request(self.key, len(self._log), side, pos-side*self._offset, rule)
        return self._pending

    def observe(self, request, label):
        classes = self.frontier.book.view.classes
        if request is None or self._pending != request or type(label) is not str or label not in classes:
            raise ValueError("stale, invalid or unsolicited answer")
        side, j, y = request.side, request.row, classes.index(label)
        src = self.frontier.sources[side]
        weight = self._weights[side]
        weight *= np.where(src.patterns[src.group[j]] == y, .75, .25/(len(classes)-1))
        weight /= weight.sum()
        for i, need in self._needs.items():
            if need[side] and self.frontier.targets[i][side][j]:
                need[side] -= 1
        self._order = self._order[self._order != j+side*self._offset]
        self._log.append((side, j, y))
        self._pending = None

    def revision(self):
        return self.frontier.review(self.history)
