"""Finite conditional law graph over a frozen class reader. No observation writes."""
from dataclasses import asdict, dataclass, replace
from itertools import combinations
import numpy as np
from .bridges import Balance, Origin, balance, restrict
from .core import digest
from .multiscale import ExceptionBank, _fixed
from .semantic import SemanticModel


@dataclass(frozen=True)
class Region:
    term: tuple                  # pairs of path index and observed entity
    label: int
    parents: tuple               # immediate strict subterms present in the book
    support: int
    fit: Balance
    coordinates: tuple           # free varying literals and their local frequencies

    @property
    def depth(self):
        return len(self.term)

    def locate(self, record):
        return tuple((j, v, (float(record[j] == v)-p)/np.sqrt(p*(1-p)))
                     for j, v, p in self.coordinates if record[j] is not None)


@dataclass(frozen=True)
class Contact:
    left: int
    right: int
    shared: int
    union: int
    junction: int | None


@dataclass(frozen=True)
class Assessment:
    rule: int
    state: str
    witness: Balance | None
    local: Balance | None


@dataclass(frozen=True)
class Edition:
    book: str
    witness: Origin
    destination: Origin | None
    decision: tuple
    parent: str = ""
    note: str = ""

    @property
    def active(self):
        return tuple(d.rule for d in self.decision if d.state == "active")

    @property
    def key(self):
        def stamp(o):
            return [o.scope, sorted(o.groups), sorted(o.subjects)] if o else None
        return digest([self.book, stamp(self.witness), stamp(self.destination),
                       [asdict(d) for d in self.decision], self.parent, self.note])


def _match(rows, term):
    return np.fromiter((all(r[j] == v for j, v in term) for r in rows), bool, count=len(rows))


def _literal_masks(rows):
    return {(j, v): np.array([r[j] == v for r in rows])
            for j, column in enumerate(zip(*rows))
            for v in sorted(set(column) - {None})}


def _maximal(rules, enabled, masks):
    """Dominance follows literal inclusion, never list position or cardinality alone."""
    for i in enabled:
        take = masks[i].copy()
        for j in enabled:
            if set(rules[i].term) < set(rules[j].term):
                take &= ~masks[j]
        yield i, take


def resolve(base, rules, enabled, masks):
    """Return fallback and flag for incompatible incomparable maximal rules."""
    value = np.full(len(base), -1, dtype=int)
    conflict = np.zeros(len(base), dtype=bool)
    for i, take in _maximal(rules, enabled, masks):
        conflict |= take & (value != -1) & (value != rules[i].label)
        value[take] = rules[i].label
    return np.where((value == -1) | conflict, base, value), conflict


def _parents(rules, term):
    candidates = [i for i, r in enumerate(rules) if set(r.term) < set(term)]
    return tuple(i for i in candidates if not any(set(rules[i].term) < set(rules[j].term)
                                                  for j in candidates))


def _contacts(rules, masks):
    ids = {frozenset(r.term): i for i, r in enumerate(rules)}
    for i, j in combinations(range(len(rules)), 2):
        a, b = frozenset(rules[i].term), frozenset(rules[j].term)
        n = int((masks[i] & masks[j]).sum())
        if n and not (a <= b or b <= a):
            yield Contact(i, j, n, int((masks[i] | masks[j]).sum()), ids.get(a | b))


def _local_axes(literals, extent):
    return tuple((j, v, float(p)) for (j, v), mask in literals.items()
                 if 0 < (p := mask[extent].mean()) < 1)


def _mine(training, base, core, depth, width, provisional=False):
    literals = _literal_masks(training.records)
    y = np.asarray(training.labels)
    classes = range(len(training.view.classes))
    rules, masks = [], []
    current = base.copy()
    for level in range(1, depth+1):
        pool = {}
        if level == 1:
            pool = {(k,): m for k, m in literals.items() if k[0] >= core}
        else:
            for i, r in enumerate(rules):
                if r.depth != level-1:
                    continue
                used = {j for j, _ in r.term}
                for j, v, _ in r.coordinates:
                    if j not in used:
                        term = tuple(sorted((*r.term, (j, v))))
                        pool[term] = masks[i] & literals[j, v]
        pool = {t: m for t, m in pool.items() if m.sum() >= 8}
        for _ in range(width):
            best = None
            for term, extent in pool.items():
                parents = _parents(rules, term)
                for label in classes:
                    if parents and all(rules[j].label == label for j in parents):
                        continue
                    if not parents and label == int(np.bincount(base).argmax()):
                        continue
                    # Fast necessary check. At this depth the new rule cannot
                    # dominate a sibling. Conflicts are verified below.
                    if (extent & (y == label) & (current != y)).sum() < (1 if provisional else 6):
                        continue
                    node = Region(term, label, parents, int(extent.sum()), Balance(0, 0, 0), ())
                    new, conflict = resolve(base, rules+[node], range(len(rules)+1), masks+[extent])
                    stat = balance(current, new, y)
                    allowed = (stat.changed >= 8 and stat.fixed > stat.spoiled
                               if provisional else stat.passed)
                    if not allowed or (conflict & (current != new)).any():
                        continue
                    order = (stat.spoiled-stat.fixed, -stat.fixed, term, label)
                    if best is None or order < best[0]:
                        best = order, replace(node, fit=stat), new
            if best is None:
                break
            _, node, current = best
            extent = pool.pop(node.term)
            rules.append(replace(node, coordinates=_local_axes(literals, extent)))
            masks.append(extent)
    return tuple(rules), tuple(_contacts(rules, masks))


class LawBook:
    """Discover on one source. Issue immutable, source-bound editions by branch."""
    _provisional = False

    def __init__(self, world, training, core, *, depth=3, width=5):
        if (type(core) is not int or not 1 <= core < len(training.view.inputs) or
                type(depth) is not int or not 1 <= depth <= len(training.view.inputs) or
                type(width) is not int or width < 1):
            raise ValueError("invalid core, depth or width")
        self.origin = Origin.observed(world, training)
        self.core, self.view = core, training.view
        self.base = SemanticModel(restrict(training, core))
        baseline = self._baseline(training)
        self.exceptions = ExceptionBank.capture(
            world, training, predictions=tuple(self.view.classes[j] for j in baseline))
        self.rules, self.contacts = _mine(training, baseline, core, depth, width,
                                          self._provisional)
        self.key = digest(["u04", self.base.key, vars(self.view), depth, width,
                           [asdict(r) for r in self.rules]])
        self._editions = set()

    def _baseline(self, panel):
        x = self.base.space.transform(restrict(panel, self.core).records, self.base.embedding)
        return (self.base.my + (x-self.base.mx) @ self.base.coef).argmax(1)

    def _check(self, world, panel):
        _fixed(panel)
        if (world.version != self.base.version or panel.version != world.version or
                panel.view != self.view):
            raise ValueError("wrong task or snapshot")

    def _prepare(self, panel):
        return self._baseline(panel), [_match(panel.records, r.term) for r in self.rules]

    def _issue(self, edition):
        self._editions.add(edition)
        return edition

    def _verify(self, edition):
        if edition.book != self.key or edition not in self._editions:
            raise ValueError("unissued edition")

    def validate(self, world, witness, destination=None):
        """Without destination, only proposals for acquisition experiments are enabled."""
        panels = (witness,) if destination is None else (witness, destination)
        origins, inputs = [self.origin], []
        for panel in panels:
            self._check(world, panel)
            origin = Origin.observed(world, panel)
            if not all(origin.independent(prev) for prev in origins):
                raise ValueError("reused source or subject")
            origins.append(origin)
            inputs.append((*self._prepare(panel), np.array(panel.labels)))
        decisions, enabled = [], []
        for i, node in enumerate(self.rules):
            if not set(node.parents).issubset(enabled):
                decisions.append(Assessment(i, "blocked", None, None))
                continue
            stats = []
            for base, masks, y in inputs:
                old, _ = resolve(base, self.rules, enabled, masks)
                new, _ = resolve(base, self.rules, [*enabled, i], masks)
                stats.append(balance(old, new, y))
            state = ("witness_failed" if not stats[0].passed else
                     "local_failed" if not stats[-1].passed else "active")
            if state == "active":
                enabled.append(i)
            decisions.append(Assessment(i, state, stats[0], stats[1] if destination else None))
        return self._issue(Edition(self.key, origins[1], origins[2] if destination else None,
                                   tuple(decisions)))

    def suspend(self, edition, rule, reason):
        self._verify(edition)
        if type(rule) is not int or rule not in edition.active or not reason.strip():
            raise ValueError("expected an active node and a reason")
        removed = {rule}
        decisions = []
        for d in edition.decision:
            if d.rule == rule:
                d = replace(d, state="suspended")
            elif removed.intersection(self.rules[d.rule].parents):
                removed.add(d.rule)
                d = replace(d, state="blocked")
            decisions.append(d)
        return self._issue(replace(edition, decision=tuple(decisions), parent=edition.key, note=reason))

    def _blind(self, world, panel, edition):
        self._verify(edition)
        self._check(world, panel)
        self.base.check(restrict(panel, self.core))
        if self.view.extract(world, panel.queries) != panel:
            raise ValueError("modified or observed evaluation input")
        target = edition.destination
        if any(q.subject in edition.witness.subjects or (target is not None and
               (q.scope != target.scope or q.subject in target.subjects)) for q in panel.queries):
            raise ValueError("outside destination or validation overlap")
        return self._prepare(panel)

    def predict(self, world, panel, edition):
        if edition.destination is None:
            raise ValueError("local confirmation required")
        return self.compare(world, panel, edition)

    def compare(self, world, panel, edition, *, depth=None, junctions=True):
        """Offline ablation or provisional hypotheses for a blinded question pool."""
        base, masks = self._blind(world, panel, edition)
        used = []
        for i in edition.active:
            r = self.rules[i]
            if ((depth is None or r.depth <= depth) and (junctions or len(r.parents) < 2)
                    and set(r.parents).issubset(used)):
                used.append(i)
        return resolve(base, self.rules, used, masks)

    def explain(self, world, panel, edition, index):
        pred, conflict = self.predict(world, panel, edition)
        base, masks = self._prepare(panel)
        decisive = [i for i, mask in _maximal(self.rules, edition.active, masks) if mask[index]]
        q = panel.queries[index]
        return dict(snapshot=world.version, edition=edition.key, subject=q.subject,
                    scope=q.scope, relation=self.view.relation, origin="inferred",
                    evidence=panel.evidence[index], base=q.candidates[base[index]],
                    value=q.candidates[pred[index]], conflict=bool(conflict[index]),
                    matched=[i for i in edition.active if masks[i][index]], decisive=decisive,
                    coordinates=[self.rules[i].locate(panel.records[index]) for i in decisive])
