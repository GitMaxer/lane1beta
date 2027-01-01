"""Blind root audit and directed exception search with disjoint label channels."""
from functools import lru_cache
from math import comb
import numpy as np
from .bridges import Balance
from .core import digest
from .frontier import Deployment, Search, _augment


@lru_cache(maxsize=4096)
def tail(n, fixed):
    """Exact fair-coin upper tail, including ties. Counts, not independent trials."""
    if type(n) is not int or type(fixed) is not int or not 0 <= fixed <= n:
        raise ValueError("invalid counts")
    # Start at the extreme end when comparing against chance.
    return sum(comb(n, k) for k in range(n-fixed+1)) / (1 << n)


def supported(stat):
    return stat.passed and tail(stat.changed, stat.fixed) <= .05


def _reserve(src, per_side, rng):
    n = len(src.group)
    if per_side > n:
        raise ValueError("not enough audit cases")
    roots = tuple(i for i, rule in enumerate(src.book.rules) if rule.depth == 1)
    informative = np.zeros(n, dtype=bool)
    for i in roots:
        _, old, new = src.changes(i, roots)
        informative |= old != new
    order = rng.permutation(n)
    priority = informative[order]
    return tuple(int(i) for i in np.concatenate((order[priority], order[~priority]))[:per_side])


class SeparateAudit:
    """Reserve before search. The resulting label stream is opened only after search."""
    def __init__(self, frontier, per_side, seed):
        if type(per_side) is not int or per_side < 1:
            raise ValueError("positive audit size required")
        self.frontier = frontier
        rng = np.random.default_rng([606, seed])
        self.reserved = tuple((k, j) for k, src in enumerate(frontier.sources)
                              for j in _reserve(src, per_side, rng))
        self.key = digest(["audit06", frontier.key, self.reserved])
        self._roots = tuple(i for i, r in enumerate(frontier.book.rules) if r.depth == 1)

    def collect(self, policy, budget, seed, measure):
        """measure(side, row) returns one trusted class label. Never reveal test rows."""
        if type(budget) is not int or budget <= len(self.reserved):
            raise ValueError("budget must include audit and search")
        session = Search(self.frontier, policy, budget-len(self.reserved), seed,
                         reserved=self.reserved)
        while (q := session.ask()) is not None:
            session.observe(q, measure(q.side, q.row))
        classes = self.frontier.book.view.classes
        audit = tuple((k, j, classes.index(measure(k, j))) for k, j in self.reserved)
        return session.history, audit

    def _confirmation(self, i, selected, audit):
        # Admission on the remaining slice. For removal test the old rule in its
        # original domain, with the old children and siblings still in place.
        stats = []
        for src, obs in zip(self.frontier.sources, audit):
            _, old, new = src.changes(i, selected)
            stats.append(_augment((Balance(0, 0, 0), old, new), obs.items()))
        return stats

    def review(self, search, audit, *, strict=True):
        """Replay a trusted measurement log. Fail closed on a crossed channel."""
        f = self.frontier
        search, audit = tuple(map(tuple, search)), tuple(map(tuple, audit))
        if (type(strict) is not bool or not search or
                tuple((k, j) for k, j, _ in audit) != self.reserved):
            raise ValueError("audit does not match reservation")
        seen = set()
        channels = (({}, {}), ({}, {}))
        for channel, samples in zip(channels, (search, audit)):
            for k, j, y in samples:
                if (any(type(x) is not int for x in (k, j, y)) or k not in (0, 1)
                        or not 0 <= j < len(f.sources[k].group)
                        or not 0 <= y < len(f.book.view.classes) or (k, j) in seen):
                    raise ValueError("overlap or invalid measurement")
                seen.add((k, j))
                channel[k][j] = y

        def extra(i, witness, local):
            return not strict or i in self._roots or (supported(witness) and supported(local))

        rev = f._issue(digest([self.key, strict]), search+audit,
                       lambda i: channels[int(i in self._roots)], extra)
        changes = set(self._roots) & (set(f.initial.active) ^ set(rev.active))
        for i in sorted(changes):
            adding = i in rev.active
            observed = self._confirmation(i, rev.active if adding else f.initial.active, channels[1])
            ok = (all(supported(s) for s in observed) if adding else
                  any(supported(Balance(s.changed, s.spoiled, s.fixed)) for s in observed))
            if not ok:
                return Deployment(rev, f.initial, "deferred")
        return Deployment(rev, rev, "verified" if changes else "same")


def replicate(plan, search, audit, seed, measure):
    """Review once, freeze the edition, then spend up to five untouched local cases.

    Return the proposed deployment, actual deployment and validation log separately.
    No retry, threshold adjustment or writeback into the selection statistics.
    """
    from .topology import resolve

    deployment = plan.review(search, audit)
    f = plan.frontier
    rev = deployment.applied
    fresh = sorted((set(rev.active) - set(f.initial.active)) & set(f.nested))
    if not fresh:
        return deployment, rev, ()
    base, masks = f.sources[1].blind
    rules = f.book.rules
    pred, conflict = resolve(base, rules, rev.active, masks)
    effects = []
    for i in fresh:
        reduced = [j for j in rev.active if not set(rules[i].term) <= set(rules[j].term)]
        before, _ = resolve(base, rules, reduced, masks)
        effects.append((before != pred) & ~conflict)
    eligible = np.logical_or.reduce(effects)
    for k, j, _ in rev.measurements:
        if k == 1:
            eligible[j] = False
    rng = np.random.default_rng([607, seed])
    selected = rng.permutation(np.flatnonzero(eligible))[:5]
    checks = tuple((1, int(j), f.book.view.classes.index(measure(1, int(j)))) for j in selected)
    passed = len(checks) == 5 and all(mask[j] and pred[j] == y for mask in effects
                                     for _, j, y in checks)
    return deployment, rev if passed else f.initial, checks
