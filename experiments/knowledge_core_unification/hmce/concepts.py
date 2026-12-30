"""Induce shared transformations by reciprocal prediction, independent of space IDs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from types import MappingProxyType

import numpy as np

from .discovery import frozen
from .geometry import unit
from .operators import Key, _fit, _loss, _pairs, _win_tail

MAX_DONORS = 24


@dataclass(frozen=True, eq=False)
class Concept:
    """A rule in common ambient coordinates, without any member's origin."""

    members: tuple[Key, ...]
    matrix: np.ndarray
    worst_ratio: float


@dataclass(frozen=True, eq=False)
class Transfer:
    target: Key
    concept: Concept
    offset: np.ndarray
    support: int

    def apply(self, x):
        x = unit(x)
        y = self.offset + x @ self.concept.matrix
        return unit(y) if np.linalg.norm(y) > 1e-12 else x


def _moments(rows):
    x = np.stack([r.x for r in rows])
    y = np.stack([r.y for r in rows])
    w = np.array([r.weight for r in rows])
    return x, y, w, np.average(x, axis=0, weights=w), np.average(y, axis=0, weights=w)


def _rule(samples):
    # Centre separately, so a law cannot learn the correspondence between addresses.
    gram = 0.01 * np.eye(64)
    rhs = np.zeros_like(gram)
    for rows in samples:
        x, y, w, mx, my = _moments(rows)
        xt = (x - mx).T * w
        gram += xt @ (x - mx)
        rhs += xt @ (y - my)
    return frozen(np.linalg.solve(gram, rhs))


def _bind(concept, dst, rows):
    _, _, _, mx, my = _moments(rows)
    return Transfer(dst, concept, frozen(my - mx @ concept.matrix), len(rows))


def _ratio(graph, op, valid):
    """Check all exits, even when the target differs. Smaller is better."""
    if len(valid) < 8:
        return np.inf
    center = graph.book.spaces[op.target].center
    predictions = np.stack([op.apply(p.x) for p in valid])
    y = np.stack([p.y for p in valid])
    errors = ((predictions - y) ** 2).sum(axis=1)
    baseline = ((center - y) ** 2).sum(axis=1)
    wins = int(np.sum(errors + 1e-10 < baseline))
    if _win_tail(wins, len(valid)) > 0.01 or baseline.sum() < 1e-10:
        return np.inf
    ratio = float(errors.sum() / baseline.sum())
    if ratio > 0.10 or any(graph.locate(x).key != op.target for x in predictions):
        return np.inf
    return ratio


def _complete(donors, distances):
    """Every pair must be compatible. Use the worst match to rank unions."""
    groups = [(s,) for s in donors]
    while len(groups) > 1:
        score, i, j = min(
            (
                max(
                    distances.get((a, b), np.inf) for a in groups[i] for b in groups[j]
                ),
                i,
                j,
            )
            for i, j in combinations(range(len(groups)), 2)
        )
        if not np.isfinite(score):
            break
        groups[i] += groups.pop(j)
    return [keys for keys in groups if len(keys) > 1]


def _families(graph, donors, train, cal, review):
    """Complete linkage: no chaining via a single compatible intermediary."""
    rules = {s: Concept((s,), _rule([train[s]]), 0.0) for s in donors}
    distances = {}
    for a, b in combinations(donors, 2):
        worst = 0.0
        for src, host in ((a, b), (b, a)):
            op = _bind(rules[src], donors[host], train[host])
            worst = max(worst, _ratio(graph, op, cal.get(host, ())))
            if np.isfinite(worst):
                worst = max(worst, _ratio(graph, op, review.get(host, ())))
            if not np.isfinite(worst):
                break
        if np.isfinite(worst):
            distances[a, b] = distances[b, a] = worst
    groups = _complete(donors, distances)
    return tuple(
        Concept(
            keys,
            _rule([train[s] for s in keys]),
            max(distances[a, b] for a, b in combinations(keys, 2)),
        )
        for keys in groups
    )


def _gain(graph, op, rows, cal, review, extra=()):
    controls = [
        _fit(rows).apply,
        _fit(rows, shuffle=True).apply,
        graph.global_map.apply,
        *extra,
    ]
    return all(
        _loss(v, op.apply) + 1e-10 <= 0.9 * min(_loss(v, c) for c in controls)
        for v in (cal, review)
    )


def discover(graph, fit, calibration, selection, invariant, stable):
    train, cal, review = (
        _pairs(graph.book, rows) for rows in (fit, calibration, selection)
    )
    # No choice of a second destination from the query or from review targets.
    qualified = [
        e
        for e in graph.links.values()
        if e.status.startswith("validated") and e.support == e.total
    ]
    qualified.sort(key=lambda e: -e.support)
    donors = {e.source: e.target for e in qualified[:MAX_DONORS]}
    concepts = _families(graph, donors, train, cal, review)
    transfers = {}
    rejected = {}
    for edge in graph.links.values():
        src, dst = edge.source, edge.target
        if not (4 <= edge.support < 8 and edge.support == edge.total):
            continue
        rows = train[src]
        options = []
        for c in concepts:
            op = _bind(c, dst, rows)
            if np.isfinite(_ratio(graph, op, cal.get(src, ()))):
                options.append(op)
        if len(options) != 1:
            rejected[src] = "ambiguous_law" if options else "no_law"
            continue
        op = options[0]
        if not np.isfinite(_ratio(graph, op, review.get(src, ()))):
            rejected[src] = "failed_review"
            continue
        # Require actual transfer gain over a local refit and the untyped global map.
        if not _gain(graph, op, rows, cal[src], review[src]):
            rejected[src] = "no_transfer_gain"
            continue
        transfers[src] = op
    rotations = ()
    if invariant:
        from .rotations import rotations_for

        rotations = rotations_for(
            graph, donors, train, cal, review, transfers, rejected, stable
        )
    return (
        concepts,
        rotations,
        MappingProxyType(transfers),
        MappingProxyType(rejected),
        len(qualified) > MAX_DONORS,
    )
