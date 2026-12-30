"""Reversible, predictive edits of a discovered dictionary. Labels never enter this module."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations, pairwise
from types import MappingProxyType

import numpy as np

from .discovery import MAX_SPACES, MIN_GROUPS, Membership, _Seed, frozen, independent
from .geometry import unit
from .operators import Key, SpaceGraph, _pairs

MAX_ROUNDS = 4
MAX_TRIALS = 12


@dataclass(frozen=True)
class RevisionTrial:
    kind: str
    parents: tuple[Key, ...]
    children: tuple[Key, ...]
    status: str
    before: float | None = None
    after: float | None = None
    wins: int = 0
    lost: int = 0


@dataclass(frozen=True, eq=False)
class _Edit:
    kind: str
    parents: tuple
    children: tuple
    normal: np.ndarray | None = None
    bias: float = 0.0

    def route(self, x):
        if self.normal is None:
            return self.children[0]
        score = float(x @ self.normal + self.bias)
        if abs(score) < 0.10:
            return None
        return self.children[int(score > 0)]


class _Partition:
    """Keep unrelated memberships and allow the union to recover rejected points."""

    def __init__(self, base, edit, fit):
        self.base = base
        self.edit = edit
        keep = {k: v for k, v in base.spaces.items() if k not in edit.parents}
        seeds = {k: _Seed() for k in edit.children}
        for t in fit:
            for x in t.signals:
                if base.locate(x).key in edit.parents:
                    key = edit.route(x)
                    if key is not None:
                        seeds[key].accept(t.group, x, t.weight)
        for k, seed in seeds.items():
            if len(seed.groups) < MIN_GROUPS or np.linalg.norm(seed.total) < 1e-10:
                raise _Unsupported
            keep[k] = seed.space(k)
        self.spaces = MappingProxyType(keep)
        self.unions = getattr(base, "unions", frozenset()).difference(edit.parents)
        if edit.kind == "merge":
            self.unions = self.unions.union(edit.children)
            k = edit.children[0]
            cosines = [float(x @ keep[k].center) for x, _ in seeds[k].rows]
            self.floor = float(np.clip(np.quantile(cosines, 0.05) - 0.1, 0.30, 0.60))
            self.others = frozen(
                np.array([s.center for key, s in keep.items() if key != k]).reshape(
                    -1, 64
                )
            )

    def locate(self, signal):
        m = self.base.locate(signal)
        if m.key is None and self.edit.kind == "merge":
            # Remove the obsolete seam without annexing another space's members.
            x = unit(signal)
            k = self.edit.children[0]
            cosine = float(x @ self.spaces[k].center)
            other = float(np.max(self.others @ x, initial=-1.0))
            if cosine >= self.floor and cosine - other >= 0.05:
                return Membership("member", k, cosine, cosine - other)
        if m.key not in self.edit.parents:
            return m
        x = unit(signal)
        k = self.edit.route(x)
        if k is None:
            return Membership("ambiguous")
        return Membership("member", k, float(x @ self.spaces[k].center))


class _Unsupported(Exception):
    pass


class _Variant(SpaceGraph):
    def __init__(self, book, fit, calibration, compact):
        self.book = book
        self._compile(
            fit, calibration, True, True, True, book.unions if compact else ()
        )


def _separator(rows, destinations):
    """Distil two recurring continuations into a decision from the present alone."""
    data = [p for p in rows if p.target in destinations]
    x = np.stack([p.x for p in data])
    y = np.array([1.0 if p.target == destinations[1] else -1.0 for p in data])
    w = np.array([p.weight for p in data])
    mean = np.average(x, axis=0, weights=w)
    z = x - mean
    bias = float(np.average(y, weights=w))
    rhs = z.T * w
    normal = np.linalg.solve(rhs @ z + 0.01 * np.eye(64), rhs @ (y - bias))
    return frozen(normal), float(bias - mean @ normal)


def _proposals(graph, fit, generation):
    spaces = graph.book.spaces
    if len(spaces) < 2:
        return []
    rows = _pairs(graph.book, fit)
    incoming, outgoing = defaultdict(set), defaultdict(set)
    proposed = []
    for src, pairs in rows.items():
        counts = Counter(p.target for p in pairs if p.target is not None)
        for dst, n in counts.items():
            if n >= 2:
                incoming[dst].add(src)
                outgoing[src].add(dst)
        if len(spaces) >= MAX_SPACES or len(counts) < 2:
            continue
        (a, n), (b, m) = counts.most_common(2)
        if m < 8 or n + m < 0.85 * len(pairs):
            continue
        normal, bias = _separator(pairs, (a, b))
        children = ((src[0], -2 * generation), (src[0], -2 * generation - 1))
        proposed.append(_Edit("split", (src,), children, normal, bias))
    keys = tuple(spaces)
    centers = np.stack([s.center for s in spaces.values()])
    sim = centers @ centers.T
    np.fill_diagonal(sim, -np.inf)
    near = sim.argmax(axis=1)
    for i, j in combinations(range(len(keys)), 2):
        a, b = keys[i], keys[j]
        if near[i] != j or near[j] != i or sim[i, j] < 0.15:
            continue
        if not (incoming[a] & incoming[b] or outgoing[a] & outgoing[b]):
            continue
        proposed.append(_Edit("merge", (a, b), ((a[0], -2 * generation),)))
    return proposed


def _scores(graph, selection):
    groups = []
    for trace in selection:
        for x, y in pairwise(trace.signals):
            pred = graph.predict(x)
            v = x if pred.vector is None else pred.vector
            groups.append(
                (trace.group, float(np.sum((v - y) ** 2)), pred.vector is not None)
            )
    return groups


def _audit(edit, before, after, compact):
    """Measure wins by episode. A candidate cannot buy coverage by losing old answers."""
    a = b = old_a = old_b = 0.0
    gain = defaultdict(float)
    lost = retained = 0
    for (group, x, had), (_, y, has) in zip(before, after, strict=True):
        a += x
        b += y
        gain[group] += x - y
        if had:
            retained += 1
            old_a += x
            old_b += y
            lost += int(not has)
    wins = sum(d > 1e-8 for d in gain.values())
    slack = 1e-5 * retained if compact else 0.0
    if lost or old_b > 1.05 * old_a + slack + 1e-8:
        status = "retention"
    elif wins < 6 or b + 1e-8 > 0.99 * a:
        status = "no_gain"
    else:
        status = "eligible"
    n = len(before)
    return RevisionTrial(
        edit.kind, edit.parents, edit.children, status, a / n, b / n, wins, lost
    )


def _evolve(graph, fit, calibration, selection, compact):
    trials = []
    before = _scores(graph, selection)
    if not before:
        return graph, (), False
    limited = False
    for generation in range(1, MAX_ROUNDS + 1):
        choices = _proposals(graph, fit, generation)
        limited |= len(choices) > MAX_TRIALS
        best = None
        for edit in choices[:MAX_TRIALS]:
            try:
                book = _Partition(graph.book, edit, fit)
            except _Unsupported:
                trials.append(
                    RevisionTrial(edit.kind, edit.parents, edit.children, "unsupported")
                )
                continue
            candidate = _Variant(book, fit, calibration, compact)
            after = _scores(candidate, selection)
            trial = _audit(edit, before, after, compact)
            trials.append(trial)
            cost = trial.after + (1e-4 * len(book.spaces) if compact else 0.0)
            if trial.status == "eligible" and (best is None or cost < best[0]):
                best = cost, len(trials) - 1, candidate, after
        if best is None:
            break
        _, i, graph, before = best
        trials[i] = replace(trials[i], status="accepted")
    else:
        limited = True
    return graph, tuple(trials), limited


class EvolvingGraph(SpaceGraph):
    """Rebuild from current evidence. Selection is distinct from operator calibration."""

    def __init__(
        self,
        fit,
        calibration=(),
        selection=(),
        *,
        revise=True,
        abstract=True,
        compact=True,
        invariant=True,
        stable=True,
    ):
        if any(
            type(flag) is not bool
            for flag in (revise, abstract, compact, invariant, stable)
        ):
            raise ValueError("boolean policies required")
        independent(fit, calibration, selection)
        base = SpaceGraph(
            fit,
            calibration,
            neighborhood=True,
            shared=True,
            quadratic=True,
            consistent=True,
        )
        self.initial = base.book
        graph, self.trials, self.limited = _evolve(
            base, fit, calibration, selection if revise else (), compact
        )
        self.book, self.links = graph.book, graph.links
        self.global_map, self._chosen = graph.global_map, graph._chosen
        self.concepts = self.rotation_classes = ()
        self.transfers = MappingProxyType({})
        self.rejected = MappingProxyType({})
        self.donor_limit = False
        if abstract and selection:
            from .concepts import discover

            (
                self.concepts,
                self.rotation_classes,
                self.transfers,
                self.rejected,
                self.donor_limit,
            ) = discover(graph, fit, calibration, selection, invariant, stable)

        from .laws import _receipts

        self._law_sources = (
            _receipts(fit, calibration, selection)
            if self.concepts
            else (frozenset(), frozenset())
        )

    def law_space(self, steps=4):
        """Compose directional laws only on explicit request."""
        from .laws import LawHierarchy

        return LawHierarchy(self, steps)

    def _advance(self, src, x):
        if src in self.transfers:
            transfer = self.transfers[src]
            return transfer.target, transfer.apply(x), None
        return super()._advance(src, x)
