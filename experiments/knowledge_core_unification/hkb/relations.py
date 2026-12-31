"""HKB-03. A frozen relation space derived from a live, single-owner Atlas.

An axis is an observed (descriptor predicate, landmark identity) link. The
learner sees only sets of these links on the two ends of a training edge.
No inferred relation is written back. No intermediate entity lookup.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType

import numpy as np

from .contract import encode, integer, name, require
from .relation_learning import Pair, distribution, learn

MAX_DEPTH = 4
MAX_DISTANCE = .10
MIN_GAP = .05


@dataclass(frozen=True)
class Inference:
    generation: str
    path: tuple
    status: str
    subject: str | None = None
    choice: str | None = None
    ranking: tuple = ()
    state: tuple = ()
    failed_step: int | None = None
    execution_permitted: bool = False


def _facts(body, location, selected):
    """Check all variants, including conflicts in another chart for this occurrence."""
    from .body import _id, _receipt

    ids = set()
    for predicate in selected:
        for sid in body._members.get((*location, predicate), ()):
            _, row = body._active[sid]
            ids.add(_id(row.scope, row.event))
    require(sum(body._counts[k] for k in ids) <= body._deep, "relation evidence budget")
    receipts, facts = [], []
    for key in sorted(ids):
        view = body._atlas.event(body._owner, key)
        require(view.status == "observed", "negative or disputed relation")
        entries = body._members_of(view)
        require(len(view.variants[0].groups) >= body._minimum, "insufficient corroboration")
        row = entries[0][1]
        require(all(r.partition == row.partition for _, r in entries),
                "mixed occurrence partitions")
        receipts.extend(_receipt(pin) for pin, _ in entries)
        facts.append((row, tuple(sorted(view.variants[0].groups))))
    return facts, tuple(sorted(receipts))


def _catalog(facts, descriptors):
    profiles, examples = defaultdict(set), defaultdict(list)
    partitions, owners = {}, {}
    for row, groups in facts:
        if row.predicate in descriptors:
            profiles[row.left].add((row.predicate, row.right))
            continue
        require(row.partition in ("fit", "validate"), "missing relation partition")
        for group in groups:
            require(owners.setdefault(group, row.partition) == row.partition,
                    "group partition overlap")
        for entity in (row.left, row.right):
            require(partitions.setdefault(entity, row.partition) == row.partition,
                    "endpoint partition overlap")
        examples[row.predicate, row.partition].append((row.left, row.right, groups))

    # Every entity in a labelled example needs separate structural evidence.
    require(partitions.keys() <= profiles.keys(), "missing endpoint description")
    require(all(len(s) <= 64 for s in profiles.values()), "profile budget")
    # Freeze the basis on fit only. Never assign a zero vector to unseen links.
    coordinates = {atom for x, p in partitions.items() if p == "fit" for atom in profiles[x]}
    return profiles, examples, tuple(sorted(coordinates))


def _decision(candidates):
    ranked = tuple(sorted(candidates, key=lambda x: (x[1], x[0]))[:2])
    if not ranked or ranked[0][1] > MAX_DISTANCE:
        return "no_match", None, ranked
    if len(ranked) > 1 and ranked[1][1] - ranked[0][1] < MIN_GAP:
        return "uncertain", None, ranked
    return "inferred", ranked[0][0], ranked


class RelationSpace:
    """Snapshot-bound operators and sparse endpoint descriptions. No answer cache."""

    def __init__(self, body, *, scope, context, time, descriptors, operators, width=512, robust=False):
        self._compile(body, (name(scope), name(context), integer(time)),
                      descriptors, operators, width, None, robust)

    def _compile(self, body, location, descriptors, operators, width, previous, robust):
        require(type(robust) is bool, "robust flag")
        self.robust = robust
        require(type(width) is int and width in (256, 512), "use a 256 or 512 axis budget")
        for family in descriptors, operators:
            require(type(family) is tuple and 1 <= len(family) <= 32
                    and all(name(p) in body.roles for p in family)
                    and len(set(family)) == len(family), "unique declared predicates")
        require(not set(descriptors).intersection(operators), "target leakage into descriptors")
        self._body = body
        self._epoch = body._atlas.epoch
        self._descriptors, self._operators = tuple(sorted(descriptors)), tuple(sorted(operators))
        facts, receipts = _facts(body, location, descriptors + operators)
        self.receipt_count = len(receipts)
        self.audit_bytes = len(encode(receipts))
        profiles, examples, self.axes = _catalog(facts, descriptors)
        n = len(self.axes)
        require(0 < n <= width, "empty or over-budget relation basis")
        self.width = width
        self.location = location
        index = {atom: i for i, atom in enumerate(self.axes)}
        known = {}
        for entity, links in profiles.items():
            if links <= index.keys():
                known[entity] = tuple(sorted(index[t] for t in links))
        self._outside = frozenset(profiles.keys() - known.keys())
        self._profiles = MappingProxyType(known)
        self._entities = tuple(sorted(known))
        # One sparse posting per entity link, never an entity-by-entity matrix.
        lengths = np.array([len(known[x]) for x in self._entities])
        self._rows = np.repeat(np.arange(len(lengths), dtype="<u2"), lengths)
        self._columns = np.array([i for x in self._entities for i in known[x]], dtype="<u2")
        self._sizes = lengths.astype("<u2")
        for array in self._rows, self._columns, self._sizes:
            array.flags.writeable = False
        fits, fingerprints, reused = {}, {}, []
        for op in sorted(operators):
            samples = []
            for part in ("fit", "validate"):
                rows = examples.get((op, part), ())
                require(all(x in known and y in known for x, y, _ in rows),
                        "validation outside fitted basis")
                samples.append([Pair(known[x], known[y], groups) for x, y, groups in rows])
            # Reuse only an identical operator problem, including the validation
            # partition and groups. Provenance is always rebound separately.
            problem = [[(r.source, r.target, r.groups) for r in rows] for rows in samples]
            fingerprints[op] = sha256(encode(problem)).digest()
            if (previous is not None and robust == previous.robust and self.axes == previous.axes
                    and previous._fingerprints[op] == fingerprints[op]):
                fits[op] = previous.fits[op]
                reused.append(op)
            else:
                fits[op] = learn(n, *samples, robust=robust)
        self._fingerprints = MappingProxyType(fingerprints)
        self.reused = tuple(reused)
        self.fits = MappingProxyType(fits)
        # Bind the chart and its source versions. A new owner may regenerate it
        # only by checking the source journal again.
        digest = sha256(encode(["hkb.relations.v1", body._owner.namespace, location, width,
                                self._descriptors, self._operators, self.axes, receipts,
                                body._minimum, {k: body.roles[k] for k in descriptors+operators}]))
        if robust:
            digest.update(b"leave-one-out.v1")
        for predicate, fit in fits.items():
            digest.update(encode([predicate, fit.status]))
            if fit.kernel is not None:
                digest.update(fit.kernel.payload)
        self.generation = digest.hexdigest()
        require(self.current(), "concurrent modification")

    def current(self):
        self._body._atlas._check(self._body._owner)
        return self._body._atlas.epoch == self._epoch

    def receipts(self):
        """Materialize exact receipts on demand without retaining a second journal."""
        require(self.current(), "stale relation space")
        return _facts(self._body, self.location, self._descriptors + self._operators)[1]

    def refresh(self):
        """Return a new snapshot after a write. Never revive stale reads in place."""
        if self.current():
            return self
        other = object.__new__(type(self))
        other._compile(self._body, self.location, self._descriptors,
                       self._operators, self.width, self, self.robust)
        return other

    def allocation(self):
        """Serving bytes only. Report the Atlas and Python container costs separately."""
        return dict(width=self.width, active_axes=len(self.axes), profiles=len(self._entities),
                    outside_basis=len(self._outside), programs=len(self.fits),
                    admitted=sum(f.kernel is not None for f in self.fits.values()),
                    kernel_bytes=sum(len(f.kernel.payload) for f in self.fits.values()
                                     if f.kernel is not None),
                    posting_bytes=sum(a.nbytes for a in (self._columns, self._rows, self._sizes)),
                    catalog_bytes=len(encode([self.axes, self._entities])),
                    digest_bytes=32 * len(self._fingerprints) + len(self.generation),
                    receipt_count=self.receipt_count, receipt_export_bytes=self.audit_bytes)

    def _checked(self, path, subject=None):
        require(type(path) is tuple and 1 <= len(path) <= MAX_DEPTH
                and all(name(op) for op in path), "one to four ordered predicates")
        if not self.current():
            return Inference(self.generation, path, "stale", subject)
        for step, op in enumerate(path, 1):
            fit = self.fits.get(op)
            if fit is None or fit.kernel is None:
                reason = "unknown_relation" if fit is None else fit.status
                return Inference(self.generation, path, reason, subject, failed_step=step)
        return None

    def predict(self, subject, path):
        """Read the entire path in distribution space. Search the catalog once."""
        denied = self._checked(path, name(subject))
        if denied:
            return denied
        if subject not in self._profiles:
            reason = "outside_basis" if subject in self._outside else "unknown_profile"
            return Inference(self.generation, path, reason, subject)
        state = distribution(len(self.axes), self._profiles[subject])
        for step, op in enumerate(path, 1):
            state = self.fits[op].kernel.apply(state)
            if state is None:
                return Inference(self.generation, path, "unsupported", subject, failed_step=step)
        # Total variation = 1 - overlapping mass for unit-normalized profiles.
        mass = np.minimum(state[self._columns], 1. / self._sizes[self._rows])
        distances = np.maximum(0., 1 - np.bincount(self._rows, weights=mass))
        status, choice, ranking = _decision(zip(self._entities, map(float, distances), strict=True))
        return Inference(self.generation, path, status, subject, choice, ranking,
                         tuple(map(float, state)))

    def identify(self, path):
        """Which independently learned operator acts like this ordered product?

        Compare all basis states. Refuse incomplete domains rather than restricting
        the test to the easiest intersection. No hypothesized entity is needed.
        """
        denied = self._checked(path)
        if denied:
            return denied
        require(len(path) >= 2, "composition needs at least two operators")
        if any(not self.fits[p].kernel.covered().all() for p in path):
            return Inference(self.generation, path, "incomplete_basis")
        complete = {op: f.kernel for op, f in self.fits.items()
                    if f.kernel is not None and f.kernel.covered().all()}
        direct = all(k.destinations is not None for k in complete.values())
        if direct:
            image = np.arange(len(self.axes))
            for op in path:
                image = complete[op].destinations[image]
        else:
            matrix = complete[path[0]].dense()
            for op in path[1:]:
                matrix = matrix @ complete[op].dense()
        scores, peaks = [], {}
        for candidate, kernel in complete.items():
            if direct:
                tv = image != kernel.destinations
            else:
                tv = .5 * np.abs(matrix - kernel.dense()).sum(axis=1)
            scores.append((candidate, float(tv.mean())))
            peaks[candidate] = float(tv.max())
        status, choice, ranking = _decision(scores)
        if choice and peaks[choice] > .20:
            status, choice = "local_disagreement", None
        return Inference(self.generation, path, status, choice=choice, ranking=ranking)
