"""HKB-06: one owner, distributed observations and independently revisable relations."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256

from .body import _id
from .contract import LABELS, Query, encode, integer, name, require
from .isometry import MAX_PAIRS, Transfer, fit, state, unpack
from .joint import factual
from .relations import MAX_DEPTH, _facts
from .superposition import Memory, address
from .trajectory import Trajectory, _recover_start

VERSION = "hkb.transport.v1"


@dataclass(frozen=True)
class Link:
    predicate: str
    proof: str
    source: tuple
    target: tuple
    train: int
    validate: int
    move: Transfer

    def metadata(self):
        m = self.move
        return (self.predicate, self.proof, self.source, self.target, self.train,
                self.validate, m.width, m.rank, m.radius, m.retained, m.worst, m.axes)


def _examples(body, rows):
    """Deduplicate structural inputs, reject conflicting transitions even across IDs."""
    batches = {"fit": {}, "validate": {}}
    layouts = set()
    for r, _ in rows:
        entries = body._members_of(body._atlas.event(body._owner, _id(r.scope, r.event)))
        packet = (r.before_levels, r.before, r.after_levels, r.after)
        require(r.partition in batches and r.before and r.after and all(
            (v.before_levels, v.before, v.after_levels, v.after) == packet
            for _, v in entries), "incomplete or disputed transition")
        layouts.add((r.before_levels, r.after_levels))
        data = batches[r.partition]
        require(data.setdefault(r.before, r.after) == r.after, "conflicting outcomes")
    require(len(layouts) == 1, "one ordered pair of layouts per transfer")
    require(batches["fit"].keys().isdisjoint(batches["validate"]), "repeated input")
    return layouts.pop(), batches


def _link(memory, op, rows, proof):
    import numpy as np

    (src, dst), batches = _examples(memory.owner, rows)
    require(sum(map(len, batches.values())) <= MAX_PAIRS, "transition budget")

    def matrix(fields):
        return np.asarray([state(f, memory.width) for f in fields])

    train, check = batches["fit"], batches["validate"]
    axes = tuple(tuple(i for i, _ in layout) for layout in (src, dst))
    op_fit = fit(matrix(train), matrix(train.values()), matrix(check), matrix(check.values()),
                 axes=axes)
    return Link(op, proof, src, dst, len(train), len(check), op_fit)


@dataclass(frozen=True)
class RelationMemory:
    """Immutable derived state. Revalidate source pins before reusing a transfer."""
    memory: Memory
    location: tuple
    links: tuple
    denied: tuple
    groups: tuple
    entities: tuple
    generation: str
    _binding: tuple = field(repr=False, compare=False)
    # Public dataclass reconstruction is not an acquisition event. A derived
    # link and its rehashed metadata are not evidence of a source-qualified fit.
    _issued: str = field(default="", init=False, repr=False, compare=False)

    @property
    def theta(self):
        # Reader configuration only. No relation parameters or fact versions.
        m = self.memory
        return sha256(encode([VERSION, m.width, m.seed, m.predicates])).hexdigest()

    def metadata(self):
        return encode([VERSION, self.memory.owner._owner.namespace, self.theta,
                       self.memory.generation, self.location, self.groups, self.entities,
                       self.denied, [link.metadata() for link in self.links]])

    def _digest(self):
        h = sha256(self.metadata())
        for link in self.links:
            h.update(link.move.factors)
        return h.hexdigest()

    def content_current(self):
        try:
            return bool(self._issued and self._issued == self.generation == self._digest())
        except (AttributeError, TypeError, ValueError):
            return False

    def current(self):
        m = self.memory
        owner, atlas, epoch = self._binding
        return (m.owner._owner is owner and m.owner._atlas is atlas and m.epoch == epoch
                and m.current() and m.content_current() and self.content_current())

    @classmethod
    def acquire(cls, memory, location, operators, *, previous=None):
        require(type(memory) is Memory and memory.current() and memory.content_current(),
                "current observation memory required")
        body = memory.owner
        scope, context, time = location
        location = (name(scope), name(context), integer(time))
        require(type(operators) is tuple and 1 <= len(operators) <= 16
                and len(set(operators)) == len(operators)
                and all(name(op) in body.roles and op not in memory.predicates for op in operators),
                "distinct registered relation predicates")
        old = {}
        if previous is not None:
            require(type(previous) is cls and previous.content_current(),
                    "corrupt previous relations")
            old = {link.predicate: link for link in previous.links}
        groups, entities, links, denied = {}, {}, [], []
        for op in sorted(operators):
            try:
                rows, receipts = _facts(body, location, (op,))
            except ValueError as exc:
                denied.append((op, str(exc)))
                continue
            for row, witnesses in rows:
                for group in witnesses:
                    require(groups.setdefault(group, row.partition) == row.partition,
                            "training group overlaps validation")
                for k in (row.left, row.right):
                    require(entities.setdefault(k, row.partition) == row.partition,
                            "training entity overlaps validation")
            proof = sha256(encode([VERSION, memory.width, location, body._owner.namespace,
                                   op, body.roles[op], body._minimum, receipts])).hexdigest()
            if op in old and old[op].proof == proof:
                links.append(old[op])
            else:
                try:
                    links.append(_link(memory, op, rows, proof))
                except ValueError as exc:
                    denied.append((op, str(exc)))
        result = cls(memory, location, tuple(links), tuple(denied), tuple(sorted(groups)),
                     tuple(sorted(entities)), "", (body._owner, body._atlas, memory.epoch))
        result = replace(result, generation=result._digest())
        object.__setattr__(result, "_issued", result.generation)
        require(result.current(), "concurrent change")
        return result

    def refresh(self):
        require(self.content_current(), "corrupt previous relations")
        ops = tuple(x.predicate for x in self.links) + tuple(dict(self.denied))
        return self.acquire(self.memory.refresh(), self.location, ops, previous=self)

    def receipts(self, op):
        require(self.current() and op in {x.predicate for x in self.links}, "unavailable transfer")
        return _facts(self.memory.owner, self.location, (op,))[1]

    def read(self, packet, path, *, inverse=False, plan=None):
        require(type(path) is tuple and 1 <= len(path) <= MAX_DEPTH and all(name(k) for k in path)
                and type(inverse) is bool, "ordered relation path")
        q = Query.parse(packet)
        require(q.levels is not None and len(q.orientations) == 1, "one v2 orientation")
        facts = factual(self.memory.owner, q)

        def finish(status, **kw):
            return Trajectory(status, q, facts, self.generation, self.theta, path, inverse, **kw)

        if not self.current():
            return finish("stale")
        status, field, start = _recover_start(self.memory, self.location, self.groups, q, facts, plan)
        if start is None:
            return finish(status)
        if q.orientations[0].identity in self.entities or facts.evidence.identity in self.entities:
            return finish("entity_overlap")
        z = state(((i, p) for i, _, p in start.rows), self.memory.width)
        layout = tuple((i, level) for i, level, _ in start.rows)
        links = {link.predicate: link for link in self.links}
        for step, op in enumerate(reversed(path) if inverse else path, 1):
            if op not in links:
                reason = "unqualified_relation" if op in dict(self.denied) else "unknown_relation"
                return finish(reason, failed_step=step)
            link = links[op]
            src, dst = (link.target, link.source) if inverse else (link.source, link.target)
            if src != layout:
                return finish("layout_mismatch", failed_step=step)
            z = link.move.apply(z, inverse=inverse)
            if z is None:
                return finish("unsupported", failed_step=step)
            # Check validity at every step. Only dense z drives the next step.
            p = unpack(z, dst)
            if p is None:
                return finish("outside_simplex", failed_step=step)
            layout = dst
        inferred = tuple((LABELS[i], tuple(map(float, w)))
                         for (i, _), w in zip(layout, p, strict=True))
        require(self.current(), "concurrent change")
        inferred_levels=tuple((LABELS[i],level) for i,level in layout)
        return finish("inferred", recovered=field, inferred=inferred, inferred_levels=inferred_levels)
