"""Sparse incidence index. References are directional, navigation is bidirectional."""
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from types import MappingProxyType
import json
import zlib

from .core import _names, canonical, digest
from .geometry import anchor


def entity(namespace, external):
    """External is a persistent supplier key, never a display label."""
    _names(namespace, external)
    return digest(["entity/1", namespace, external])


@dataclass(frozen=True)
class Record:
    kind: str
    slots: tuple                  # ordered (role, older record id), may repeat
    sources: tuple                # direct independence groups
    payload: str                  # canonical, immutable JSON


def _index(rows, key):
    groups = defaultdict(list)
    for k, row in rows.items():
        for i in key(row):
            groups[i].append(k)
    return MappingProxyType({i: tuple(sorted(v)) for i, v in groups.items()})


class Builder:
    """Append records, then freeze. Existing snapshots are unaffected."""
    def __init__(self, base=None):
        self.rows = {} if base is None else dict(base.rows)
        self.withdrawn = () if base is None else base.withdrawn

    def _insert(self, key, record):
        if self.rows.setdefault(key, record) != record:
            raise ValueError("conflicting identity")
        return key

    def register(self, namespace, external, kind):
        _names(kind)
        return self._insert(entity(namespace, external), Record(
            "entity", (), (), canonical([namespace, external, kind])))

    def bind(self, kind, slots, payload, sources=()):
        if kind in ("observation", "alias", "schema", "conditional"):
            raise ValueError("use typed import for reserved records")
        return self._bind(kind, slots, payload, sources)

    def _bind(self, kind, slots, payload, sources=()):
        slots = tuple((role, key) for role, key in slots)
        sources = tuple(sorted(set(sources)))
        _names(kind, *sources, *(role for role, _ in slots))
        if kind == "entity" or not slots or any(k not in self.rows for _, k in slots):
            raise ValueError("expected existing participants")
        row = Record(kind, slots, sources, canonical(payload))
        return self._insert(digest(["statement/1", *vars(row).values()]), row)

    def alias(self, namespace, name, target, source):
        _names(namespace, name, source)
        if self.rows[target].kind != "entity":
            raise ValueError("alias target")
        return self._bind("alias", (("target", target),), [namespace, name], [source])

    def ingest(self, world, namespace, laws=()):
        """Index a typed Map and its LawRecords without converting predictions to facts."""
        ids = {x: self.register(namespace, x, t) for x, t in world.entities.items()}
        roles = {r.name: self.register("role/"+namespace, r.name, "role") for r in world.roles}
        for role in world.roles:
            self._bind("schema", [("role", roles[role.name])], vars(role))
        observations = {}
        for f in world.facts:
            parts = (("subject", ids[f.subject]), ("relation", roles[f.role]),
                     ("object", ids[f.obj]))
            observations[f.key] = self._bind("observation", parts,
                                            [f.scope, f.key], (f.source,))
        for law in laws:
            self.bind("law", [(f"role{i}", roles[r]) for i, r in enumerate(law.roles)],
                      asdict(law), law.sources)
        return observations

    def audit(self, decision):
        """Read a U13+ Adjudication. Retain even unassigned original collisions."""
        family = decision.family
        archive = family.archive
        chart = archive.parent.chart
        opening = archive.opening
        root = self.register("validity", chart.key, "law-domain")
        parent = self.bind("parent", [("domain", root)],
                           [chart.law, chart.mode, chart.units, chart.tolerance], chart.origin.groups)
        readings, events, children = {}, {}, {}
        for event in archive.events:
            sample = self.register("intervention/"+opening.key, str(event.index), "sample")
            reading = self.bind("measurement", [("sample", sample)],
                                [event.point, event.observed, chart.units, chart.mode],
                                opening.origin.groups)
            readings[event.index] = reading
            events[event.index] = self.bind("collision", [("observed", reading),
                ("expected", parent)], [event.key, event.predicted, event.delta, event.supported])
        for child in decision.children:
            group = family.groups[child.group]
            slots = [("parent", parent)] + [("explains", events[i]) for i in group]
            children[child.key] = self.bind("child", slots, asdict(child), child.sources)
        return readings, events, children

    def freeze(self):
        return Connectome(self.rows, self.withdrawn)


class Connectome:
    """An immutable-by-interface snapshot. Withdrawals share the original sparse index."""
    def __init__(self, rows, withdrawn=()):
        self.rows = MappingProxyType(dict(rows))
        self.pin = digest(sorted((k, row.payload if row.kind == "entity" else None)
                                 for k, row in rows.items()))
        self.reverse = _index(rows, lambda r: {k for _, k in r.slots})
        self.by_source = _index(rows, lambda r: r.sources)
        self.aliases = _index(rows, lambda r: [r.payload] if r.kind == "alias" else ())
        self.facts = _index(rows, lambda r: [(json.loads(r.payload)[0], r.slots[0][1],
                            r.slots[1][1])] if r.kind == "observation" else ())
        self.withdrawn = frozenset()
        self.blocked = frozenset()
        self._block(withdrawn)
        self._sealed = True

    def __setattr__(self, attr, value):
        if getattr(self, "_sealed", False):
            raise AttributeError("read-only snapshot")
        object.__setattr__(self, attr, value)

    def pack(self):
        """Cold store in insertion order. Rebuild all postings, never persist a cache."""
        body = [[r.kind, r.slots, r.sources, r.payload] for r in self.rows.values()]
        return zlib.compress(canonical(["hkb.sparse/1", body, sorted(self.withdrawn)]).encode())

    @classmethod
    def unpack(cls, data, *, expected):
        """Trusted local checkpoints only. Pin the externally retained snapshot version."""
        version, records, closed = json.loads(zlib.decompress(data))
        if version != "hkb.sparse/1":
            raise ValueError("unknown graph format")
        b = Builder()
        for kind, slots, sources, payload in records:
            value = json.loads(payload)
            if kind == "entity":
                if slots or sources:
                    raise ValueError("corrupt identity")
                b.register(*value)
            else:
                b._bind(kind, slots, value, sources)
        snap = b.freeze().without(*closed)
        if snap.version != expected or len(snap.rows) != len(records):
            raise ValueError("wrong checkpoint")
        return snap

    def _block(self, groups):
        added = set(groups) - self.withdrawn
        self.withdrawn = self.withdrawn.union(added)
        gone = set(self.blocked)
        pending = [k for g in added for k in self.by_source.get(g, ())]
        while pending:
            k = pending.pop()
            if k not in gone:
                gone.add(k)
                pending.extend(self.reverse.get(k, ()))
        self.blocked = frozenset(gone)
        self.version = digest([self.pin, sorted(self.withdrawn)])

    def without(self, *groups):
        _names(*groups)
        clone = object.__new__(type(self))
        clone.__dict__.update(vars(self))
        object.__setattr__(clone, "_sealed", False)
        clone._block(groups)
        clone._sealed = True
        return clone

    def active(self, key):
        return key in self.rows and key not in self.blocked

    def resolve(self, namespace, name):
        matches = self.aliases.get(canonical([namespace, name]), ())
        ids = {self.rows[k].slots[0][1] for k in matches if self.active(k)}
        return next(iter(ids)) if len(ids) == 1 else None

    def address(self, key, width=128):
        if not self.active(key):
            raise KeyError(key)
        return anchor(key, width)

    def lookup(self, scope, subject, role):
        return tuple((self.rows[k].slots[2][1], k)
                     for k in self.facts.get((scope, subject, role), ()) if self.active(k))

    def incident(self, key, slot=None):
        if self.active(key):
            row = self.rows[key]
            for role, peer in row.slots:
                if slot is None or slot == role:
                    yield role, peer
            for peer in self.reverse.get(key, ()):
                if self.active(peer):
                    for role, target in self.rows[peer].slots:
                        if target == key and (slot is None or slot == role):
                            yield role, peer

    def path(self, start, end, budget=128):
        """Budget counts expanded nodes. Reachability is not a logical implication."""
        if not self.active(start) or not self.active(end):
            return ()
        queue, seen = deque([(start,)]), {start}
        while queue and budget > 0:
            route = queue.popleft()
            if route[-1] == end:
                return route
            budget -= 1
            for _, nxt in self.incident(route[-1]):
                if nxt == end:
                    return (*route, nxt)
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((*route, nxt))
        return ()
