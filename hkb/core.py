"""Finite typed map. No inference writes to the evidence layer."""
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from types import MappingProxyType


def _names(*names):
    if any(type(x) is not str or not x.strip() for x in names):
        raise ValueError("expected nonempty text")


def canonical(record):
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)


def digest(record):
    return sha256(canonical(record).encode()).hexdigest()


@dataclass(frozen=True)
class Role:
    name: str
    domain: str
    target: str
    functional: bool = True

    def __post_init__(self):
        _names(self.name, self.domain, self.target)
        if type(self.functional) is not bool:
            raise ValueError("functional must be bool")


@dataclass(frozen=True)
class Fact:
    key: str
    scope: str
    subject: str
    role: str
    obj: str
    source: str  # independence group, not a row number
    origin: str = "observation"

    def __post_init__(self):
        _names(self.key, self.scope, self.subject, self.role, self.obj, self.source)
        if self.origin != "observation":
            raise ValueError("only external observations can enter the map")


@dataclass(frozen=True)
class Law:
    key: str
    path: tuple[str, ...]
    head: str
    guard: tuple[str, str] | None = None  # functional role of subject, required value
    sources: tuple[str, ...] = ()  # groups used to learn and select this law

    fit_versions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if type(self.fit_versions) is not tuple:
            raise ValueError("invalid version pins")
        for item in self.fit_versions:
            if type(item) is not tuple or len(item) != 2:
                raise ValueError("expected scope and version")
            _names(*item)
        if type(self.path) is not tuple or not 1 <= len(self.path) <= 4:
            raise ValueError("path length must be 1..4")
        if type(self.sources) is not tuple or self.head in self.path:
            raise ValueError("invalid provenance or circular head")
        _names(self.key, self.head, *self.path, *self.sources)
        if self.guard is not None:
            if type(self.guard) is not tuple or len(self.guard) != 2 or self.guard[0] == self.head:
                raise ValueError("invalid or circular guard")
            _names(*self.guard)

    @classmethod
    def load(cls, d):
        if (not isinstance(d["path"], (tuple, list))
                or not isinstance(d.get("sources", ()), (tuple, list))
                or not isinstance(d.get("fit_versions", ()), (tuple, list))
                or any(not isinstance(p, (tuple, list)) for p in d.get("fit_versions", []))
                or (d.get("guard") is not None and not isinstance(d["guard"], (tuple, list)))):
            raise ValueError("expected arrays in law")
        return cls(**{**d, "path": tuple(d["path"]),
                      "guard": None if d.get("guard") is None else tuple(d["guard"]),
                      "sources": tuple(d.get("sources", ())),
                      "fit_versions": tuple(tuple(p) for p in d.get("fit_versions", ()))})


@dataclass(frozen=True, eq=False)
class Map:
    entities: dict[str, str]
    roles: tuple[Role, ...]
    facts: tuple[Fact, ...]
    version: str = field(init=False)

    def __post_init__(self):
        kinds = dict(self.entities)
        for k, v in kinds.items():
            _names(k, v)
        roles = tuple(sorted(self.roles, key=lambda x: x.name))
        facts = tuple(sorted(self.facts, key=lambda x: x.key))
        by_role = {r.name: r for r in roles}
        by_key = {f.key: f for f in facts}
        if len(roles) != len(by_role) or len(facts) != len(by_key):
            raise ValueError("duplicate role or observation key")
        index = defaultdict(list)
        grouped = defaultdict(list)
        for f in facts:
            r = by_role.get(f.role)
            if (not isinstance(f, Fact) or not r or kinds.get(f.subject) != r.domain
                    or kinds.get(f.obj) != r.target):
                raise ValueError(f"ill-typed observation {f.key}")
            index[f.scope, f.subject, f.role].append(f)
            grouped[f.scope].append(vars(f))
        put = object.__setattr__
        put(self, "entities", MappingProxyType(kinds))
        put(self, "roles", roles)
        put(self, "facts", facts)
        put(self, "schema", MappingProxyType(by_role))
        put(self, "records", MappingProxyType(by_key))
        put(self, "index", MappingProxyType({k: tuple(v) for k, v in index.items()}))
        put(self, "scope_versions", MappingProxyType({
            scope: digest([[vars(r) for r in roles], records])
            for scope, records in grouped.items()
        }))
        put(self, "version", digest(self.dump()))

    def dump(self):
        return {"format": "hkb.map.1", "entities": dict(self.entities),
                "roles": [vars(r).copy() for r in self.roles],
                "facts": [vars(f).copy() for f in self.facts]}

    @classmethod
    def load(cls, d):
        if set(d) != {"format", "entities", "roles", "facts"} or d["format"] != "hkb.map.1":
            raise ValueError("unknown map format")
        return cls(d["entities"], tuple(Role(**r) for r in d["roles"]),
                   tuple(Fact(**f) for f in d["facts"]))

    def revise(self, *, retract=(), add=()):
        """Atomic revision. Replacing an observation requires explicit retraction."""
        removed = set(retract)
        if not removed <= self.records.keys():
            raise KeyError("unknown observation")
        return Map(self.entities, self.roles,
                   tuple(f for f in self.facts if f.key not in removed) + tuple(add))

    def lookup(self, scope, subject, role):
        return self.index.get((scope, subject, role), ())

    def check(self, law, subject):
        role = self.schema[law.head]
        current = self.entities[subject]
        if current != role.domain:
            raise ValueError("invalid query type")
        if law.guard:
            condition, value = law.guard
            g = self.schema[condition]
            if not g.functional or g.domain != current or g.target != self.entities[value]:
                raise ValueError("invalid guard type")
        for step in law.path:
            r = self.schema[step]
            if current != r.domain:
                raise ValueError("path does not compose")
            current = r.target
        if current != role.target:
            raise ValueError("head has different target type")


@dataclass(frozen=True)
class Trace:
    snapshot: str
    law: Law
    scope: str
    subject: str
    status: str
    premises: tuple[Fact, ...]
    expected: str | None = None
    observed: tuple[Fact, ...] = ()
    independent: bool = False

    @property
    def dependencies(self):
        return frozenset(f.key for f in self.premises + self.observed)

    def dump(self):
        return asdict(self)


def _clash(facts):
    return len({f.obj for f in facts}) > 1


def inspect(world, law, scope, subject, *, budget=256):
    """Enumerate grounded paths. Budget exhaustion never returns a partial answer."""
    world.check(law, subject)
    if type(budget) is not int or budget < 1:
        raise ValueError("positive proof budget required")

    def record(status, body=(), target=None, witnesses=(), independent=False):
        return Trace(world.version, law, scope, subject, status, body, target,
                     witnesses, independent)

    if any(world.scope_versions.get(key) != pin for key, pin in law.fit_versions):
        return (record("stale_law"),)
    states = [(subject, ())]
    if law.guard:
        guard, value = law.guard
        fs = world.lookup(scope, subject, guard)
        if not fs:
            return (record("unknown_guard"),)
        if _clash(fs):
            return (record("map_conflict", fs),)
        if fs[0].obj != value:
            return (record("inactive", fs),)
        if len(fs) > budget:
            return (record("deferred"),)
        states = [(subject, (f,)) for f in fs]
    for step in law.path:
        new = []
        for obj, body in states:
            fs = world.lookup(scope, obj, step)
            if world.schema[step].functional and _clash(fs):
                return (record("map_conflict", body + fs),)
            for f in fs:
                if len(new) >= budget:
                    return (record("deferred"),)
                new.append((f.obj, body + (f,)))
        if not new:
            return (record("missing_path"),)
        states = new
    head = world.lookup(scope, subject, law.head)
    functional = world.schema[law.head].functional
    if functional and _clash(head):
        return (record("map_conflict", witnesses=head),)
    if functional and len({obj for obj, _ in states}) > 1:
        return tuple(record("path_conflict", body, obj, head) for obj, body in states)
    results = []
    for obj, body in states:
        # Positive set membership is open-world. Another member is no contradiction.
        witnesses = head if functional else tuple(f for f in head if f.obj == obj)
        if not witnesses:
            results.append(record("inferred", body, obj))
            continue
        training = set(law.sources)
        groups = {f.source for f in body}
        independent = not (groups & training) and any(
            f.source not in groups | training for f in witnesses)
        agrees = witnesses[0].obj == obj
        if independent:
            status = "supported" if agrees else "collision"
        else:
            status = "dependent_match" if agrees else "dependent_mismatch"
        results.append(record(status, body, obj, witnesses, independent))
    return tuple(results)


@dataclass(frozen=True)
class Answer:
    status: str
    values: tuple[str, ...]
    traces: tuple[Trace, ...]


def read(world, laws, scope, subject, *, budget=256):
    """Read one relation through competing laws, never last-writer-wins."""
    laws = tuple(laws)
    if len({l.head for l in laws}) != 1 or len({l.key for l in laws}) != len(laws):
        raise ValueError("expected distinct laws for one head")
    traces = tuple(t for l in laws for t in inspect(world, l, scope, subject, budget=budget))
    statuses = {t.status for t in traces}
    for stop in ("stale_law", "map_conflict", "path_conflict", "collision", "dependent_mismatch", "deferred"):
        if stop in statuses:
            return Answer(stop, (), traces)
    values = tuple(sorted({t.expected for t in traces if t.expected is not None}))
    if world.schema[laws[0].head].functional and len(values) > 1:
        return Answer("law_conflict", (), traces)
    if not values:
        return Answer("unknown", (), traces)
    supported = {t.expected for t in traces if t.status == "supported"}
    dependent = {t.expected for t in traces if t.status == "dependent_match"}
    if set(values) <= supported:
        status = "supported"
    elif set(values) <= supported | dependent:
        status = "dependent_match"
    else:
        status = "inferred"
    return Answer(status, values, traces)
