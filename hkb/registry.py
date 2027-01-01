"""Uniform descriptions and two-way lookup for three executable law families."""
from dataclasses import asdict, dataclass
from types import MappingProxyType
from .core import digest
from .measurement import Collision, Expansion


@dataclass(frozen=True)
class LawRecord:
    key: str
    conditions: tuple
    operator: tuple
    expected: tuple
    tolerance: tuple
    domain: tuple
    sources: tuple
    version: str
    roles: tuple

    @classmethod
    def path(cls, law):
        stamp = digest(asdict(law))
        guards = (law.guard,) if law.guard else ()
        roles = (*law.path, law.head, *(k for k, _ in guards))
        return cls(stamp, guards, ("compose", law.path), (law.head,), ("exact",),
                   law.fit_versions, law.sources, stamp, roles)

    @classmethod
    def numerical(cls, law):
        op = law.operator
        descriptor = (("expansion", op.base, op.intercept, op.components)
                      if isinstance(op, Expansion) else
                      ("product", op.coefficient, op.unit, op.terms))
        return cls(law.key, law.conditions, descriptor,
                   (law.head, law.unit), ("absolute+ku", law.tolerance, law.coverage),
                   law.domain, law.sources, law.version,
                   (*op.inputs, law.head, *(k for k, _ in law.conditions)))

    @classmethod
    def conditional(cls, frontier, revision, index):
        """Read an issued rule with its real scope, admission state and version."""
        frontier._verify(revision)
        book = frontier.book
        node = book.rules[index]
        terms = tuple((book.view.inputs[j], v) for j, v in node.term)
        roles = tuple(k for path, _ in terms for k in path)
        groups = book.origin.groups.union(*(src.origin.groups for src in frontier.sources))
        return cls(digest([revision.key, index]), terms, ("override", node.parents),
                   (book.view.relation, book.view.classes[node.label]), ("exact",),
                   (frontier.sources[1].origin.scope, revision.decision[index].state),
                   tuple(sorted(groups)), revision.key, roles+(book.view.relation,))


class LawIndex:
    def __init__(self, records):
        records = tuple(records)
        laws, by_role = {}, {}
        for record in records:
            if record.key in laws:
                raise ValueError("duplicate law")
            laws[record.key] = record
            for role in dict.fromkeys(record.roles):
                by_role.setdefault(role, []).append(record.key)
        self.laws = MappingProxyType(laws)
        self._inverse = {k: tuple(v) for k, v in by_role.items()}

    def using(self, role):
        return tuple(self.laws[k] for k in self._inverse.get(role, ()))


class CollisionJournal:
    """Append-only numerical collisions. Keep original snapshots through revisions."""
    def __init__(self):
        self._items, self._by_law, self._by_fact = {}, {}, {}

    def record(self, layer, collision):
        if not isinstance(collision, Collision) or collision != layer.evaluate(
                collision.law, collision.scope, collision.subject, collision.correlations):
            raise ValueError("unverified collision")
        key = collision.key
        if key not in self._items:
            self._items[key] = collision
            self._by_law.setdefault(collision.law.key, []).append(key)
            for fact in collision.evidence:
                self._by_fact.setdefault((collision.snapshot, fact), []).append(key)
        return key

    def for_law(self, law):
        return tuple(self._items[k] for k in self._by_law.get(law.key, ()))

    def for_fact(self, snapshot, fact):
        return tuple(self._items[k] for k in self._by_fact.get((snapshot, fact), ()))
