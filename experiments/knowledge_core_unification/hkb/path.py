"""Optional Wave13 P92 candidate adapter. Exact timed claims require two live reads."""

from __future__ import annotations

from dataclasses import dataclass

from .body import KnowledgeBody
from .contract import Query, require


@dataclass(frozen=True)
class PathResult:
    status: str
    candidates: tuple = ()
    middle: str | None = None
    frames: tuple = ()
    execution_permitted: bool = False


class TimedPaths:
    """The pair (scope, context) names one episode for this adapter.

    P92 has no clock. Its immutable index deliberately includes all currently
    asserted positive edge shapes, including single-source candidates. Pin and
    time checks in resolve() remain mandatory. No catalog index crosses the API.
    """

    def __init__(self, body):
        # The Stream B base predates Wave13. No import when the optional path
        # adapter is unused. See README for the pinned overlay test.
        from ..purple_hdvsa_hierarchical_path_v92 import index

        require(type(body) is KnowledgeBody, "HKB owner required")
        self._p = index
        self._body = body
        self._epoch = body._atlas.epoch
        edges = []
        for pin, r in body._active.values():
            if r.present and body._atlas.current(body._owner, pin):
                rel = index.Relation(r.predicate, *body.roles[r.predicate])
                edges.append(
                    index.Edge(
                        r.scope,
                        (r.context,),
                        (),
                        rel,
                        self._entity(r.left),
                        self._entity(r.right),
                    )
                )
        self._index = index.Hierarchical(edges, "hybrid")

    def _entity(self, identity):
        return self._p.Entity(self._body._owner.namespace, identity)

    def resolve(self, first, last):
        """Forward query from A and reverse query from B. Both seek middle X."""
        b, p = self._body, self._p
        if b._atlas.epoch != self._epoch:
            return PathResult("stale")
        q, r = Query.parse(first), Query.parse(last)
        if len(q.orientations) != 1 or len(r.orientations) != 1:
            return PathResult("uncertain")
        a, z = q.orientations[0], r.orientations[0]
        if b._direction(q, a) or b._direction(r, z):
            return PathResult("denied")
        if (q.scope, q.context) != (r.scope, r.context):
            return PathResult("different_episode")
        if (a.from_role, a.to_role) != b.roles[a.predicate] or (
            z.to_role,
            z.from_role,
        ) != b.roles[z.predicate]:
            return PathResult("wrong_direction")
        ask = p.Query(
            q.scope,
            (q.context,),
            (),
            self._entity(a.identity),
            p.Relation(a.predicate, a.from_role, a.to_role),
            p.Relation(z.predicate, z.to_role, z.from_role),
            self._entity(z.identity),
        )
        ids = tuple(entity.identity for entity in self._index.query(ask))
        if q.time >= r.time:
            return PathResult("unordered", ids)
        if not ids:
            return PathResult("unknown")
        if len(ids) > b._deep:
            return PathResult("budget_exhausted")
        x, y = b.read(first), b.read(last)
        for f in (x, y):
            if f.status != "observed":
                return PathResult(f.status, ids)
        if x.identity != y.identity or x.identity not in ids or x.events == y.events:
            return PathResult("unmatched", ids)
        if not b.current(first, x) or not b.current(last, y):
            return PathResult("stale", ids)
        return PathResult("observed", ids, x.identity, (x, y))
