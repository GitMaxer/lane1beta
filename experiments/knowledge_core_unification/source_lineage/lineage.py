"""Opt-in source ancestry checks for current UKC01 and UKC02 positive reads.

The caller supplies complete provenance at ingestion. Only the existing
WitnessFabric holds claims. No derived event can outlive a cited revision.
Like IndexedKnowledge this adapter assumes one synchronous, quiescent owner.
"""
from dataclasses import dataclass
from itertools import combinations

from indexed_core import IndexedKnowledge
from knowledge_core import Answer, Evidence, KnowledgeCore
from witness_fabric import Witness

MAX_ROOTS = 16
MAX_PARENTS = 8
MAX_ANCESTORS = 32
MAX_ROWS = 64
MAX_REFS = 64


@dataclass(frozen=True, slots=True)
class _Lineage:
    direct: frozenset[str]
    parents: frozenset[str]
    roots: frozenset[str]
    ancestors: frozenset[str]


@dataclass(frozen=True, slots=True)
class Review:
    """Point-in-time diagnostic. Never a source receipt or an execution permit."""
    answer: Answer
    reason: str
    critical_origins: tuple[str, ...] = ()


def _critical(rows):
    """Return None if unsupported, else origins common to ALL disjoint pairs.

    Removing x invalidates every witness depending on x. A pair survives
    iff its union excludes x. Intersect these unions without constructing a
    copy of the knowledge core or a new candidate set per intervention.
    """
    result = None
    for (group_a, a), (group_b, b) in combinations(rows, 2):
        if group_a == group_b or not a.isdisjoint(b):
            continue
        union = a | b
        result = union if result is None else result & union
        if not result:
            break
    return result


class LineageReader:
    """One local metadata index bound to one authoritative knowledge core."""

    def __init__(self, backend):
        if type(backend) not in (KnowledgeCore, IndexedKnowledge):
            raise TypeError("expected UKC01 or UKC02")
        self._backend = backend
        self._owner = backend.owner if type(backend) is IndexedKnowledge else backend
        self._ledger = self._owner.witnesses
        self._links = {}

    def _check(self):
        if type(self._backend) is IndexedKnowledge and self._backend.owner is not self._owner:
            raise RuntimeError("index owner changed")
        if self._owner.witnesses is not self._ledger:
            raise RuntimeError("source ledger changed")

    def _current(self, scope, event):
        ledger = self._ledger
        pair = ledger.events.get((scope, event))
        if pair is None:
            return None
        row = pair[1]
        if row.active and ledger.latest.get((scope, row.subject, row.witness)) is row:
            return row
        return None

    def _live(self, scope, link):
        return all(self._current(scope, eid) is not None for eid in link.ancestors)

    def observe(self, evidence, *, origins=(), parents=()):
        """Bind immutable root labels and/or exact earlier Witness objects.

        Omitted provenance is allowed for unverified input and cannot later be
        added to the same event. Corrections need a fresh event and metadata.
        """
        self._check()
        if type(evidence) is not Evidence:
            raise TypeError("expected Evidence")
        if (type(origins) is not tuple or len(origins) > MAX_ROOTS or
                any(type(x) is not str or not x.strip() or len(x) > 256 or x != x.strip()
                    for x in origins) or len(set(origins)) != len(origins)):
            raise ValueError("invalid origin set")
        if (type(parents) is not tuple or len(parents) > MAX_PARENTS or
                any(type(p) is not Witness for p in parents) or
                len({p.event for p in parents}) != len(parents)):
            raise ValueError("invalid parent set")
        if evidence.operation == "retract" and (parents or origins):
            raise ValueError("retractions cannot assert support")
        scope = evidence.scope
        key = scope, evidence.event_id
        ledger = self._ledger
        direct = frozenset(origins)
        parent_ids = frozenset(p.event for p in parents)
        for p in parents:
            issued = ledger.events.get((scope, p.event))
            if issued is None or issued[1] is not p:
                raise ValueError("foreign parent")
        if key in ledger.events:
            link = self._links.get(key)
            if link is None or (direct, parent_ids) != (link.direct, link.parents):
                raise ValueError("unbound event or changed provenance")
            # The existing ledger checks the entire event and handles historical replay.
            return self._backend.observe(evidence)

        roots, ancestors = set(direct), set(parent_ids)
        for p in parents:
            prior = self._links.get((scope, p.event))
            if (self._current(scope, p.event) is not p or prior is None or
                    not prior.roots or not self._live(scope, prior)):
                raise ValueError("stale or unbound parent")
            roots.update(prior.roots)
            ancestors.update(prior.ancestors)
        if len(roots) > MAX_ROOTS or len(ancestors) > MAX_ANCESTORS:
            raise ValueError("ancestry cap")
        # A replace cannot cite a branch it will invalidate upon commit.
        for eid in ancestors:
            item = ledger.events[scope, eid][1]
            if (item.subject, item.witness) == (evidence.occurrence, evidence.witness):
                raise ValueError("self-invalidating dependency")
        link = _Lineage(direct, parent_ids, frozenset(roots), frozenset(ancestors))
        row = self._backend.observe(evidence)
        self._links[key] = link
        return row

    def query(self, scope, cues, target_role, *, require_resilient=False):
        """Review every complete proof occurrence. Never combine separate rows."""
        self._check()
        if type(require_resilient) is not bool:
            raise TypeError("expected boolean policy")
        answer = self._backend.query(scope, cues, target_role)
        if answer.status != "observed":
            return Review(answer, "upstream")
        withheld = Answer("insufficient_evidence")
        if not answer.proof or len(answer.proof) > MAX_ROWS:
            return Review(withheld, "proof_limit")
        critical = set()
        for occurrence, refs in answer.proof:
            if len(refs) > MAX_REFS:
                return Review(withheld, "proof_limit")
            rows = []
            missing = stale = False
            for group, witness, rev, eid in refs:
                row = self._current(scope, eid)
                if row is None or (row.subject, row.group, row.witness, row.rev) != (
                        occurrence, group, witness, rev):
                    return Review(withheld, "stale_proof")
                link = self._links.get((scope, eid))
                if link is None or not link.roots:
                    missing = True
                elif not self._live(scope, link):
                    stale = True
                else:
                    rows.append((group, link.roots))
            fragile = _critical(rows)
            if fragile is None:
                reason = "stale_parent" if stale else "missing_origins" if missing else "dependent"
                return Review(withheld, reason)
            critical.update(fragile)
        if critical:
            return Review(withheld if require_resilient else answer, "fragile", tuple(sorted(critical)))
        return Review(answer, "resilient")
