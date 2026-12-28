"""Experimental, immutable identity anchors + sparse contextual role fibres.

Geometry retrieves candidates; it never establishes truth or mutates native wiring.
No role vector copies are stored per occurrence. All metadata stays event-scoped.
"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable, Mapping
import numpy as np


@dataclass(frozen=True)
class Event:
    event_id: str
    context: str
    bindings: tuple[tuple[str, str], ...]  # (role, anchor)
    source: str
    polarity: int = 1
    status: str = "asserted"
    conditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    event: Event
    score: float
    # A match to an assertion is not verification of the assertion.
    evidence: str = "geometric_candidate"


class RelationalFiberConnectome:
    """Anchor-only storage, virtual role coordinates and exact event receipts.

    Role basis: sparse direct sum e_r ⊗ z_i (exact, computed virtually).
    Compact sketch: sum of deterministic signed role permutations (lossy).
    Exact receipts, not sketches, preserve identity, scope and multiplicity.
    """
    def __init__(self, anchors: Mapping[str, Iterable[float]], roles: Iterable[str]):
        self.ids = tuple(sorted(anchors))
        self.roles = tuple(sorted(set(roles)))
        if not self.ids or not self.roles or any(not x for x in (*self.ids, *self.roles)):
            raise ValueError("nonempty anchors and roles required")
        matrix = np.asarray([anchors[x] for x in self.ids], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
            raise ValueError("finite rectangular anchors required")
        # Scale before norm to avoid overflow for large finite input.
        scale = np.max(np.abs(matrix), axis=1)
        if np.any(scale == 0):
            raise ValueError("zero anchor")
        matrix = matrix / scale[:, None]
        matrix = (matrix / np.linalg.norm(matrix, axis=1)[:, None]).astype(np.float32)
        # Backed by immutable bytes: callers cannot re-enable write access.
        self._anchors = np.frombuffer(matrix.tobytes(), dtype=np.float32).reshape(matrix.shape)
        self.dim = matrix.shape[1]
        self._idx = {x: i for i, x in enumerate(self.ids)}
        self._ops = {}
        for role in self.roles:
            seed = int.from_bytes(sha256(role.encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            self._ops[role] = (rng.permutation(self.dim).astype(np.int32),
                               rng.choice([-1, 1], size=self.dim).astype(np.int8))
        self._events: dict[str, Event] = {}
        self._postings: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        self._role_postings: dict[tuple[str, str], set[str]] = defaultdict(set)

    def anchor(self, entity: str) -> np.ndarray:
        return self._anchors[self._idx[entity]]

    def anchor_digest(self) -> str:
        return sha256(self._anchors.tobytes()).hexdigest()

    def bind(self, role: str, entity: str) -> np.ndarray:
        """Invertible compact role view, generated on demand."""
        p, s = self._ops[role]
        return self.anchor(entity)[p] * s

    def unbind(self, role: str, view: np.ndarray) -> np.ndarray:
        p, s = self._ops[role]
        view = np.asarray(view, dtype=np.float32)
        if view.shape != (self.dim,) or not np.isfinite(view).all():
            raise ValueError("invalid view")
        out = np.empty_like(view)
        out[p] = view * s
        return out

    def role_kernel(self, a: tuple[str, str], b: tuple[str, str]) -> float:
        """Inner product in the virtual direct sum, no dense R×D allocation."""
        if a[0] not in self._ops or b[0] not in self._ops:
            raise KeyError("unknown role")
        u, v = self.anchor(a[1]), self.anchor(b[1])
        return float(np.clip(u @ v, -1, 1)) if a[0] == b[0] else 0.0

    def add(self, event: Event) -> None:
        if not isinstance(event, Event) or not all(isinstance(x, str) and x for x in
                (event.event_id, event.context, event.source, event.status)):
            raise ValueError("invalid event metadata")
        if type(event.polarity) is not int or event.polarity not in (-1, 1) or not event.bindings:
            raise ValueError("nonempty bindings and signed polarity required")
        bindings = tuple(sorted(set(tuple(x) for x in event.bindings)))
        conditions = tuple(sorted(set(event.conditions)))
        if any(not isinstance(c, str) or not c for c in conditions):
            raise ValueError("invalid conditions")
        for role, entity in bindings:
            if role not in self._ops or entity not in self._idx:
                raise KeyError((role, entity))
        frozen = Event(event.event_id, event.context, bindings, event.source,
                       event.polarity, event.status, conditions)
        previous = self._events.get(event.event_id)
        if previous is not None:
            if previous != frozen:
                raise ValueError("immutable event ID collision")
            return
        self._events[event.event_id] = frozen
        for role, entity in bindings:
            self._postings[event.context, role, entity].add(event.event_id)
            self._role_postings[event.context, role].add(event.event_id)

    def sketch(self, event_id: str) -> np.ndarray:
        """Lossy role-bound sketch, never used for exact binding or evidence."""
        bindings = self._events[event_id].bindings
        return np.sum([self.bind(r, e) for r, e in bindings], axis=0) / np.sqrt(len(bindings))

    @staticmethod
    def _intersection(sets: list[set[str]]) -> set[str]:
        if not sets:
            return set()
        sets.sort(key=len)
        out = sets[0].copy()
        for other in sets[1:]:
            out.intersection_update(other)
            if not out:
                break
        return out

    @staticmethod
    def _eligible(event: Event, conditions: frozenset[str], statuses: frozenset[str]) -> bool:
        return event.status in statuses and set(event.conditions).issubset(conditions)

    def exact(self, context: str, bindings: Iterable[tuple[str, str]], *,
              conditions: Iterable[str] = (), statuses: Iterable[str] = ("asserted",)
              ) -> tuple[Event, ...]:
        """Retrieve only stored receipts, never infer from proximity."""
        query = tuple(bindings)
        if not context or not query:
            raise ValueError("context and nonempty query required")
        pool = self._intersection([self._postings.get((context, r, e), set()) for r, e in query])
        c, s = frozenset(conditions), frozenset(statuses)
        return tuple(self._events[i] for i in sorted(pool) if self._eligible(self._events[i], c, s))

    def rank(self, context: str, query: Mapping[str, str], *, top_k: int = 8,
             exact_constraints: Iterable[tuple[str, str]] = (),
             conditions: Iterable[str] = (), statuses: Iterable[str] = ("asserted",)
             ) -> tuple[Candidate, ...]:
        """Role-conditioned conjunctive cosine; least matching limb controls score.

        Full scan of eligible role postings (reference implementation, not ANN).
        Multiple fillers per role are supported; fuzzy query uses one per role.
        """
        if not context or not query or type(top_k) is not int or top_k <= 0:
            raise ValueError("context, query and positive top_k required")
        for r, e in query.items():
            if r not in self._ops or e not in self._idx:
                raise KeyError((r, e))
        postings = [self._role_postings.get((context, r), set()) for r in query]
        postings += [self._postings.get((context, r, e), set()) for r, e in exact_constraints]
        pool = self._intersection(postings)
        c, s = frozenset(conditions), frozenset(statuses)
        out = []
        for i in pool:
            event = self._events[i]
            if not self._eligible(event, c, s):
                continue
            score = min(max(self.role_kernel((r, q), (r, e))
                            for rr, e in event.bindings if rr == r)
                        for r, q in query.items())
            out.append(Candidate(event, score))
        return tuple(sorted(out, key=lambda x: (-x.score, x.event.event_id))[:top_k])

    def numeric_payload(self) -> dict[str, int]:
        """Idealized packed bytes; not Python RSS, indexes or persisted file size."""
        occurrences = sum(len(e.bindings) for e in self._events.values())
        # Both alternatives include two uint32 IDs per binding + uint64 event offsets.
        shared = 8 * occurrences + 8 * (len(self._events) + 1)
        ops = sum(p.nbytes + s.nbytes for p, s in self._ops.values())
        return {"anchors": self._anchors.nbytes, "role_operators": ops,
                "occurrences": occurrences, "shared_receipt_index": shared,
                "factorized": self._anchors.nbytes + ops + shared,
                "dense_occurrence_vectors": 4 * self.dim * occurrences + shared}
