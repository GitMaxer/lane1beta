"""Detached reference contract for source-scoped contextual fact memory.

This module is an experiment fixture, not a Lane 1 runtime component. It keeps
observed fact witnesses separate, routes by exact entity/relation/context, and
returns no value for unknown, conflicting, or query-leaking evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True)
class FactEvidence:
    source_id: str
    revision: int
    entity_id: str
    relation_id: str
    context_id: str
    value: str
    raw: bytes
    value_span: tuple[int, int]
    split: str

    def __post_init__(self) -> None:
        for field_name in ("source_id", "entity_id", "relation_id", "context_id", "value", "split"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be non-empty")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("revision must be a non-negative integer")
        if type(self.raw) is not bytes:
            raise TypeError("raw source must be exact UTF-8 bytes")
        start, end = self.value_span
        encoded_value = self.value.encode("utf-8")
        if not (0 <= start < end <= len(self.raw)):
            raise ValueError("value span is outside source bytes")
        if self.raw[start:end] != encoded_value or self.raw.count(encoded_value) != 1:
            raise ValueError("value span must identify one exact source occurrence")

    @property
    def source_sha256(self) -> str:
        return sha256(self.raw).hexdigest()


@dataclass(frozen=True)
class QueryEvent:
    """Query input and routing metadata; it intentionally has no answer field."""

    query_id: str
    entity_id: str
    relation_id: str
    context_id: str
    raw: bytes
    split: str

    def __post_init__(self) -> None:
        for field_name in ("query_id", "entity_id", "relation_id", "context_id", "split"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be non-empty")
        if type(self.raw) is not bytes:
            raise TypeError("raw query must be exact UTF-8 bytes")
        if self.raw.count(self.entity_id.encode("utf-8")) != 1:
            raise ValueError("query must contain its entity exactly once")
        if self.raw.count(self.context_id.encode("utf-8")) != 1:
            raise ValueError("query must contain its context exactly once")


@dataclass(frozen=True)
class QueryResult:
    status: str
    value: str | None
    witness_ids: tuple[str, ...]
    witness_revisions: tuple[tuple[str, int], ...]
    reason: str


class ContextualFactLedger:
    """Exact-address evidence ledger with explicit conflict and revocation."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, int], FactEvidence] = {}
        self._current: dict[str, int] = {}
        self._revoked: set[tuple[str, int]] = set()

    @property
    def records(self) -> tuple[FactEvidence, ...]:
        return tuple(self._records[key] for key in sorted(self._records))

    def ingest(self, evidence: FactEvidence) -> None:
        key = (evidence.source_id, evidence.revision)
        if key in self._records:
            raise ValueError("duplicate source revision")
        previous = self._current.get(evidence.source_id)
        if previous is None:
            if evidence.revision != 0:
                raise ValueError("first source revision must be zero")
        elif evidence.revision != previous + 1:
            raise ValueError("source revisions must advance one step at a time")
        self._records[key] = evidence
        self._current[evidence.source_id] = evidence.revision

    def revoke(self, source_id: str, revision: int) -> None:
        key = (source_id, revision)
        if self._current.get(source_id) != revision or key not in self._records:
            raise ValueError("only the current witnessed revision can be revoked")
        if key in self._revoked:
            raise ValueError("source revision is already revoked")
        self._revoked.add(key)

    def query(self, event: QueryEvent) -> QueryResult:
        matches = [
            evidence
            for (source_id, revision), evidence in self._records.items()
            if self._current.get(source_id) == revision
            and (source_id, revision) not in self._revoked
            and evidence.entity_id == event.entity_id
            and evidence.relation_id == event.relation_id
            and evidence.context_id == event.context_id
        ]
        matches.sort(key=lambda evidence: (evidence.source_id, evidence.revision))
        witness_ids = tuple(evidence.source_id for evidence in matches)
        witness_revisions = tuple((evidence.source_id, evidence.revision) for evidence in matches)
        if not matches:
            return QueryResult("unknown", None, (), (), "no_active_exact_context_witness")

        if any(evidence.value.encode("utf-8") in event.raw for evidence in matches):
            return QueryResult("input_leak", None, witness_ids, witness_revisions, "answer_value_occurs_in_query_bytes")

        values = {evidence.value for evidence in matches}
        if len(values) != 1:
            return QueryResult("conflict", None, witness_ids, witness_revisions, "active_witnesses_disagree")
        value = next(iter(values))
        return QueryResult("supported", value, witness_ids, witness_revisions, "one_value_supported_by_active_witnesses")


@dataclass(frozen=True)
class ContextPanel:
    facts: tuple[FactEvidence, ...]
    queries: tuple[QueryEvent, ...]
    # Evaluation-only linkage. Never pass this sidecar to source admission or routing.
    bindings: tuple[tuple[str, str], ...]


ENTITIES = ("Liam", "Nora", "Owen", "Sara")
CONTEXTS = ("dawn", "dusk")
TRAIN_ENTITIES = frozenset(("Liam", "Nora"))
RELATION = "storage_location"
VALUES = {
    ("Liam", "dawn"): "blue box",
    ("Liam", "dusk"): "green drawer",
    ("Nora", "dawn"): "red shelf",
    ("Nora", "dusk"): "gold cabinet",
    ("Owen", "dawn"): "green drawer",
    ("Owen", "dusk"): "blue box",
    ("Sara", "dawn"): "gold cabinet",
    ("Sara", "dusk"): "red shelf",
}


def _fact(entity_id: str, context_id: str) -> FactEvidence:
    value = VALUES[(entity_id, context_id)]
    sentence = f"In the {context_id} scene, the parcel marked {entity_id} is stored in the {value}."
    raw = sentence.encode("utf-8")
    start = raw.index(value.encode("utf-8"))
    split = "train" if entity_id in TRAIN_ENTITIES else "heldout"
    return FactEvidence(
        source_id=f"fact:{entity_id}:{context_id}",
        revision=0,
        entity_id=entity_id,
        relation_id=RELATION,
        context_id=context_id,
        value=value,
        raw=raw,
        value_span=(start, start + len(value.encode("utf-8"))),
        split=split,
    )


def _query(entity_id: str, context_id: str, wrapper: int) -> QueryEvent:
    if wrapper == 0:
        prompt = f"Where is the parcel marked {entity_id} in the {context_id} scene?"
    elif wrapper == 1:
        prompt = f"State the storage location for parcel {entity_id} under the {context_id} condition."
    else:
        raise ValueError("unknown query wrapper")
    split = "train" if entity_id in TRAIN_ENTITIES else "heldout"
    return QueryEvent(
        query_id=f"query:{entity_id}:{context_id}:w{wrapper}",
        entity_id=entity_id,
        relation_id=RELATION,
        context_id=context_id,
        raw=prompt.encode("utf-8"),
        split=split,
    )


def panel() -> ContextPanel:
    facts = tuple(_fact(entity, context) for entity in ENTITIES for context in CONTEXTS)
    queries = tuple(_query(entity, context, wrapper) for entity in ENTITIES for context in CONTEXTS for wrapper in (0, 1))
    fact_by_key = {(fact.entity_id, fact.context_id): fact for fact in facts}
    bindings = tuple(
        (query.query_id, fact_by_key[(query.entity_id, query.context_id)].source_id)
        for query in queries
    )
    result = ContextPanel(facts, queries, bindings)
    audit_panel(result)
    return result


def teacher_inventory(value_panel: ContextPanel) -> dict[str, str]:
    """Evaluation sidecar only; exclude it from every native input/route call."""
    facts = {fact.source_id: fact for fact in value_panel.facts}
    return {
        query_id: facts[source_id].value
        for query_id, source_id in value_panel.bindings
    }


def audit_panel(value_panel: ContextPanel) -> None:
    if len(value_panel.facts) != 8 or len(value_panel.queries) != 16:
        raise ValueError("fixed 8-fact / 16-query panel required")
    if len({fact.source_id for fact in value_panel.facts}) != len(value_panel.facts):
        raise ValueError("duplicate source witness identity")
    if len({query.query_id for query in value_panel.queries}) != len(value_panel.queries):
        raise ValueError("duplicate query identity")
    if len(value_panel.bindings) != len(value_panel.queries):
        raise ValueError("every query needs one evaluation-only binding")
    facts = {(fact.entity_id, fact.context_id): fact for fact in value_panel.facts}
    if set(facts) != {(entity, context) for entity in ENTITIES for context in CONTEXTS}:
        raise ValueError("entity/context coverage changed")
    if any(facts[(entity, "dawn")].value == facts[(entity, "dusk")].value for entity in ENTITIES):
        raise ValueError("same entity must have different values across contexts")
    for query in value_panel.queries:
        for fact in value_panel.facts:
            if fact.value.encode("utf-8") in query.raw:
                raise ValueError(f"query contains an answer value: {query.query_id}")
    expected_ids = {fact.source_id for fact in value_panel.facts}
    if {source_id for _, source_id in value_panel.bindings} != expected_ids:
        raise ValueError("evaluation bindings do not cover the source panel")
