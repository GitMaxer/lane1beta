"""Detached, bounded bitemporal source journal over native replay and V586.

Logical claims are caller-attested metadata. Values are hashes of the actual
native stored target-token sequence, never supplied answer text. A historical
projection is not a live receipt. A live result only filters exact V586 hits;
it cannot return token values, introduce IDs, write neural state, or authorize
execution. Exclusive quiescent ownership required; no persisted reload,
concurrent writers, source authentication or factual truth inference.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import secrets

from ziwago.memory.hippocampus import Hippocampus, _chronology_conflicts, _chronology_key, _episode_chronology
from ziwago.organism.trainer_handoff import data_sha256
from .memory import EpisodeVersion
from .native_dht_version_window import QueryReceipt, VersionedExactDHT
from .versioned_routes import NativeVersionBinding, capture_native_version_binding

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_MAX_CLOCK = (1 << 63) - 1
_MAX_ROWS = 4096
_MAX_BATCH = 32
_MAX_SOURCES = 32
_MAX_REPLAY_ROWS = 9600
_MAX_TARGETS = 4096
_STOCK_ADDRESS_CHECK = Hippocampus.check_language_owner_addresses


def _sha(x):
    return type(x) is str and _SHA.fullmatch(x) is not None


def _name(x):
    return type(x) is str and 0 < len(x) <= 256 and bool(x.strip()) and all(ord(c) >= 32 and ord(c) != 127 and not 0xD800 <= ord(c) <= 0xDFFF for c in x)


def _key(x):
    return type(x) is tuple and len(x) == 3 and all(_name(v) for v in x)


def _clock(x):
    return type(x) is int and 0 <= x <= _MAX_CLOCK


def _bound(x, hi, label):
    if type(x) is not int or not 1 <= x <= hi:
        raise ValueError("journal " + label + " budget")
    return x


@dataclass(frozen=True, slots=True)
class Claim:
    key: tuple[str, str, str]
    source: str
    valid_from: int
    valid_to: int | None
    operation: str
    previous: str | None
    native_episode_id: int
    source_sha256: str

    def __post_init__(self):
        if not (_key(self.key) and _name(self.source) and _clock(self.valid_from)
                and (self.valid_to is None or (_clock(self.valid_to) and self.valid_to > self.valid_from))
                and type(self.operation) is str and self.operation in ("assert", "retract")
                and (self.previous is None or _sha(self.previous))
                and _clock(self.native_episode_id) and _sha(self.source_sha256)):
            raise ValueError("invalid journal claim")


@dataclass(frozen=True, slots=True)
class JournalRow:
    claim: Claim
    transaction: int
    version_sha256: str
    binding: NativeVersionBinding
    value_sha256: str | None
    evidence_receipt_sha256: str
    observed_previous_tick: int | None


@dataclass(frozen=True, slots=True)
class Projection:
    key: tuple[str, str, str]
    valid_at: int
    known_at: int
    journal_head: str
    status: str
    versions: tuple[str, ...]
    value_sha256: str | None
    execution_permitted: bool = False


@dataclass(frozen=True, slots=True)
class Eligibility:
    projection: Projection
    dht_revision: str
    query_receipt_sha256: str
    status: str
    eligible_ids: tuple[int, ...]
    unavailable_versions: tuple[str, ...]
    receipt_sha256: str
    execution_permitted: bool = False


@dataclass(frozen=True, slots=True)
class JournalAudit:
    genesis: str
    head: str
    transactions: int
    rows: tuple[JournalRow, ...]
    execution_permitted: bool = False


def verify_audit(audit, *, expected_head):
    """Verify data-only append chain against independently pinned head.

    Not a signature, source authentication, owner restore or live admission.
    Without the independently trusted head, a history can be fabricated.
    """
    if (type(audit) is not JournalAudit or audit.execution_permitted is not False
            or not _sha(audit.genesis) or not _sha(audit.head)
            or not _sha(expected_head) or audit.head != expected_head
            or not _clock(audit.transactions) or type(audit.rows) is not tuple
            or len(audit.rows) > _MAX_ROWS):
        raise ValueError("journal invalid audit manifest/head")
    head = audit.genesis
    heads = {}
    used = set()
    i = 0
    tx = 0
    while i < len(audit.rows):
        tx += 1
        pending = []
        streams = set()
        while i < len(audit.rows):
            row = audit.rows[i]
            if type(row) is not JournalRow or not _clock(row.transaction):
                raise ValueError("journal invalid audit row")
            if row.transaction != tx:
                break
            c = row.claim
            b = row.binding
            if (type(c) is not Claim or type(b) is not NativeVersionBinding
                    or not _sha(row.evidence_receipt_sha256)
                    or not _sha(row.version_sha256) or not _sha(b.owner_sha256)
                    or b.version_id != row.version_sha256 or b.native_episode_id != c.native_episode_id
                    or b.source_sha256 != c.source_sha256 or b.trajectory_id != c.source
                    or not _clock(b.observed_step) or not _clock(b.observed_tick)
                    or (row.observed_previous_tick is not None and
                        (not _clock(row.observed_previous_tick) or row.observed_previous_tick >= b.observed_tick))
                    or (b.observed_step == 0) != (row.observed_previous_tick is None)
                    or (c.operation == "assert" and not _sha(row.value_sha256))
                    or (c.operation == "retract" and row.value_sha256 is not None)):
                raise ValueError("journal invalid audit binding")
            stream = c.key, c.source
            version = data_sha256(("lane.claim.v1", head, tx, asdict(c), row.evidence_receipt_sha256))
            if (row.version_sha256 != version or stream in streams
                    or heads.get(stream) != c.previous or c.native_episode_id in used
                    or (c.operation == "retract" and c.previous is None)):
                raise ValueError("journal invalid audit chain")
            streams.add(stream)
            heads[stream] = version
            used.add(c.native_episode_id)
            pending.append(row)
            i += 1
            if len(pending) > _MAX_BATCH or sum(k == c.key for k, _ in heads) > _MAX_SOURCES:
                raise ValueError("journal audit budget")
        if not pending:
            raise ValueError("journal missing transaction")
        head = data_sha256(("lane.journal.commit.v1", head, tx, tuple(asdict(r) for r in pending)))
    if tx != audit.transactions or head != expected_head:
        raise ValueError("journal audit chain digest mismatch")
    NativeKnowledgeJournal._check_history_lineage(audit.rows)
    return True


class NativeKnowledgeJournal:
    """One local journal, bound for life to the same hippocampus and window.

    A source is an explicitly attested stable stream (native trajectory_id).
    A new source content SHA may appear in that stream. Its chain is private
    to one directed key. Interval overlays use latest transaction *within*
    each source, never latest source globally. Retraction is negative evidence
    for its own interval, not deletion or forgetting of recorded history.
    """
    __slots__ = ("_hip", "_dht", "_window", "_rows", "_heads", "_used",
                 "_transactions", "_genesis", "_head", "_max_rows", "_max_batch", "_max_sources")

    def __init__(self, hippocampus, window, *, expected_revision, quiescent=False,
                 max_rows=1024, max_batch=16, max_sources_per_key=16):
        self._max_rows = _bound(max_rows, _MAX_ROWS, "rows")
        self._max_batch = _bound(max_batch, _MAX_BATCH, "batch")
        self._max_sources = _bound(max_sources_per_key, _MAX_SOURCES, "sources")
        if (quiescent is not True or type(hippocampus) is not Hippocampus
                or type(window) is not VersionedExactDHT
                or not window.current(hippocampus.vsa_dht, expected_revision)):
            raise ValueError("journal requires same quiescent native owner/window")
        self._hip = hippocampus
        self._dht = hippocampus.vsa_dht
        self._window = window
        self._rows = ()
        self._heads = {}
        self._used = frozenset()
        self._transactions = 0
        self._head = self._genesis = data_sha256(("lane.knowledge.journal.v1", secrets.token_hex(32), expected_revision))
        self._check_live(expected_revision)

    @property
    def head(self):
        return self._head

    @property
    def transaction(self):
        return self._transactions

    @property
    def rows(self):
        return self._rows

    def audit(self, *, expected_head):
        """Data-only provenance and digests, even after live window closes."""
        self._check_head(expected_head)
        result = JournalAudit(self._genesis, self._head, self._transactions, self._rows)
        verify_audit(result, expected_head=expected_head)
        return result

    def _check_head(self, expected_head):
        if not _sha(expected_head) or expected_head != self._head:
            raise ValueError("journal stale/wrong head")

    def _check_live(self, revision):
        if (self._hip.vsa_dht is not self._dht
                or type(self._hip) is not Hippocampus
                or getattr(getattr(self._hip, "check_language_owner_addresses", None), "__func__", None) is not _STOCK_ADDRESS_CHECK
                or self._dht.n_shards != 4
                or not self._window.current(self._dht, revision)):
            raise ValueError("journal stale/wrong native window")
        if type(self._hip.episodes) is not list or len(self._hip.episodes) > _MAX_REPLAY_ROWS:
            raise ValueError("journal native replay scan budget/schema")

    def _binding(self, claim, version, tx):
        # Bound target length before hashing the native replay payload.
        # The existing validator additionally counts decimal string aliases;
        # this stock native replay scan alone is not the ownership proof.
        matches = [e for e in self._hip.episodes
                   if type(e) is tuple and len(e) > 5 and isinstance(e[5], dict)
                   and type(e[5].get("dht_episode_id")) is int
                   and e[5]["dht_episode_id"] == claim.native_episode_id]
        if len(matches) != 1:
            raise ValueError("journal missing or contested canonical owner")
        targets = matches[0][5].get("target_ids")
        if type(targets) is not list or not 1 <= len(targets) <= _MAX_TARGETS:
            raise ValueError("journal target budget/schema")
        # Reuse the already-existing stricter native replay-owner/chronology
        # and four-address validator; V586 alone only qualifies DHT contents.
        row = EpisodeVersion(claim.key, version, str(claim.native_episode_id),
                             claim.source_sha256, claim.valid_from, claim.valid_to,
                             tx, claim.previous)
        binding = capture_native_version_binding(self._hip, row)
        if binding.trajectory_id != claim.source:
            raise ValueError("journal source differs from native trajectory")
        chronology = _episode_chronology(matches[0])
        if chronology is None:
            raise ValueError("journal missing observed chronology")
        value = data_sha256(tuple(targets)) if claim.operation == "assert" else None
        return binding, value, chronology["previous_tick"]

    @staticmethod
    def _check_history_lineage(rows):
        # Native validation covers resident replay chronology. Preserve that
        # constraint across replay/DHT eviction in the append-only journal.
        observed = [{"source_sha256":r.binding.source_sha256,
                     "trajectory_id":r.binding.trajectory_id,
                     "step":r.binding.observed_step, "tick":r.binding.observed_tick,
                     "previous_tick":r.observed_previous_tick} for r in rows]
        keys = {_chronology_key(r) for r in observed}
        if len(keys) != len(observed) or _chronology_conflicts(observed):
            raise ValueError("journal duplicate or contested historical chronology")

    def commit(self, items, *, expected_head, expected_revision):
        """Atomic batch of (Claim, original self-query, exact QueryReceipt).

        Distinct (key, source) streams per transaction; each prior must be
        its actual latest head. One observed native episode can be consumed
        once. All evidence validated before installing the new immutable log.
        """
        self._check_head(expected_head)
        self._check_live(expected_revision)
        if (type(items) is not tuple or not 1 <= len(items) <= self._max_batch
                or len(self._rows) + len(items) > self._max_rows):
            raise ValueError("journal batch/history budget")
        tx = self._transactions + 1
        pending = []
        heads = self._heads.copy()
        used = set(self._used)
        seen = set()
        for item in items:
            if type(item) is not tuple or len(item) != 3 or type(item[0]) is not Claim:
                raise ValueError("journal canonical batch item")
            claim, query, receipt = item
            stream = (claim.key, claim.source)
            if stream in seen or heads.get(stream) != claim.previous:
                raise ValueError("journal stale/duplicate source predecessor")
            if claim.operation == "retract" and claim.previous is None:
                raise ValueError("journal withdrawal requires previous version")
            seen.add(stream)
            if claim.native_episode_id in used:
                raise ValueError("journal consumed native observation")
            used.add(claim.native_episode_id)
            source_code = self._dht.episode_slot_codes.get(claim.native_episode_id)
            if source_code is None or type(query) is not tuple or query != source_code:
                raise ValueError("journal exact original native source query required")
            if type(receipt) is not QueryReceipt or receipt.revision != expected_revision:
                raise ValueError("journal current source receipt required")
            self._window.validate_receipt(self._dht, query, receipt)
            if claim.native_episode_id not in {h[0] for h in receipt.hits}:
                raise ValueError("journal native observation not in exact receipt")
            version = data_sha256(("lane.claim.v1", expected_head, tx, asdict(claim),
                                   receipt.receipt_sha256))
            binding, value, prev_tick = self._binding(claim, version, tx)
            pending.append(JournalRow(claim, tx, version, binding, value, receipt.receipt_sha256, prev_tick))
            heads[stream] = version
            if sum(k == claim.key for k, _ in heads) > self._max_sources:
                raise ValueError("journal source budget")
        self._check_history_lineage(self._rows + tuple(pending))
        self._check_live(expected_revision)
        # Recheck native replay payloads as well as DHT before installation.
        for r in pending:
            if self._binding(r.claim, r.version_sha256, tx) != (r.binding, r.value_sha256, r.observed_previous_tick):
                raise ValueError("journal changed native evidence")
        self._check_live(expected_revision)
        self._check_head(expected_head)
        head = data_sha256(("lane.journal.commit.v1", expected_head, tx,
                            tuple(asdict(r) for r in pending)))
        self._rows, self._heads, self._used, self._transactions, self._head = (
            self._rows + tuple(pending), heads, frozenset(used), tx, head)
        return tuple(pending)

    def _active(self, key, valid_at, known_at):
        if not _key(key) or not _clock(valid_at) or not _clock(known_at) or known_at > self._transactions:
            raise ValueError("journal invalid temporal query")
        selected = {}
        # Reverse scan: newest covering interval per source. A tombstone
        # occupies its interval, so an unavailable new row cannot revive old.
        for r in reversed(self._rows):
            c = r.claim
            if (r.transaction <= known_at and c.key == key and c.source not in selected
                    and c.valid_from <= valid_at and (c.valid_to is None or valid_at < c.valid_to)):
                selected[c.source] = r
        return tuple(selected[s] for s in sorted(selected))

    def project(self, key, *, valid_at, known_at, expected_head):
        """Historical metadata only; does not inspect or claim live evidence."""
        self._check_head(expected_head)
        active = self._active(key, valid_at, known_at)
        values = {r.value_sha256 for r in active if r.claim.operation == "assert"}
        status = ("unknown" if not active else "withdrawn" if not values else
                  "conflict" if len(values) > 1 else "agreement")
        return Projection(key, valid_at, known_at, self._head, status,
                          tuple(r.version_sha256 for r in active),
                          next(iter(values)) if status == "agreement" else None)

    def qualify(self, key, query, receipt, *, valid_at, expected_head, expected_revision):
        """Current-transaction diagnostic eligibility, never historical routing.

        For agreement, every active row (including withdrawals) must still
        have its original native ownership/binding; every positive source
        must also be present in the caller's exact query. Missing evidence
        produces abstention, never older fallback or fabricated IDs.
        """
        self._check_head(expected_head)
        self._check_live(expected_revision)
        if type(receipt) is not QueryReceipt or receipt.revision != expected_revision:
            raise ValueError("journal current query receipt required")
        self._window.validate_receipt(self._dht, query, receipt)
        p = self.project(key, valid_at=valid_at, known_at=self._transactions,
                         expected_head=expected_head)
        active = self._active(key, valid_at, self._transactions)
        missing = []
        for r in active:
            try:
                same = self._binding(r.claim, r.version_sha256, r.transaction) == (r.binding, r.value_sha256, r.observed_previous_tick)
            except (ValueError, TypeError, RuntimeError, IndexError, KeyError, OverflowError, StopIteration, AttributeError):
                same = False
            if not same:
                missing.append(r.version_sha256)
        self._check_live(expected_revision)
        self._check_head(expected_head)
        required = {r.claim.native_episode_id for r in active if r.claim.operation == "assert"}
        hits = tuple(h[0] for h in receipt.hits)
        status = p.status
        ids = ()
        if missing:
            status = "binding_unavailable"
        elif p.status == "agreement":
            if required <= set(hits):
                status = "eligible_agreement"
                ids = tuple(e for e in hits if e in required)
            else:
                status = "not_recalled"
        digest = data_sha256(("lane.knowledge.eligibility.v1", asdict(p), expected_revision,
                              receipt.receipt_sha256, status, ids, tuple(missing)))
        return Eligibility(p, expected_revision, receipt.receipt_sha256,
                           status, ids, tuple(missing), digest)

    def validate_eligibility(self, query, receipt, result):
        if type(result) is not Eligibility or result.execution_permitted is not False:
            raise ValueError("journal invalid eligibility")
        if self.qualify(result.projection.key, query, receipt, valid_at=result.projection.valid_at,
                        expected_head=result.projection.journal_head,
                        expected_revision=result.dht_revision) != result:
            raise ValueError("journal modified/stale eligibility")
        return True
