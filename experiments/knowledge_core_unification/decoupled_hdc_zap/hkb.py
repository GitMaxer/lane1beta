"""Experimental, bounded HKB with distinct immutable contextual hypotheses.

Zone selection controls reading and acquiring knowledge, never its geometry.
A read returns separate resonances with original fields and payloads rather
than an averaged value. This is a per-record associative research bank; it is
not the native Walsh-superposed HKB, nor a claim about native capacity.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from collections.abc import Sequence

import numpy as np

from .geometry import Knowledge, GeometryComposer, ROLES
from .zap import (Activation, ZoneSelection, ZoneActivationPattern, current_receipt,
                  _frozen, _unit, _integer)


@dataclass(frozen=True)
class AcquisitionEvidence:
    """Evidence must arise outside the bank from the actual source event.

    Positive flags are declarations by the caller, not proof inferred by this
    NumPy store. Native bridges must obtain them from independent observations.
    """
    event_id: str
    observed_zone: int
    confidence: float = 1.0
    observed: bool = True
    local: bool = True
    protection_passed: bool = True

    def __post_init__(self):
        object.__setattr__(self, "confidence", _unit(self.confidence, "confidence"))
        object.__setattr__(self, "observed_zone", _integer(self.observed_zone, "observed zone"))


@dataclass(frozen=True)
class AcquisitionResult:
    accepted: bool
    status: str
    record_id: str | None
    digest_before: str
    digest_after: str

    def __bool__(self):
        return self.accepted


@dataclass(frozen=True, eq=False)
class Hypothesis:
    zone: int
    record_id: str
    hypothesis_id: str
    knowledge: Knowledge
    payload: np.ndarray
    protected: bool
    event_id: str | None
    parent_id: str | None

    @property
    def nbytes(self):
        return int(self.knowledge.nbytes + self.payload.nbytes)


@dataclass(frozen=True, eq=False)
class Resonance:
    hypothesis: Hypothesis
    zone_weight: float
    field_scores: tuple[float | None, ...]
    geometry_score: float
    operator_score: float | None
    score: float

    @property
    def payload(self):
        return self.hypothesis.payload

    @property
    def knowledge(self):
        return self.hypothesis.knowledge

    @property
    def record_id(self):
        return self.hypothesis.record_id

    @property
    def hypothesis_id(self):
        return self.hypothesis.hypothesis_id

    @property
    def zone(self):
        return self.hypothesis.zone


@dataclass(frozen=True, eq=False)
class Recall(Sequence):
    resonances: tuple[Resonance, ...]
    zones_read: tuple[int, ...]
    records_scored: int
    active_fields: tuple[int, ...]
    operator_calls: int
    active_pairs: int
    fft_forward_calls: int
    fft_inverse_calls: int
    array_bytes_read: int

    def __iter__(self):
        return iter(self.resonances)

    def __len__(self):
        return len(self.resonances)

    def __getitem__(self, index):
        return self.resonances[index]


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm <= 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / norm, -1.0, 1.0))


def _field_mask(active, weights):
    weight = np.asarray(weights if weights is not None else (1.0,) * len(ROLES), dtype=np.float64)
    if (weight.shape != (len(ROLES),) or not np.isfinite(weight).all()
            or np.any(weight < 0) or np.any(weight > 1)):
        raise ValueError("one finite field weight in [0,1] is required per role")
    if active is None:
        indices = tuple(range(len(ROLES)))
    else:
        active = tuple(active)
        if len(active) == len(ROLES) and all(isinstance(a, (bool, np.bool_)) for a in active):
            indices = tuple(i for i, a in enumerate(active) if a)
        else:
            indices = tuple(ROLES.index(a) if isinstance(a, str) else _integer(a, "field") for a in active)
        if len(indices) != len(set(indices)) or any(not 0 <= i < len(ROLES) for i in indices):
            raise ValueError("invalid active field indices")
    return tuple(i for i in sorted(indices) if weight[i] > 0), tuple(float(w) for w in weight)


class HypothesisBank:
    """Experimental memory pages with bounded record count per physical zone.

    All records occupy the same FP32 payload width. Canonical h is preserved
    separately. Pages refuse new records at capacity; no silent eviction,
    compression of incompatible contexts, or destructive learning is possible.
    A revision appends a hypothesis linked to its parent, leaving old experience
    available. Arbitration or retirement is a later separately qualified policy.
    """

    def __init__(self, zones, capacity_per_zone, value_width=256, composer=None,
                 *, min_evidence=0.85, min_energy=0.25, operator_weight=0.5,
                 activation_policy=None):
        self.zones = _integer(zones, "zones")
        self.capacity_per_zone = _integer(capacity_per_zone, "capacity_per_zone")
        self.value_width = _integer(value_width, "value_width")
        if min(self.zones, self.capacity_per_zone, self.value_width) <= 0:
            raise ValueError("positive bank dimensions required")
        if composer is not None and not isinstance(composer, GeometryComposer):
            raise ValueError("composer must be an experimental GeometryComposer")
        self.composer = composer
        self.min_evidence = _unit(min_evidence, "min_evidence")
        self.min_energy = _unit(min_energy, "min_energy")
        self.operator_weight = _unit(operator_weight, "operator_weight")
        self._pages = tuple({} for _ in range(self.zones))
        self._event_writes = set()
        self._bootstrap_sealed = False
        self._layout = None
        if activation_policy is not None and not isinstance(activation_policy, ZoneActivationPattern):
            raise ValueError("activation_policy must be a ZoneActivationPattern")
        if activation_policy is not None and activation_policy.zones != self.zones:
            raise ValueError("activation policy zone mismatch")
        # Explicit binding preferred; otherwise first accepted online record
        # binds this bank to its issuing controller for all subsequent writes.
        self._owner = None if activation_policy is None else activation_policy._owner

    def _all(self):
        return (r for page in self._pages for r in page.values())

    @property
    def records(self):
        return tuple(self._all())

    @property
    def record_count(self):
        return sum(len(page) for page in self._pages)

    @property
    def key_bytes(self):
        return sum(r.knowledge.nbytes for r in self._all())

    @property
    def value_bytes(self):
        return sum(r.payload.nbytes for r in self._all())

    @property
    def payload_bytes(self):
        """Actual array bytes only; Python metadata and temporary read work excluded."""
        return self.key_bytes + self.value_bytes

    @property
    def digest(self):
        """Fingerprint of retained records and immutable provenance."""
        digest = hashlib.sha256(b"decoupled-hkb-records-v1")
        digest.update(str((self.zones, self.capacity_per_zone, self.value_width)).encode("ascii"))
        for r in self._all():
            digest.update(r.record_id.encode("ascii"))
            digest.update(b"1" if r.protected else b"0")
            digest.update((r.event_id or "").encode("utf-8"))
            digest.update((r.parent_id or "").encode("utf-8"))
        return digest.hexdigest()

    def zone_count(self, zone):
        z = _integer(zone, "zone")
        if not 0 <= z < self.zones:
            raise ValueError("zone out of range")
        return len(self._pages[z])

    def seal_bootstrap(self):
        self._bootstrap_sealed = True

    def _validate_key(self, knowledge):
        if not isinstance(knowledge, Knowledge):
            raise ValueError("immutable canonical Knowledge required")
        if self._layout is not None and knowledge.layout != self._layout:
            raise ValueError("knowledge layout mismatch")
        if self.composer is not None and self.composer.layout != knowledge.layout:
            raise ValueError("knowledge/composer layout mismatch")

    def _reject(self, before, status, record_id=None):
        return AcquisitionResult(False, status, record_id, before, self.digest)

    def _insert(self, zone, knowledge, value, hypothesis_id, protected, event_id,
                parent_id, before, status):
        z = _integer(zone, "zone")
        if not 0 <= z < self.zones:
            return self._reject(before, "zone_out_of_range")
        self._validate_key(knowledge)
        if not isinstance(hypothesis_id, str) or not hypothesis_id:
            raise ValueError("nonempty hypothesis_id required")
        payload = np.asarray(value, dtype=np.float32)
        if payload.shape != (self.value_width,) or not np.isfinite(payload).all():
            raise ValueError("invalid payload shape or nonfinite value")
        payload = _frozen(payload)
        page = self._pages[z]
        if parent_id is not None and not any(r.record_id == parent_id for r in page.values()):
            return self._reject(before, "nonlocal_or_unknown_parent")
        if hypothesis_id in page:
            old = page[hypothesis_id]
            identical = old.knowledge.identity == knowledge.identity and np.array_equal(old.payload, payload)
            return self._reject(before, "duplicate" if identical else "would_overwrite", old.record_id)
        if len(page) >= self.capacity_per_zone:
            return self._reject(before, "capacity_protected")
        digest = hashlib.sha256(b"decoupled-hkb-hypothesis-v1")
        for part in (str(z), hypothesis_id, knowledge.identity, parent_id or ""):
            b = part.encode("utf-8")
            digest.update(len(b).to_bytes(8, "little"))
            digest.update(b)
        digest.update(payload.tobytes())
        record_id = digest.hexdigest()
        page[hypothesis_id] = Hypothesis(z, record_id, hypothesis_id,
                                         knowledge, payload, bool(protected), event_id, parent_id)
        self._layout = knowledge.layout
        if event_id is not None:
            self._event_writes.add((event_id, z))
        return AcquisitionResult(True, status, record_id, before, self.digest)

    def seed(self, zone, knowledge, value, hypothesis_id, *, protected=True):
        """Explicit offline population; deliberately separate from native acquisition."""
        before = self.digest
        if self._bootstrap_sealed:
            return self._reject(before, "bootstrap_sealed")
        return self._insert(zone, knowledge, value, hypothesis_id, protected,
                            None, None, before, "seeded")

    def acquire(self, zone, knowledge, value, hypothesis_id, evidence, activation,
                *, protected=False, parent_id=None):
        """Append local evidence-bound knowledge without modifying its ancestors."""
        before = self.digest
        z = _integer(zone, "zone")
        self._validate_key(knowledge)
        if not 0 <= z < self.zones:
            return self._reject(before, "zone_out_of_range")
        if not isinstance(activation, Activation) or not isinstance(evidence, AcquisitionEvidence):
            return self._reject(before, "missing_causal_receipt")
        if not current_receipt(activation):
            return self._reject(before, "forged_or_expired_receipt")
        if self._owner is not None and activation._owner is not self._owner:
            return self._reject(before, "foreign_owner")
        if (len(activation.weights) != self.zones or evidence.event_id != activation.event_id
                or evidence.observed_zone != z or activation.knowledge_identity != knowledge.identity
                or z not in activation.active_zones):
            return self._reject(before, "nonlocal_or_mismatched_event")
        if (not evidence.observed or not evidence.local or not evidence.protection_passed
                or evidence.confidence < self.min_evidence or activation.chemistry.energy < self.min_energy):
            return self._reject(before, "insufficient_evidence_or_metabolism")
        if (activation.event_id, z) in self._event_writes:
            return self._reject(before, "replayed_evidence")
        result = self._insert(z, knowledge, value, hypothesis_id, protected,
                              activation.event_id, parent_id, before, "acquired")
        if result.accepted:
            if self._owner is None:
                self._owner = activation._owner
            self.seal_bootstrap()
        return result

    def recall(self, knowledge, activation, *, active_fields=None,
               field_weights=None, limit=None):
        """Read only active pages and keep their separate hypotheses/resonances.

        Canonical field scores stay separate. An optional fixed-width geometric
        operator augments only scalar arbitration; it never replaces stored h.
        Read accounting counts actual operator calls and unique canonical
        active-field/emitted-payload bytes touched per recall. Repeated accesses,
        temporary work arrays, CPU allocator metadata and RSS are not measured.
        """
        self._validate_key(knowledge)
        if not isinstance(activation, ZoneSelection) or len(activation.weights) != self.zones:
            raise ValueError("compatible zone selection required")
        if isinstance(activation, Activation) and activation.knowledge_identity != knowledge.identity:
            raise ValueError("activation receipt belongs to a different knowledge input")
        if limit is not None:
            limit = _integer(limit, "limit")
            if limit < 0:
                raise ValueError("limit must be nonnegative")
        fields, weights = _field_mask(active_fields, field_weights)
        zones = activation.active_zones
        if not zones or not fields or limit == 0:
            return Recall((), (), 0, fields, 0, 0, 0, 0, 0)
        query = None
        operator_calls = pair_calls = fft_fwd = fft_inv = bytes_read = 0

        def compose(h):
            nonlocal operator_calls, pair_calls, fft_fwd, fft_inv
            result = self.composer.compose(h, weights=weights, active=fields)
            operator_calls += 1
            pair_calls += len(result.active_pairs)
            fft_fwd += result.fft_forward_calls
            fft_inv += result.fft_inverse_calls
            return result.vector

        # Do not perform even the query lift if all selected pages are empty.
        if self.composer is not None and any(self._pages[z] for z in zones):
            query = compose(knowledge)
        candidates = []
        weight_sum = sum(weights[i] for i in fields)
        bytes_read += sum(knowledge.fields[i].nbytes for i in fields)
        for z in zones:
            zone_weight = float(activation.weights[z])
            for hyp in self._pages[z].values():
                fs = tuple(_cos(knowledge.fields[i], hyp.knowledge.fields[i])
                           if i in fields else None for i in range(len(ROLES)))
                raw = sum(weights[i] * fs[i] for i in fields) / weight_sum
                # Track bytes used for scores; separately count emitted payload
                # arrays below. No memory scan of inactive pages.
                bytes_read += sum(hyp.knowledge.fields[i].nbytes for i in fields)
                operator_score = None
                if query is not None:
                    operator_score = _cos(query, compose(hyp.knowledge))
                    raw = (1.0 - self.operator_weight) * raw + self.operator_weight * operator_score
                score = zone_weight * ((raw + 1.0) / 2.0)
                candidates.append(Resonance(hyp, zone_weight, fs, float(raw),
                                            operator_score, float(score)))
        candidates.sort(key=lambda r: (-r.score, -r.geometry_score, r.zone, r.record_id))
        scored = len(candidates)
        selected = tuple(candidates if limit is None else candidates[:limit])
        bytes_read += sum(r.payload.nbytes for r in selected)
        return Recall(selected, zones, scored, fields, operator_calls,
                      pair_calls, fft_fwd, fft_inv, int(bytes_read))
