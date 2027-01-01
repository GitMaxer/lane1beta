"""Causal, independently parameterized zone activation for experimental HKB.

This controller is a research policy, not a replacement for native chemistry,
routing or CA3. Labels are accepted only in a distinct delayed feedback call.
Knowledge coordinates are read-only input; no method can edit the carrier.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
from operator import index
from weakref import WeakSet

import numpy as np


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _unit(value, name):
    x = float(value)
    if not np.isfinite(x) or not 0.0 <= x <= 1.0:
        raise ValueError(f"{name} must be finite in [0,1]")
    return x


def _frozen(value, dtype=np.float32):
    a = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _vector(value, dim, name):
    x = np.asarray(value, dtype=np.float32)
    if x.shape != (dim,) or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite vector of length {dim}")
    # Float64 norm prevents overflow from a syntactically valid float32 input.
    return (x / max(1.0, float(np.linalg.norm(x.astype(np.float64))))).astype(np.float32)


@dataclass(frozen=True)
class Chemistry:
    """Normalized observations; caller must explicitly map native chemistry."""
    energy: float = 1.0
    adenosine: float = 0.0
    dopamine: float = 0.5
    acetylcholine: float = 0.5

    def __post_init__(self):
        for name in ("energy", "adenosine", "dopamine", "acetylcholine"):
            object.__setattr__(self, name, _unit(getattr(self, name), name))

    @property
    def vector(self):
        return _frozen([self.energy, self.adenosine, self.dopamine, self.acetylcholine])

    def budget(self, max_active):
        cap = _integer(max_active, "max_active")
        if cap < 0:
            raise ValueError("max_active must be nonnegative")
        # A logical zone-read cap, not an estimate of GPU energy. Nearest
        # quantization avoids requiring the singular exact ATP=1/ADO=0 corner
        # for the full cap. Very low availability still maps to zero.
        availability = self.energy * (1.0 - 0.75 * self.adenosine)
        return min(cap, max(0, int(np.floor(cap * availability + 0.5))))


@dataclass(frozen=True, eq=False)
class ZoneSelection:
    """A read-only zone mask and its weights; static controls have no receipt."""
    active_zones: tuple[int, ...]
    weights: np.ndarray
    budget: int

    def __post_init__(self):
        active = tuple(_integer(z, "zone") for z in self.active_zones)
        w = np.asarray(self.weights, dtype=np.float32)
        cap = _integer(self.budget, "budget")
        if (w.ndim != 1 or len(w) == 0 or not np.isfinite(w).all() or np.any(w < 0)
                or len(active) != len(set(active)) or any(not 0 <= z < len(w) for z in active)
                or not len(active) <= cap <= len(w)):
            raise ValueError("invalid zone selection")
        mask = np.zeros(len(w), dtype=bool)
        mask[list(active)] = True
        if np.any(w[~mask] != 0) or np.any(w[mask] <= 0):
            raise ValueError("weights must be positive precisely on selected zones")
        if not np.isclose(w.sum(dtype=np.float64), float(bool(active)), atol=1e-6, rtol=0):
            raise ValueError("active weights must sum to one (or zero when abstaining)")
        object.__setattr__(self, "active_zones", active)
        object.__setattr__(self, "weights", _frozen(w))
        object.__setattr__(self, "budget", cap)

    @property
    def mask(self):
        return _frozen(self.weights > 0, np.bool_)

    @property
    def nbytes(self):
        return int(self.weights.nbytes)


def fixed_activation(zones, active_zones, weights=None):
    """Fixed/oracle/shuffled matched-read control; cannot authorize learning."""
    zones = _integer(zones, "zones")
    active = tuple(_integer(z, "zone") for z in active_zones)
    if zones <= 0 or len(set(active)) != len(active) or any(not 0 <= z < zones for z in active):
        raise ValueError("invalid fixed selection")
    if weights is None:
        w = np.zeros(zones, dtype=np.float32)
        if active:
            w[list(active)] = 1.0 / len(active)
    else:
        w = np.asarray(weights, dtype=np.float32)
        if w.shape != (zones,):
            raise ValueError("fixed weights must have full zone width")
    return ZoneSelection(active, w, len(active))


class _ReceiptAuthority:
    """Bounded object-identity registry of actual, explicitly remembered decisions.

    This guards ordinary accidental receipt cloning/replay/expiry. It is not a
    security sandbox against code with arbitrary access to Python internals.
    """
    def __init__(self, limit, max_age):
        self.limit = limit
        self.max_age = max_age
        self.serial = 0
        self.recent = OrderedDict()
        # No state arrays retained by this authority. Authentic live states
        # can be reused for explicit counterfactual branches; cloned states fail.
        self.states = WeakSet()

    def advance(self, serial, activation=None):
        self.serial = serial
        if activation is not None:
            self.recent[activation.event_id] = (activation, serial)
        while len(self.recent) > self.limit:
            self.recent.popitem(last=False)
        while self.recent:
            _, first_serial = next(iter(self.recent.values()))
            if serial - first_serial <= self.max_age:
                break
            self.recent.popitem(last=False)

    def valid(self, activation):
        item = self.recent.get(activation.event_id)
        return (item is not None and item[0] is activation
                and self.serial - item[1] <= self.max_age)

    @property
    def nbytes(self):
        return sum(a.nbytes for a, _ in self.recent.values())


@dataclass(frozen=True, eq=False)
class ActivationState:
    stream: int
    tick: int
    trace: np.ndarray
    previous_weights: np.ndarray
    previous_event: str | None
    _owner: object = field(repr=False)

    @property
    def nbytes(self):
        return int(self.trace.nbytes + self.previous_weights.nbytes)


@dataclass(frozen=True, eq=False)
class Activation(ZoneSelection):
    posterior: np.ndarray
    event_id: str
    previous_event: str | None
    knowledge_identity: str
    tick: int
    stream: int
    chemistry: Chemistry
    parameter_version: int
    _features: np.ndarray = field(repr=False)
    _owner: object = field(repr=False)

    def __post_init__(self):
        super().__post_init__()
        p = np.asarray(self.posterior, dtype=np.float32)
        if (p.shape != self.weights.shape or not np.isfinite(p).all() or np.any(p < 0)
                or not np.isclose(p.sum(dtype=np.float64), 1.0, atol=1e-6, rtol=0)):
            raise ValueError("invalid posterior")
        object.__setattr__(self, "posterior", _frozen(p))
        object.__setattr__(self, "_features", _frozen(self._features))

    @property
    def nbytes(self):
        return int(super().nbytes + self.posterior.nbytes + self._features.nbytes)


def current_receipt(activation):
    """True only for a recent remembered activation, not frozen or cloned controls."""
    return (isinstance(activation, Activation)
            and isinstance(activation._owner, _ReceiptAuthority)
            and activation._owner.valid(activation))


@dataclass(frozen=True)
class LearningEvidence:
    event_id: str
    confidence: float = 1.0
    observed: bool = True
    local: bool = True

    def __post_init__(self):
        object.__setattr__(self, "confidence", _unit(self.confidence, "confidence"))


@dataclass(frozen=True)
class LearningResult:
    accepted: bool
    status: str
    parameter_version_before: int
    parameter_version_after: int
    update_norm: float = 0.0

    def __bool__(self):
        return self.accepted


class ZoneActivationPattern:
    """Bounded online softmax policy with explicit causal recurrent state.

    Features are [current h, context, previous trace, previous actual sparse
    weights, chemistry, bias]. Recurrent-disabled controls use identical model
    dimensions with zeros in the two history slots. Only verified past receipts
    can authorize bounded updates; saved features and posterior are used, never a
    recomputed future-state prediction.
    """

    def __init__(self, zones, knowledge_dim, context_dim, max_active=2, seed=0,
                 recurrent=True, *, trace_decay=0.5, learning_rate=0.25,
                 min_evidence=0.8, min_energy=0.25, update_cap=0.25,
                 pending_limit=256, temperature=1.0, max_feedback_age=32):
        self.zones = _integer(zones, "zones")
        self.knowledge_dim = _integer(knowledge_dim, "knowledge_dim")
        self.context_dim = _integer(context_dim, "context_dim")
        self.max_active = _integer(max_active, "max_active")
        self.pending_limit = _integer(pending_limit, "pending_limit")
        self.max_feedback_age = _integer(max_feedback_age, "max_feedback_age")
        if (min(self.zones, self.knowledge_dim, self.context_dim, self.pending_limit) <= 0
                or not 0 <= self.max_active <= self.zones or self.max_feedback_age < 0):
            raise ValueError("invalid policy dimensions or limits")
        self.recurrent = bool(recurrent)
        self.trace_decay = _unit(trace_decay, "trace_decay")
        self.min_evidence = _unit(min_evidence, "min_evidence")
        self.min_energy = _unit(min_energy, "min_energy")
        self.learning_rate = float(learning_rate)
        self.update_cap = float(update_cap)
        self.temperature = float(temperature)
        if (not np.isfinite([self.learning_rate, self.update_cap, self.temperature]).all()
                or min(self.learning_rate, self.update_cap, self.temperature) <= 0):
            raise ValueError("positive finite learning rate, update cap and temperature required")
        self.input_dim = self.knowledge_dim + self.context_dim
        self.feature_dim = 2 * self.input_dim + self.zones + 5
        rng = np.random.default_rng(seed)
        self._weights = rng.normal(0.0, 0.01, (self.zones, self.feature_dim)).astype(np.float32)
        self._owner = _ReceiptAuthority(self.pending_limit, self.max_feedback_age)
        self._streams = 0
        self._version = 0
        self._pending = OrderedDict()
        self._serial = 0

    @property
    def parameter_version(self):
        return self._version

    @property
    def parameters(self):
        return _frozen(self._weights)

    @property
    def parameter_bytes(self):
        return int(self._weights.nbytes)

    @property
    def pending_bytes(self):
        # Subset of receipt_bytes when actual receipts are still current.
        return sum(r.nbytes for r, _ in self._pending.values())

    @property
    def receipt_bytes(self):
        """Actual unique array bytes in the bounded current-receipt registry."""
        return self._owner.nbytes

    def initial_state(self):
        self._streams += 1
        state = ActivationState(self._streams, 0, _frozen(np.zeros(self.input_dim)),
                                _frozen(np.zeros(self.zones)), None, self._owner)
        self._owner.states.add(state)
        return state

    def step(self, knowledge, context, chemistry, state, *, remember=True):
        if not isinstance(chemistry, Chemistry):
            raise ValueError("normalized Chemistry required")
        if (not isinstance(state, ActivationState) or state._owner is not self._owner
                or state not in self._owner.states):
            raise ValueError("causal state is foreign or was not actually issued")
        if not isinstance(knowledge.identity, str):
            raise ValueError("knowledge must expose an explicit identity")
        h = _vector(knowledge.vector, self.knowledge_dim, "knowledge")
        c = _vector(context, self.context_dim, "context")
        current = np.concatenate((h, c))
        prior = _vector(state.trace, self.input_dim, "trace") if self.recurrent else np.zeros(self.input_dim, np.float32)
        prev = _vector(state.previous_weights, self.zones, "previous_weights") if self.recurrent else np.zeros(self.zones, np.float32)
        features = np.concatenate((current, prior, prev, chemistry.vector, np.ones(1, np.float32)))
        # Subtract maximum in float64 to keep probability normalization stable.
        logits = self._weights.astype(np.float64) @ features.astype(np.float64)
        logits = (logits - logits.max()) / self.temperature
        p = np.exp(np.maximum(logits, -80.0))
        p /= p.sum()
        budget = chemistry.budget(self.max_active)
        # Stable tie-break by zone index. Rank, then restrict and normalize.
        selected = tuple(int(i) for i in np.lexsort((np.arange(self.zones), -p))[:budget])
        weights = np.zeros(self.zones, dtype=np.float32)
        if selected:
            weights[list(selected)] = p[list(selected)] / p[list(selected)].sum()
        self._serial += 1
        digest = hashlib.sha256(b"zap-event-v1")
        digest.update(str((state.stream, state.tick + 1, self._serial, self._version)).encode("ascii"))
        digest.update((state.previous_event or "").encode("ascii"))
        digest.update(knowledge.identity.encode("utf-8"))
        digest.update(features.tobytes())
        digest.update(p.tobytes())
        event_id = digest.hexdigest()
        activation = Activation(selected, weights, budget, p, event_id,
                                state.previous_event, knowledge.identity, state.tick + 1,
                                state.stream, chemistry, self._version, features, self._owner)
        # Pure reads do not retain receipt arrays or authorize any later write.
        # The serial still advances so stored earlier receipts cannot live forever.
        self._owner.advance(self._serial, activation if remember else None)
        next_trace = self.trace_decay * state.trace + (1.0 - self.trace_decay) * current
        next_state = ActivationState(state.stream, state.tick + 1, _frozen(next_trace),
                                     activation.weights, activation.event_id, self._owner)
        self._owner.states.add(next_state)
        # Keep bounded history, including for policies that are deployed for a
        # while without feedback. Frozen evaluation should use remember=False.
        if remember:
            self._pending[event_id] = (activation, self._serial)
        # Keep learning eligibility a subset of the bounded actual receipt registry.
        while self._pending:
            first = next(iter(self._pending))
            if first in self._owner.recent:
                break
            self._pending.popitem(last=False)
        return activation, next_state

    def learn(self, activation, target, evidence):
        before = self._version

        def reject(status):
            return LearningResult(False, status, before, before)

        if (not isinstance(activation, Activation) or activation._owner is not self._owner
                or not isinstance(evidence, LearningEvidence)
                or evidence.event_id != activation.event_id):
            return reject("foreign_or_unbound_receipt")
        pending = self._pending.get(activation.event_id)
        if pending is None or pending[0] is not activation or not current_receipt(activation):
            return reject("unknown_expired_or_replayed_receipt")
        if self._serial - pending[1] > self.max_feedback_age:
            del self._pending[activation.event_id]
            return reject("stale_feedback")
        try:
            target = _integer(target, "target zone")
        except ValueError:
            return reject("invalid_target")
        if not 0 <= target < self.zones:
            return reject("invalid_target")
        if (not evidence.observed or not evidence.local or evidence.confidence < self.min_evidence
                or activation.chemistry.energy < self.min_energy or activation.budget == 0):
            return reject("insufficient_evidence_or_metabolism")
        # A delayed online observation may reveal the correct zone even when it
        # was not selected. This is a supervised controller update, not an HKB
        # write. HKB requires the actual selected zone and matching key.
        error = -activation.posterior.astype(np.float64)
        error[target] += 1.0
        delta = (self.learning_rate * evidence.confidence * activation.chemistry.energy
                 / self.temperature * np.outer(error, activation._features.astype(np.float64)))
        magnitude = float(np.linalg.norm(delta))
        if magnitude > self.update_cap:
            delta *= self.update_cap / magnitude
        candidate = self._weights.astype(np.float64) + delta
        if not np.isfinite(candidate.astype(np.float32)).all():
            return reject("nonfinite_update")
        self._weights = candidate.astype(np.float32)
        del self._pending[activation.event_id]
        self._version += 1
        return LearningResult(True, "accepted", before, self._version,
                              float(np.linalg.norm(delta)))
