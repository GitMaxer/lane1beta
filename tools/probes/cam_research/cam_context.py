"""Experimental CAM context, version, address and temporal-geometry references.

This module is deliberately detached from the runtime: no live routing, clock,
provider, cache, dictionary, weight, tokenizer, or decoder mutation.  All
source weights and observation identities are explicit.  These operators use
small float64 CPU arrays to make the proposed semantics inspectable, not to
claim bit-exact native Torch or G3 parity.

Native integration *boundary*: Flat._language_token_components constructs
syntax_query, previous[-1] (only if an emitted prefix exists), readout_context,
episodic_context, tdr_context and an already resonance-scaled apical_context
before _transmit_temporal_vector.  A matched capture of these six inputs is
the only input to mix_native_context_cues.  Do not call get_vec64, TDR.propose
or the live context methods again: they can fill owner caches or advance
observations.  Nothing in this package participates in the decoder logits or
changes the default runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral, Real
from typing import Mapping, Sequence

import numpy as np


def _text(x, name):
    if not isinstance(x, str) or not x.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return x


def _real(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real):
        raise ValueError(f"{name} must be a finite real number")
    # NumPy integer/float comparisons may silently round the integer to
    # float (including clocks above 2**53). Convert integer identities to
    # exact Python ints and real nonintegers to finite binary64 explicitly.
    if isinstance(x, Integral):
        return int(x)
    try:
        x = float(x)
        if not math.isfinite(x):
            raise ValueError(f"{name} must be a finite real number")
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    return x


def _index(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) or x < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(x)


def _gain(x, name):
    x = float(_real(x, name))
    if not 0 <= x <= 1:
        raise ValueError(f"{name} must be in [0,1]")
    return x


def _seq(x, name):
    if isinstance(x, (str, bytes)) or not isinstance(x, Sequence):
        raise ValueError(f"{name} must be a sequence")
    return x


def _array(x, ndim, name):
    # Optional Torch adapter, no top-level import or dependency on a backend.
    if type(x).__module__.startswith("torch"):
        if (not hasattr(x, "is_floating_point") or not x.is_floating_point()
                or str(x.layout) != "torch.strided" or x.is_complex()):
            raise ValueError(f"{name} must be a real dense floating tensor")
        x = x.detach().double().cpu().numpy()
    a = np.asarray(x)
    if a.ndim != ndim or not a.size or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a nonempty real {ndim}D array")
    a = np.array(a, dtype=np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _norm_direction(x):
    scale = float(np.max(np.abs(x)))
    if scale == 0:
        return 0.0, np.zeros_like(x)
    scaled = x / scale
    relative_norm = float(np.linalg.norm(scaled))
    norm = scale * relative_norm
    if not math.isfinite(norm):
        raise ValueError("unrepresentable vector norm")
    return norm, scaled / relative_norm


def _readonly(x):
    # immutable backing bytes, not just a writeable=False flag on mutable data.
    return np.frombuffer(np.ascontiguousarray(x).tobytes(), dtype=x.dtype).reshape(x.shape)


def _identity_set(items, name):
    out = tuple(_text(x, name) for x in _seq(items, name))
    if len(set(out)) != len(out):
        raise ValueError(f"{name} contains duplicate identities")
    return out


@dataclass(frozen=True)
class CueSource:
    name: str
    vector: object | None
    gain: float
    provenance: tuple[str, ...] = ()
    # CA3 apical_context is already scaled by resonance and must not be
    # independently normalized. Its gain is a *separate* explicit gate.
    preserve_amplitude: bool = False


@dataclass(frozen=True)
class CueMixResult:
    cue: np.ndarray
    raw_sum: np.ndarray
    source_status: tuple[tuple[str, str], ...]
    groups: tuple[tuple[str, ...], ...]
    group_budgets: tuple[float, ...]
    missing_provenance: tuple[str, ...]
    cancellation_ratio: float | None


def mix_pre_mesh_cues(query, prefix, sources: Sequence[CueSource], *,
                      group_provenance=True, group_budget="strongest") -> CueMixResult:
    """Explicit weighted cue composition with conservative overlap grouping.

    Query/prefix (if present) are independent fixed anchors; no automatic
    fallback duplicates the query. A zero cue is a measured zero, not missing.
    Groups are connected components of overlapping provenance IDs. Unknown
    provenance sources are conservatively grouped together, but may still
    overlap known groups (reported as unresolved). Each group contributes a
    weighted average direction multiplied by its strongest effective gain,
    so duplicate same-lineage evidence cannot amplify its total budget.
    Conflicting directions can cancel; no renormalization within a group.
    group_budget="sum_cap" is the original proposed sum/max(1,sum(gain))
    normalized-cap alternative. group_provenance=False is the explicit
    independent-source control.
    """
    if type(group_provenance) is not bool:
        raise ValueError("group_provenance must be a bool")
    if group_budget not in ("strongest", "sum_cap"):
        raise ValueError("unknown group budget rule")
    q = _array(query, 1, "query")
    qnorm, qr = _norm_direction(q)
    anchor = qr.copy()
    total_budget = float(qnorm > 0)
    status = [("query", "active" if qnorm else "zero")]
    if prefix is None:
        status.append(("prefix", "missing"))
    else:
        p = _array(prefix, 1, "prefix")
        if p.shape != q.shape:
            raise ValueError("prefix geometry differs from query")
        pn, pv = _norm_direction(p)
        anchor += pv
        total_budget += float(pn > 0)
        status.append(("prefix", "active" if pn else "zero"))
    active = []
    missing_provenance = []
    seen = {"query", "prefix"}
    for source in _seq(sources, "sources"):
        if not isinstance(source, CueSource):
            raise ValueError("sources must contain CueSource")
        name = _text(source.name, "source name")
        if name in seen:
            raise ValueError("source names must be distinct from each other and anchors")
        seen.add(name)
        gain = _gain(source.gain, "source gain")
        prov = frozenset(_identity_set(source.provenance, "provenance ID"))
        if type(source.preserve_amplitude) is not bool:
            raise ValueError("preserve_amplitude must be a bool")
        if source.vector is None:
            status.append((name, "missing"))
            continue
        vector = _array(source.vector, 1, name)
        if vector.shape != q.shape:
            raise ValueError(f"{name} geometry differs from query")
        norm, direction = _norm_direction(vector)
        if source.preserve_amplitude:
            if norm > 1 + 1e-6:
                raise ValueError("amplitude-preserving source norm must be at most one")
            gain *= min(1.0, norm)
        if norm == 0:
            status.append((name, "zero"))
            continue
        if gain == 0:
            status.append((name, "disabled"))
            continue
        if not prov:
            missing_provenance.append(name)
        active.append((name, direction, gain, prov))
        status.append((name, "active"))

    # Connected rather than merely pairwise grouping (A~B and B~C implies
    # common group). Missing provenance does not assert independence.
    active.sort(key=lambda t: t[0])
    parents = list(range(len(active)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    if group_provenance:
        for i, (_, _, _, prov) in enumerate(active):
            for j in range(i):
                other = active[j][3]
                if (not prov and not other) or prov.intersection(other):
                    parents[find(i)] = find(j)

    groups = {}
    for i, item in enumerate(active):
        groups.setdefault(find(i), []).append(item)
    reports, budgets = [], []
    for group in groups.values():
        mass = math.fsum(x[2] for x in group)
        cap = max(x[2] for x in group) if group_budget == "strongest" else min(1.0, mass)
        # Within-group reliability weighted mean, with declared budget.
        contribution = sum((x[2] / mass * x[1] for x in group), np.zeros_like(q))
        anchor += cap * contribution
        total_budget += cap
        reports.append(tuple(x[0] for x in group))
        budgets.append(cap)
    n, cue = _norm_direction(anchor)
    return CueMixResult(_readonly(cue), _readonly(anchor), tuple(sorted(status)),
                        tuple(reports), tuple(budgets), tuple(sorted(missing_provenance)),
                        min(1.0, n / total_budget) if total_budget else None)


_NATIVE_SOURCES = ("readout", "episodic", "tdr", "ca3")


def mix_native_context_cues(syntax_query, previous, *, prefix_present: bool,
                            readout, episodic, tdr, ca3,
                            weights: Mapping[str, float],
                            provenance: Mapping[str, tuple[str, ...]] | None = None,
                            group_provenance=True, group_budget="strongest") -> CueMixResult:
    """Compare one captured Flat pre-Mesh cue with an opt-in research policy.

    previous is the already observed previous[-1] vector; it is deliberately
    omitted if prefix_present is false. All four source weights are required;
    uncalibrated native scores are not automatically construed as confidence.
    ca3 is the *already resonance scaled* apical_context. None means missing;
    native zero tensor means zero/disabled unless the receipt says otherwise.
    Output is a detached NumPy diagnostic, not native token_input or logits.
    """
    if type(prefix_present) is not bool or (prefix_present and previous is None):
        raise ValueError("prefix_present requires an observed previous vector")
    if not isinstance(weights, Mapping) or set(weights) != set(_NATIVE_SOURCES):
        raise ValueError("explicit weights for all and only native sources required")
    if provenance is None:
        provenance = {}
    if not isinstance(provenance, Mapping) or set(provenance).difference(_NATIVE_SOURCES):
        raise ValueError("invalid native provenance mapping")
    vectors = (readout, episodic, tdr, ca3)
    sources = tuple(CueSource(name, vector, weights[name], provenance.get(name, ()),
                              preserve_amplitude=name == "ca3")
                    for name, vector in zip(_NATIVE_SOURCES, vectors))
    return mix_pre_mesh_cues(syntax_query, previous if prefix_present else None, sources,
                             group_provenance=group_provenance, group_budget=group_budget)


def native_episode_provenance(owner_namespace: str, *, episodic_receipt: Mapping,
                              tdr_report: Mapping | None):
    """Conservative linkage from observed Flat provenance, no DHT query.

    Pool C rank weights feed TDR context_scores, but native TDR does not expose
    a per-token attribution to episode IDs. If any C candidate was selected,
    attach the entire observed episodic provenance group to TDR. This is an
    upper bound on dependency, not an independence certificate.
    """
    owner = _text(owner_namespace, "native owner namespace")
    if not isinstance(episodic_receipt, Mapping):
        raise ValueError("episodic receipt must be a mapping")
    ids = tuple(_index(i, "DHT episode ID") for i in
                _seq(episodic_receipt.get("mesh_source_episode_ids", ()), "episode IDs"))
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate DHT episode ID in provenance")
    encoded = tuple(f"dht:{owner}:{i}" for i in sorted(ids))
    out = {"episodic": encoded}
    if tdr_report is not None:
        if not isinstance(tdr_report, Mapping):
            raise ValueError("TDR report must be a mapping")
        # A forced target is teacher-assisted evidence, not pre-target.
        if "forced_target" not in tdr_report or _index(tdr_report["forced_target"], "forced target"):
            raise ValueError("teacher-assisted or unattested TDR report cannot calibrate native context")
        if tdr_report.get("reserved_requested"):
            raise ValueError("reserved-candidate TDR evidence is not admitted for calibration")
        if tdr_report.get("decoder_whitelist", False):
            raise ValueError("TDR report is not a native context-only receipt")
        n = _index(tdr_report.get("pool_c_selected", 0), "selected Pool C")
        out["tdr"] = encoded if n else ()
    return out


@dataclass(frozen=True)
class FactKey:
    entity: str
    relation: str
    context: str

    def __post_init__(self):
        for name in ("entity", "relation", "context"):
            _text(getattr(self, name), name)


@dataclass(frozen=True)
class FactVersion:
    record_id: str
    key: FactKey
    value: str | None  # None is explicit unknown evidence, not empty string.
    acquired_at: int | float
    valid_from: int | float
    valid_until: int | float | None  # None = open interval, not unknown begin.
    source_id: str
    supersedes: tuple[str, ...] = ()

    def __post_init__(self):
        _text(self.record_id, "record ID")
        _text(self.source_id, "source ID")
        if not isinstance(self.key, FactKey):
            raise ValueError("key must be FactKey")
        if self.value is not None:
            _text(self.value, "value")
        object.__setattr__(self, "acquired_at", _real(self.acquired_at, "acquired_at"))
        object.__setattr__(self, "valid_from", _real(self.valid_from, "valid_from"))
        if self.valid_until is not None:
            object.__setattr__(self, "valid_until", _real(self.valid_until, "valid_until"))
            if self.valid_until <= self.valid_from:
                raise ValueError("validity must be a nonempty half-open interval")
        object.__setattr__(self, "supersedes", _identity_set(self.supersedes, "superseded ID"))


@dataclass(frozen=True)
class VersionResult:
    status: str
    value: str | None
    supporting_records: tuple[str, ...]
    conflicting_values: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class VersionLedger:
    """Immutable bitemporal sidecar. A correction shadows prior versions only
    for its own valid interval and only after that correction is acquired.
    Independent contradictory evidence yields conflict, not latest-wins.
    """

    records: tuple[FactVersion, ...] = ()

    def __post_init__(self):
        seen = {}
        last_at = None
        records = tuple(_seq(self.records, "records"))
        for item in records:
            if not isinstance(item, FactVersion) or item.record_id in seen:
                raise ValueError("invalid or duplicate version")
            if last_at is not None and item.acquired_at < last_at:
                raise ValueError("append-only ledger requires nondecreasing acquisition time")
            for old_id in item.supersedes:
                if old_id not in seen or seen[old_id].key != item.key:
                    raise ValueError("supersession must reference prior evidence of same key")
            seen[item.record_id] = item
            last_at = item.acquired_at
        object.__setattr__(self, "records", records)

    def append(self, item: FactVersion) -> VersionLedger:
        return VersionLedger((*self.records, item))

    def query(self, key: FactKey, *, valid_at: int | float,
              known_at: int | float) -> VersionResult:
        if not isinstance(key, FactKey):
            raise ValueError("key must be FactKey")
        v_at, k_at = _real(valid_at, "valid_at"), _real(known_at, "known_at")
        known = {r.record_id: r for r in self.records
                 if r.key == key and r.acquired_at <= k_at}
        if not known:
            return VersionResult("unknown", None, (), reason="no_acquired_evidence")
        candidates = tuple(r for r in known.values() if r.valid_from <= v_at and
                           (r.valid_until is None or v_at < r.valid_until))
        if not candidates:
            return VersionResult("unknown", None, (), reason="no_applicable_validity")
        # Supersession references point backwards, so no cycles. The closure
        # of an applicable correcting record suppresses its predecessors,
        # including those with an open validity interval.
        suppressed = set()
        for row in candidates:
            pending = list(row.supersedes)
            while pending:
                prior = pending.pop()
                if prior not in suppressed:
                    suppressed.add(prior)
                    pending.extend(known[prior].supersedes)
        active = tuple(r for r in candidates if r.record_id not in suppressed)
        ids = tuple(sorted(r.record_id for r in active))
        values = tuple(sorted({r.value for r in active if r.value is not None}))
        has_unknown = any(r.value is None for r in active)
        if not values:
            return VersionResult("unknown", None, ids, reason="explicit_unknown")
        if len(values) != 1 or has_unknown:
            return VersionResult("conflict", None, ids, values,
                                 "unknown_conflicts_with_assertion" if has_unknown
                                 else "contradictory_assertions")
        return VersionResult("known", values[0], ids)


def context_modular_weights(base, mask, *, shared=None):
    """W(c)=S+D_c(W-S)D_c on detached square connectivity matrices.

    base is the *whole* ungated matrix, shared is the explicitly allocated
    always-accessible contribution, so neither is counted twice. All-one mask
    is exactly base and all-zero mask is shared. No native route change.
    """
    w = _array(base, 2, "base")
    n, m = w.shape
    if n != m:
        raise ValueError("context gating requires square connectivity")
    d = _array(mask, 1, "mask")
    if d.shape != (n,) or not ((d >= 0) & (d <= 1)).all():
        raise ValueError("mask shape or range is invalid")
    s = np.zeros_like(w) if shared is None else _array(shared, 2, "shared")
    if s.shape != w.shape:
        raise ValueError("shared geometry differs from base")
    if (d == 1).all():
        return _readonly(w)
    if (d == 0).all():
        return _readonly(s)
    with np.errstate(over="raise", invalid="raise"):
        try:
            candidate = s + d[:, None] * (w - s) * d[None, :]
        except FloatingPointError as exc:
            raise ValueError("context candidate is not representable") from exc
    return _readonly(candidate)


def mixed_context_weights(base, masks: Sequence, weights: Sequence[float], *, shared=None):
    """Mixture over explicit context posterior probabilities (no oracle label)."""
    masks, weights = tuple(_seq(masks, "masks")), tuple(_seq(weights, "weights"))
    if not masks or len(masks) != len(weights):
        raise ValueError("masks and weights must be nonempty and aligned")
    p = tuple(_gain(w, "posterior") for w in weights)
    mass = math.fsum(p)
    if not math.isclose(mass, 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError("context posterior must sum to one")
    candidates = [context_modular_weights(base, m, shared=shared) for m in masks]
    with np.errstate(over="raise", invalid="raise"):
        try:
            out = sum((pi / mass * w for pi, w in zip(p, candidates)),
                      np.zeros_like(candidates[0]))
        except FloatingPointError as exc:
            raise ValueError("context mixture is not representable") from exc
    return _readonly(out)


@dataclass(frozen=True)
class AddressPair:
    old_address: str
    new_address: str
    family: str
    old_content: object
    new_content: object


@dataclass(frozen=True)
class AlignmentCandidate:
    transform: np.ndarray  # row-vector convention: current @ transform.
    train_addresses: tuple[str, ...]
    train_families: tuple[str, ...]
    ridge: float
    train_error_before: float
    train_error_after: float

    def __post_init__(self):
        transform = _array(self.transform, 2, "candidate transform")
        if transform.shape[0] != transform.shape[1]:
            raise ValueError("alignment transform must be square")
        addresses = _identity_set(self.train_addresses, "train address")
        families = _identity_set(self.train_families, "train family")
        r = float(_real(self.ridge, "ridge"))
        before = float(_real(self.train_error_before, "train error before"))
        after = float(_real(self.train_error_after, "train error after"))
        if not addresses or not families or r <= 0 or before < 0 or after < 0:
            raise ValueError("invalid alignment training receipt")
        object.__setattr__(self, "transform", _readonly(transform))
        object.__setattr__(self, "train_addresses", addresses)
        object.__setattr__(self, "train_families", families)
        object.__setattr__(self, "ridge", r)
        object.__setattr__(self, "train_error_before", before)
        object.__setattr__(self, "train_error_after", after)


@dataclass(frozen=True)
class AlignmentReport:
    n: int
    mse_before: float
    mse_after: float


def _address_data(pairs):
    old_rows, new_rows = [], []
    addresses, families = [], []
    for pair in _seq(pairs, "address pairs"):
        if not isinstance(pair, AddressPair):
            raise ValueError("expected AddressPair")
        address = _text(pair.old_address, "old address")
        if address != _text(pair.new_address, "new address") or address in addresses:
            raise ValueError("stable address identity required and must be unique")
        x, y = _array(pair.old_content, 1, "old content"), _array(pair.new_content, 1, "new content")
        if x.shape != y.shape or (old_rows and x.shape != old_rows[0].shape):
            raise ValueError("content dimensions do not match")
        addresses.append(address)
        families.append(_text(pair.family, "family"))
        old_rows.append(x)
        new_rows.append(y)
    if not old_rows:
        raise ValueError("address pair list cannot be empty")
    return np.stack(old_rows), np.stack(new_rows), tuple(addresses), tuple(families)


def _mse(x, y):
    with np.errstate(over="raise", invalid="raise"):
        try:
            return float(np.mean((x-y)**2))
        except FloatingPointError as exc:
            raise ValueError("MSE not representable") from exc


def fit_stable_address_alignment(train: Sequence[AddressPair], *, ridge=1e-3):
    """Fit T only on paired TRAIN contents, leaving addresses unchanged.

    Solves ||new*T-old||_F^2 + ridge*||T-I||_F^2; no intercept, target
    token, truth label, owner writes, or heldout observations enter the fit.
    Independent holdout content/behavior validation remains mandatory.
    """
    old, new, addresses, families = _address_data(train)
    ridge = float(_real(ridge, "ridge"))
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    d = old.shape[1]
    eye = np.eye(d)
    with np.errstate(over="raise", invalid="raise"):
        try:
            t = eye + np.linalg.solve(new.T @ new + ridge * eye,
                                      new.T @ (old-new))
            if not np.isfinite(t).all():
                raise ValueError("nonfinite transform")
            before, after = _mse(new, old), _mse(new @ t, old)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError("alignment fit failed") from exc
    return AlignmentCandidate(_readonly(t), addresses, tuple(sorted(set(families))),
                              ridge, before, after)


def evaluate_alignment(candidate: AlignmentCandidate, holdout: Sequence[AddressPair]):
    if not isinstance(candidate, AlignmentCandidate):
        raise ValueError("expected AlignmentCandidate")
    old, new, ids, families = _address_data(holdout)
    if set(candidate.train_addresses).intersection(ids) or set(candidate.train_families).intersection(families):
        raise ValueError("alignment evaluation must be address- and family-disjoint")
    t = _array(candidate.transform, 2, "candidate transform")
    if t.shape != (old.shape[1], old.shape[1]):
        raise ValueError("candidate content geometry differs")
    try:
        with np.errstate(over="raise", invalid="raise"):
            return AlignmentReport(len(ids), _mse(new, old), _mse(new @ t, old))
    except FloatingPointError as exc:
        raise ValueError("alignment evaluation not representable") from exc


@dataclass(frozen=True)
class DHTAddressReceipt:
    episode_id: int
    status: str
    address_id: str | None


def capture_dht_address(dht, episode_id: int, *, owner_namespace: str):
    """Inspect native SBC-VSA-DHT address bytes without binding/cache writes.

    A living episode and attested slot codes are distinct. Legacy entries
    without pre-bind slot codes are unattested, never reconstructed by guess.
    The namespace must identify the SAME recipient/address owner across captures.
    Reads require caller's paused/matched owner (not a concurrent snapshot).
    """
    eid = _index(episode_id, "episode ID")
    owner = _text(owner_namespace, "owner namespace")
    live = dht.episodes_vsa.get(eid)
    if live is None:
        return DHTAddressReceipt(eid, "not_live", None)
    slots = getattr(dht, "episode_slot_codes", {}).get(eid)
    if slots is None:
        return DHTAddressReceipt(eid, "unattested_slots", None)
    n_blocks = _index(dht.n_blocks, "n_blocks")
    block_len = _index(dht.block_len, "block_len")
    n_shards = _index(dht.n_shards, "n_shards")
    if not n_blocks or not block_len or not n_shards:
        raise ValueError("invalid DHT geometry")

    def codes(rows):
        result = tuple(tuple(_index(c, "block index") for c in _seq(row, "block code"))
                       for row in _seq(rows, "codes"))
        if not result or any(len(row) != n_blocks or any(c >= block_len for c in row)
                             for row in result):
            raise ValueError("invalid DHT codes")
        return result

    src, roles, bound = codes(slots), codes(dht.role_codes), codes(live[0])
    if len(roles) != n_shards or len(bound) != n_shards:
        raise ValueError("invalid DHT shard layout")
    expected = tuple(tuple((a + b) % block_len for a, b in zip(src[i % len(src)], roles[i]))
                     for i in range(n_shards))
    if bound != expected:
        raise ValueError("DHT owner/code receipt mismatch")
    body = {"owner": owner, "episode_id": eid, "block_len": block_len,
            "n_blocks": n_blocks, "n_shards": n_shards, "slots": src,
            "roles": roles, "bound": bound}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    aid = hashlib.sha256(payload.encode("ascii")).hexdigest()
    return DHTAddressReceipt(eid, "attested", aid)


def role_address_id(*, owner_namespace: str, token_id: int, role: str,
                    tokenizer_sha256: str, role_operator_sha256: str):
    """Stable role address using already captured native identity manifests.

    This does not re-encode tokens, call get_vec64, or change the VSA role
    codebook. Pair this address with independently observed content.
    """
    owner = _text(owner_namespace, "owner namespace")
    tid = _index(token_id, "token ID")
    if role not in ("AGENT", "ACTION", "RECIPIENT", "OBJECT"):
        raise ValueError("role must be a known exact native role")
    for sha in (tokenizer_sha256, role_operator_sha256):
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("captured lowercase SHA256 required")
    body = {"owner": owner, "token_id": tid, "role": role,
            "tokenizer_sha256": tokenizer_sha256, "role_operator_sha256": role_operator_sha256}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


@dataclass(frozen=True)
class LagObservation:
    owner_namespace: str
    anchor_id: str
    tick: int
    vector: object | None


@dataclass(frozen=True)
class LagResponse:
    feature: str
    lag: int  # elapsed physical ticks or a separately labelled LTI step.
    response: object | None


def matched_lag_response(feature: str, baseline: LagObservation,
                         perturbed: LagObservation, *, stimulus_tick: int,
                         amplitude: float) -> LagResponse:
    """Finite response from matched observation ticks and anchor identity.

    The caller owns the attested paired perturbation, its legitimate stimulus
    and physical receipt; this function verifies declared identities only.
    A missing side stays missing, not an all-zero response.
    """
    _text(feature, "feature")
    if not isinstance(baseline, LagObservation) or not isinstance(perturbed, LagObservation):
        raise ValueError("paired LagObservation required")
    for field in ("owner_namespace", "anchor_id"):
        if _text(getattr(baseline, field), field) != _text(getattr(perturbed, field), field):
            raise ValueError("lag observation owner or anchor differs")
    t, u = _index(baseline.tick, "observed tick"), _index(perturbed.tick, "observed tick")
    stimulus = _index(stimulus_tick, "stimulus tick")
    scale = float(_real(amplitude, "amplitude"))
    if t != u or t < stimulus or scale == 0:
        raise ValueError("invalid matched time or perturbation amplitude")
    if baseline.vector is None or perturbed.vector is None:
        return LagResponse(feature, t - stimulus, None)
    a, b = _array(baseline.vector, 1, "baseline"), _array(perturbed.vector, 1, "perturbed")
    if a.shape != b.shape:
        raise ValueError("lag observation geometry differs")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            delta = (b-a) / scale
    except FloatingPointError as exc:
        raise ValueError("finite response is not representable") from exc
    return LagResponse(feature, t-stimulus, _readonly(delta))


@dataclass(frozen=True)
class CrossLagGeometry:
    labels: tuple[tuple[str, int], ...]
    status: tuple[str, ...]
    norms: np.ndarray  # NaN if missing; measured zero is 0.
    cosine: np.ndarray  # NaN if either direction missing or exactly zero.


def cross_lag_geometry(responses: Sequence[LagResponse]) -> CrossLagGeometry:
    """Cross-lag Gram from observed responses; no future targets enter.

    Undefined directions stay NaN, with explicit missing/zero status. A
    cosine of 0.0 is a genuine measured orthogonality, not no observation.
    """
    items = tuple(_seq(responses, "responses"))
    if not items:
        raise ValueError("need at least one requested response")
    labels, status, norms, dirs = [], [], [], []
    width = None
    for item in items:
        if not isinstance(item, LagResponse):
            raise ValueError("expected LagResponse")
        label = (_text(item.feature, "feature"), _index(item.lag, "lag"))
        if label in labels:
            raise ValueError("duplicate feature/lag")
        labels.append(label)
        if item.response is None:
            status.append("missing")
            norms.append(np.nan)
            dirs.append(None)
            continue
        a = _array(item.response, 1, "response")
        if width is None:
            width = len(a)
        if len(a) != width:
            raise ValueError("observation geometries differ")
        n, v = _norm_direction(a)
        status.append("observed" if n else "zero")
        norms.append(n)
        dirs.append(v if n else None)
    gram = np.full((len(items), len(items)), np.nan, dtype=np.float64)
    for i, a in enumerate(dirs):
        if a is not None:
            for j in range(i + 1):
                b = dirs[j]
                if b is not None:
                    gram[i, j] = gram[j, i] = np.clip(a @ b, -1.0, 1.0)
    return CrossLagGeometry(tuple(labels), tuple(status), _readonly(np.array(norms)), _readonly(gram))


def linear_cross_lag_responses(A, B, C, features: Mapping[str, object],
                               lags: Sequence[int]):
    """LTI control CA^kBv, expressly not a native nonlinear proof.

    Iterates only through the maximum requested positive lag (bounded to
    prevent accidental unbounded offline jobs). Observed nonlinear probes
    should use cross_lag_geometry directly with matched receipt responses.
    """
    a, b, c = _array(A, 2, "A"), _array(B, 2, "B"), _array(C, 2, "C")
    n = a.shape[0]
    if a.shape != (n, n) or b.shape[0] != n or c.shape[1] != n:
        raise ValueError("incompatible state-space geometry")
    lag_values = tuple(_index(lag, "lag") for lag in _seq(lags, "lags"))
    if not lag_values or len(set(lag_values)) != len(lag_values) or max(lag_values) > 1024:
        raise ValueError("lags must be unique and bounded to 1024 steps")
    if not isinstance(features, Mapping) or not features:
        raise ValueError("features must be a nonempty mapping")
    out = []
    requested = set(lag_values)
    try:
        with np.errstate(over="raise", invalid="raise"):
            for name, feature in features.items():
                _text(name, "feature")
                v = _array(feature, 1, name)
                if v.shape != (b.shape[1],):
                    raise ValueError("feature geometry differs from B")
                x = b @ v
                values = {}
                for lag in range(max(requested) + 1):
                    if lag in requested:
                        values[lag] = c @ x
                    if lag < max(requested):
                        x = a @ x
                out.extend(LagResponse(name, lag, values[lag]) for lag in lag_values)
    except FloatingPointError as exc:
        raise ValueError("linear response is not representable") from exc
    return cross_lag_geometry(out)
