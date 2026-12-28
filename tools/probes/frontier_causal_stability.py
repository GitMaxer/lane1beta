"""Frontier 02.4: fixed-anchor, stagewise evidence and reject-only admission.

No Flat dependency, inference hook, or weight update. A native adapter must
verify physical credit, exact snapshots and identical readout conditions.
Temporal bracketing is not causal isolation: an interval can contain several
writes, state transitions or interactions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, TypeVar

MAX_ROWS = 1024
MAX_CUTS = 32


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


@dataclass(frozen=True)
class Signal:
    key: str
    value: float
    tolerance: float


@dataclass(frozen=True)
class Observation:
    """A read-only observation, never a placeholder for an unavailable event."""
    rows: tuple[Signal, ...]
    eventful: bool
    read_scope: str
    reason: str | None = None

    def __post_init__(self):
        if not _text(self.read_scope) or type(self.eventful) is not bool:
            raise ValueError("invalid observation scope/event flag")
        if not isinstance(self.rows, tuple):
            raise ValueError("rows must be immutable")
        if not self.eventful:
            if self.rows or not _text(self.reason):
                raise ValueError("missing observation needs an explicit reason, not numbers")
            return
        if self.reason is not None or not 1 <= len(self.rows) <= MAX_ROWS:
            raise ValueError("invalid available observation")
        keys = set()
        for x in self.rows:
            if (not isinstance(x, Signal) or not _text(x.key) or x.key in keys
                    or not _number(x.value) or not _number(x.tolerance) or x.tolerance <= 0):
                raise ValueError("invalid or duplicate signal")
            keys.add(x.key)


@dataclass(frozen=True)
class Drift:
    available: bool
    ratio: float | None
    worst_key: str | None
    violations: int
    reason: str | None = None


def drift(anchor: Observation, sample: Observation) -> Drift:
    """Max per-row normalized drift; exact identity, scope and budget required."""
    if not anchor.eventful:
        raise ValueError("anchor is unqualified")
    if anchor.read_scope != sample.read_scope:
        return Drift(False, None, None, 0, "read_scope_mismatch")
    if not sample.eventful:
        return Drift(False, None, None, 0, sample.reason)
    if tuple((x.key, x.tolerance) for x in anchor.rows) != tuple(
            (x.key, x.tolerance) for x in sample.rows):
        return Drift(False, None, None, 0, "signal_identity_or_budget_mismatch")
    ratios = [abs(x.value - y.value) / x.tolerance
              for x, y in zip(anchor.rows, sample.rows)]
    if not all(math.isfinite(x) for x in ratios):
        return Drift(False, None, None, 0, "nonfinite_normalized_drift")
    worst = max(range(len(ratios)), key=ratios.__getitem__)
    return Drift(True, ratios[worst], anchor.rows[worst].key,
                 sum(x > 1 for x in ratios))


@dataclass(frozen=True)
class Cut:
    name: str
    tick: int
    observation: Observation
    snapshot_verified: bool


@dataclass(frozen=True)
class Localization:
    status: str
    first_violated: str | None
    last_verified_stable: str | None
    contiguous: bool
    missing_before: tuple[str, ...]
    trace: tuple[tuple[str, Drift], ...]


def localize(anchor: Observation, declared: tuple[str, ...], cuts: tuple[Cut, ...]) -> Localization:
    """First *observed* crossing, not a proof of a single causal writer.

    Missing cuts are retained. Even if a later cut is stable, the first
    observed crossing is not silently discarded or the anchor rebased.
    """
    if (not isinstance(declared, tuple) or not 1 <= len(declared) <= MAX_CUTS
            or any(not _text(x) for x in declared) or len(set(declared)) != len(declared)
            or not isinstance(cuts, tuple) or tuple(x.name for x in cuts) != declared):
        raise ValueError("cuts must match predeclared sequence exactly")
    if any(type(x.tick) is not int or x.tick < 0 or type(x.snapshot_verified) is not bool for x in cuts):
        raise ValueError("invalid cut clock or verification")
    if any(b.tick < a.tick for a, b in zip(cuts, cuts[1:])):
        raise ValueError("nonmonotonic physical clock")
    if not anchor.eventful:
        raise ValueError("unqualified fixed anchor")
    results = tuple((x.name, drift(anchor, x.observation) if x.snapshot_verified
                     else Drift(False, None, None, 0, "snapshot_unverified")) for x in cuts)
    last_stable, missing = None, []
    for name, result in results:
        if not result.available:
            missing.append(name)
        elif result.ratio > 1:
            return Localization("observed_crossing" if not missing else "crossing_with_gap",
                                name, last_stable, not missing and last_stable is not None,
                                tuple(missing), results)
        else:
            last_stable = name
    return Localization("unresolved_missing" if missing else "no_observed_crossing",
                        None, last_stable, False, tuple(missing), results)


@dataclass(frozen=True)
class RoleLoss:
    position: int
    target: int
    prefix: tuple[int, ...]
    loss: float | None
    eventful: bool


@dataclass(frozen=True)
class RolePanel:
    case: str
    roles: tuple[RoleLoss, ...]
    read_scope: str


def _roles(panel):
    if (not isinstance(panel, RolePanel) or not _text(panel.case)
            or not _text(panel.read_scope) or not isinstance(panel.roles, tuple)
            or len(panel.roles) != 2):
        return False
    for i, x in enumerate(panel.roles):
        if (not isinstance(x, RoleLoss) or type(x.position) is not int or x.position != i
                or type(x.target) is not int or x.target < 0
                or not isinstance(x.prefix, tuple)
                or x.prefix != tuple(y.target for y in panel.roles[:i])
                or type(x.eventful) is not bool
                or (x.eventful and (not _number(x.loss) or x.loss < 0))
                or (not x.eventful and x.loss is not None)):
            return False
    return panel.roles[0].target != panel.roles[1].target


def _identity(p):
    return p.case, tuple((x.position, x.target, x.prefix) for x in p.roles)


@dataclass(frozen=True)
class Admission:
    status: str
    reasons: tuple[str, ...]
    old: Drift
    new_gain: float | None

    @property
    def accepted(self):
        return self.status == "accepted_research_candidate"


def admit_wave(anchor: Observation, endpoint: Observation, *,
               pre_new: RolePanel, post_new: RolePanel, credit: RolePanel,
               expected_origin: str, actual_origin: str, restored: bool,
               minimum_gain: float = 1e-6) -> Admission:
    """Reject-only wave gate: no partial physical credit, rebase or commit.

    Actual training loss is not substituted for the before/after teacher
    loss; both CONTINUE and STOP must be available and role matched. Neither
    heldout responses nor a local active-column objective enter admission.
    """
    if not _number(minimum_gain) or minimum_gain <= 0:
        raise ValueError("minimum_gain must be positive and finite")
    result = drift(anchor, endpoint)
    reasons: list[str] = []
    gain = None
    if not _text(expected_origin) or expected_origin != actual_origin or restored is not True:
        reasons.append("origin_or_rollback_unverified")
    if not result.available:
        reasons.append("old_read_unavailable")
    elif result.ratio > 1:
        reasons.append("old_budget_violated")
    if not all(_roles(x) for x in (pre_new, post_new, credit)):
        reasons.append("invalid_role_panel")
    elif not (_identity(pre_new) == _identity(post_new) == _identity(credit)
              and pre_new.read_scope == post_new.read_scope == anchor.read_scope
              and credit.read_scope == "physical_training_receipt"):
        reasons.append("role_or_scope_mismatch")
    else:
        if not all(x.eventful for x in credit.roles):
            reasons.append("physical_training_credit_unavailable")
        if not all(x.eventful for p in (pre_new, post_new) for x in p.roles):
            reasons.append("new_teacher_read_unavailable")
        else:
            changes = [a.loss - b.loss for a, b in zip(pre_new.roles, post_new.roles)]
            gain = sum(changes)
            if not math.isfinite(gain):
                gain = None
                reasons.append("nonfinite_gain")
            elif any(x < 0 for x in changes):
                reasons.append("new_role_regressed")
            elif gain < minimum_gain:
                reasons.append("new_gain_insufficient")
    return Admission("rejected" if reasons else "accepted_research_candidate",
                     tuple(reasons), result, gain)


class RollbackError(RuntimeError):
    """No further experiment is authorized on a failed owner restoration."""


T = TypeVar("T")
S = TypeVar("S")


def isolated_trial(*, capture: Callable[[], S], fingerprint: Callable[[], str],
                   restore: Callable[[S], None], work: Callable[[], T]) -> tuple[T, str]:
    """Always restore the source owner; return no outcome if restoration fails."""
    origin = fingerprint()
    if not _text(origin):
        raise ValueError("empty origin fingerprint")
    snapshot = capture()
    try:
        if fingerprint() != origin:
            raise RollbackError("capture changed the owner")
        result = work()
    finally:
        try:
            restore(snapshot)
            if fingerprint() != origin:
                raise RollbackError("exact trial origin not restored")
        except Exception as exc:
            raise RollbackError("FAIL CLOSED: trial rollback failed") from exc
    return result, origin
