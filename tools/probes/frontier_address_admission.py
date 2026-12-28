"""Frontier 02.5: write allocation != contextual address admission.

A detached immutable ledger. It changes no output-vocabulary IDs, decoder
ranks, model weights, training targets or physical credit. A native adapter
uses the admitted view only for the contextual address/cue route.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from tools.probes.frontier_causal_stability import Admission, RoleLoss, RolePanel

MAX_ADDRESSES = 65536


def _ids(values, *, empty=False):
    if (not isinstance(values, tuple) or not (0 if empty else 1) <= len(values) <= MAX_ADDRESSES
            or any(type(x) is not int or x < 0 for x in values)
            or len(set(values)) != len(values)):
        raise ValueError("invalid ordered address registry")
    return values


@dataclass(frozen=True)
class AddressLedger:
    """The source roster is grandfathered; new columns are pending by default."""
    registered: tuple[int, ...]
    admitted: tuple[int, ...]

    def __post_init__(self):
        _ids(self.registered)
        _ids(self.admitted, empty=True)
        allowed = set(self.admitted)
        if tuple(x for x in self.registered if x in allowed) != self.admitted:
            raise ValueError("admitted addresses must be an ordered subset of registry")

    @classmethod
    def from_source(cls, registered: tuple[int, ...]) -> AddressLedger:
        return cls(registered, registered)

    @property
    def pending(self) -> tuple[int, ...]:
        admitted = set(self.admitted)
        return tuple(x for x in self.registered if x not in admitted)

    def allocate(self, actual_registry: tuple[int, ...]) -> AddressLedger:
        """Observe actual append-only allocation. Never mutate the owner."""
        _ids(actual_registry)
        if actual_registry[:len(self.registered)] != self.registered:
            raise ValueError("address identity/order changed")
        return AddressLedger(actual_registry, self.admitted)

    def context_view(self, requested: tuple[int, ...]) -> tuple[int, ...]:
        """Restrict only a native readout/context candidate list, preserving order."""
        _ids(requested, empty=True)
        registered = set(self.registered)
        if any(x not in registered for x in requested):
            raise ValueError("context used an unregistered address")
        eligible = set(self.admitted)
        return tuple(x for x in requested if x in eligible)


@dataclass(frozen=True)
class ReleaseEvidence:
    token: int
    physical: RolePanel
    actual_writer_changed: bool
    full_mesh_verified: bool
    same_owner_read: bool
    admission: Admission
    quarantined_admission: Admission


@dataclass(frozen=True)
class Release:
    status: str
    reasons: tuple[str, ...]
    ledger: AddressLedger

    @property
    def authorized(self):
        return self.status == "research_release_eligible"


def release(ledger: AddressLedger, ev: ReleaseEvidence) -> Release:
    """Conservative all-role physical/anchor/new-loss contract.

    A release is a research authorization only. The caller must still keep
    the exact owner and evaluate the actual released-context candidate.
    This does not install an address or persist a checkpoint.
    """
    reasons = []
    if type(ev.token) is not int or ev.token not in ledger.pending:
        reasons.append("address_not_pending")
    p = ev.physical
    roles = getattr(p, "roles", ())
    if (not isinstance(p, RolePanel) or not isinstance(p.case, str) or not p.case
            or p.read_scope != "physical_training_receipt"
            or not isinstance(roles, tuple) or len(roles)!=2
            or any(not isinstance(r,RoleLoss) or r.eventful is not True or type(r.loss) not in (int,float)
                   or not math.isfinite(r.loss) or r.loss < 0 for r in roles)
            or tuple(r.position for r in roles)!=(0,1)
            or roles[0].target!=ev.token or roles[1].target==ev.token
            or roles[0].prefix!=() or roles[1].prefix!=(ev.token,)):
        reasons.append("physical_role_credit_unavailable_or_mismatched")
    if ev.actual_writer_changed is not True:
        reasons.append("native_target_write_unverified")
    if ev.full_mesh_verified is not True:
        reasons.append("full_mesh_unverified")
    if ev.same_owner_read is not True:
        reasons.append("same_owner_unverified")
    def admitted(a):
        return (isinstance(a,Admission) and a.accepted and not a.reasons
                and a.old.available is True and type(a.old.ratio) in (float,int)
                and math.isfinite(a.old.ratio) and 0 <= a.old.ratio <= 1
                and type(a.new_gain) in (float,int) and math.isfinite(a.new_gain)
                and a.new_gain >= 1e-6)
    if not admitted(ev.admission):
        reasons.append("whole_wave_admission_failed")
    if not admitted(ev.quarantined_admission):
        reasons.append("quarantined_endpoint_admission_failed")
    if reasons:
        return Release("quarantined",tuple(reasons),ledger)
    eligible=set(ledger.admitted)|{ev.token}
    return Release("research_release_eligible",(),
                   AddressLedger(ledger.registered,tuple(x for x in ledger.registered if x in eligible)))
