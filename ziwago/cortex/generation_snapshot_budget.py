"""Private CPU generation snapshot memory policy, scoped to native evaluation.

The budget counts only transient uncompressed tensor payload eligible for the
existing compressed synapse codec. It is not a process RSS or total runtime
memory limit; all other snapshot, rollback and allocator costs still apply.
No policy state is attached to the physical organism or checkpoint.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import weakref

import torch


_EVALUATION = ContextVar("generation_snapshot_evaluation_budget", default=None)
_GENERATION = ContextVar("generation_snapshot_active_budget", default=None)
_OWNERS = weakref.WeakKeyDictionary()
_ORDINARY_EVALUATIONS = weakref.WeakKeyDictionary()
_OWNERS_LOCK = threading.RLock()


def current_task_ref():
    """Weak task identity, or None in ordinary synchronous execution."""
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return None if task is None else weakref.ref(task)


def matching_task(task_ref):
    current = current_task_ref()
    if task_ref is None or current is None:
        return task_ref is None and current is None
    task = task_ref()
    return task is not None and task is current()


class GenerationSnapshotBudget:
    """One read-only evaluation's private CPU snapshot payload allowance.

    ``max_uncompressed_bytes=0`` explicitly keeps existing compression. A
    whole eligible snapshot is unpacked only if its unique clone payload fits
    the remaining allowance. Existing compressed snapshots cost no allowance;
    overlapping live *unpacked* snapshots are charged until their actual
    tensors die. ``report()`` is an accounting receipt, not measured RSS.
    Use a fresh policy for every top-level evaluation.
    """

    def __init__(self, max_uncompressed_bytes: int):
        if type(max_uncompressed_bytes) is not int or max_uncompressed_bytes < 0:
            raise ValueError("max_uncompressed_bytes must be a nonnegative integer")
        self._limit = max_uncompressed_bytes
        self._lock = threading.RLock()
        self._used = False
        self._active = False
        self._thread = None
        self._task = None
        self._owner = None
        self._moe = None
        self._generation = None
        self._live = 0
        self._peak = 0
        self._unpacked_snapshots = 0
        self._packed_budget = 0
        self._packed_unsupported = 0
        self._no_eligible = 0
        self._accounting_valid = True

    def report(self) -> dict:
        with self._lock:
            return {
                "schema": "generation-snapshot-budget.v1",
                "max_uncompressed_payload_bytes": self._limit,
                "live_uncompressed_payload_bytes": self._live,
                "peak_reserved_payload_bytes": self._peak,
                "unpacked_snapshots": self._unpacked_snapshots,
                "packed_budget_fallbacks": self._packed_budget,
                "packed_unsupported_fallbacks": self._packed_unsupported,
                "snapshots_without_eligible_payload": self._no_eligible,
                "evaluation_active": self._active,
                "accounting_valid": self._accounting_valid,
            }

    def _reserve(self, amount: int) -> bool:
        with self._lock:
            if not self._active or self._generation is None or not self._accounting_valid:
                self._packed_unsupported += 1
                return False
            if amount > self._limit - self._live:
                self._packed_budget += 1
                return False
            self._live += amount
            self._peak = max(self._peak, self._live)
            return True

    def _release(self, amount: int) -> None:
        with self._lock:
            if amount > self._live:
                # An optional accounting ledger must never interrupt native
                # rollback/finalization. Fail closed for all subsequent
                # unpacking and expose that its receipt cannot be trusted.
                self._accounting_valid = False
                return
            self._live -= amount

    def _track(self, tensor: torch.Tensor, amount: int) -> None:
        # Track the owned storage, not merely one tensor wrapper: a retained
        # view or exceptional traceback can still own the payload after the
        # original clone object dies. The finalizer retains only this ledger.
        weakref.finalize(tensor.untyped_storage(), self._release, amount)

    def _note(self, status: str) -> None:
        with self._lock:
            if status == "unpacked":
                self._unpacked_snapshots += 1
            elif status == "unsupported":
                self._packed_unsupported += 1
            elif status == "empty":
                self._no_eligible += 1
            else:
                raise ValueError("Unrecognized generation snapshot status")


def _owner_budget(owner):
    with _OWNERS_LOCK:
        budget = _OWNERS.get(owner)
        if budget is None:
            # Sharing a physical MoE with another active owner is not an
            # independent evaluation. Fail before any imprint/rollback write.
            moe = getattr(owner, "moe_cortex", None)
            if any(row._active and row._moe() is moe for row in _OWNERS.values()):
                raise RuntimeError("Another active snapshot-budget owner shares the cortical receiver")
    if budget is None:
        return None
    if (not budget._active or budget._thread != threading.get_ident()
            or not matching_task(budget._task) or _EVALUATION.get() is not budget):
        raise RuntimeError("Generation snapshot budget belongs to another or expired evaluation context")
    return budget


def _require_cpu_moe(moe) -> None:
    router = getattr(moe, "w_router", None)
    if not isinstance(router, torch.Tensor) or router.device.type != "cpu":
        raise ValueError("Generation snapshot budget requires a CPU cortical owner")
    # Reject mixed-device synaptic paths at admission too. Other runtime
    # tensors retain their ordinary checkpoint/rollback storage semantics.
    for col in moe.columns:
        for name in ("w_ff", "w_fb", "w_rec"):
            syn = getattr(col, name)
            for field in ("u_syn", "eligibility"):
                value = getattr(syn, field, None)
                if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                    raise ValueError("Generation snapshot budget does not admit mixed-device synapses")


@contextmanager
def evaluation_generation_budget(owner, budget):
    """Admit an optional exact-owner evaluation lease; never write the owner."""
    current = _owner_budget(owner)
    if budget is None:
        # Existing nested same-owner evaluation shares its active budget.
        # Record ordinary scopes without changing their behavior so an
        # explicit lease cannot attach to a receiver already under another
        # ordinary evaluation. Different isolated owners remain independent.
        if current is not None:
            yield
            return
        moe = getattr(owner, "moe_cortex", None)
        try:
            receiver = weakref.ref(moe)
        except TypeError:
            # Leave malformed/legacy default owners to normal admission.
            yield
            return
        token = object()
        with _OWNERS_LOCK:
            if any(row._active and row._moe() is moe for row in _OWNERS.values()):
                raise RuntimeError("Another active snapshot-budget owner shares the cortical receiver")
            _ORDINARY_EVALUATIONS.setdefault(owner, {})[token] = receiver
        try:
            yield
        finally:
            with _OWNERS_LOCK:
                ordinary = _ORDINARY_EVALUATIONS.get(owner)
                if ordinary is not None:
                    ordinary.pop(token, None)
                    if not ordinary:
                        del _ORDINARY_EVALUATIONS[owner]
        return
    if type(budget) is not GenerationSnapshotBudget:
        raise TypeError("generation_snapshot_budget must be a GenerationSnapshotBudget")
    if current is not None or int(getattr(owner, "_evaluation_depth", 0)):
        raise RuntimeError("A generation snapshot budget must start at top-level evaluation")
    enclosing = _EVALUATION.get()
    if enclosing is not None and enclosing._active:
        raise RuntimeError("Nested explicit generation snapshot budgets are unsupported")
    moe = owner.moe_cortex
    _require_cpu_moe(moe)
    with _OWNERS_LOCK, budget._lock:
        if any(ref() is moe for rows in _ORDINARY_EVALUATIONS.values() for ref in rows.values()):
            raise RuntimeError("Generation snapshot budget cannot attach to an already evaluated cortical receiver")
        if (owner in _OWNERS or budget._used
                or any(row._active and row._moe() is moe for row in _OWNERS.values())):
            raise RuntimeError("Generation snapshot budget is already active or was previously used")
        budget._used = True
        budget._active = True
        budget._thread = threading.get_ident()
        budget._task = current_task_ref()
        budget._owner = weakref.ref(owner)
        budget._moe = weakref.ref(moe)
        _OWNERS[owner] = budget
    token = _EVALUATION.set(budget)
    try:
        yield
    finally:
        # Invalidate mutable lease before resetting ContextVar. A copied
        # context can retain the object but cannot revive its authority.
        with _OWNERS_LOCK, budget._lock:
            budget._generation = None
            budget._active = False
            if _OWNERS.get(owner) is budget:
                del _OWNERS[owner]
        _EVALUATION.reset(token)


@contextmanager
def generation_snapshot_scope(owner, beam_width, branch_factor):
    """Bind budget to one actual greedy generation, before online teaching."""
    budget = _owner_budget(owner)
    if budget is None:
        # Foreign generation nested in an active scope must not inherit the
        # caller's generation nonce. The stock packing lease still applies.
        token = _GENERATION.set(None)
        try:
            yield
        finally:
            _GENERATION.reset(token)
        return
    if beam_width != 1 or branch_factor != 1:
        raise ValueError("Generation snapshot budget supports only greedy single-path generation")
    if int(getattr(owner, "_evaluation_depth", 0)) <= 0 or torch.is_grad_enabled():
        raise RuntimeError("Generation snapshot budget requires active read-only no-grad evaluation")
    if budget._moe() is not owner.moe_cortex:
        raise RuntimeError("Generation snapshot budget cortical owner changed")
    _require_cpu_moe(owner.moe_cortex)
    with budget._lock:
        if budget._generation is not None:
            raise RuntimeError("Nested generation in one snapshot budget is unsupported")
        nonce = object()
        budget._generation = nonce
    token = _GENERATION.set((budget, nonce))
    try:
        yield
    finally:
        with budget._lock:
            if budget._generation is nonce:
                budget._generation = None
        _GENERATION.reset(token)


def active_generation_budget(moe):
    """Select only the live exact lease; stale/foreign copies retain packing."""
    entry = _GENERATION.get()
    if entry is None:
        return None
    budget, nonce = entry
    with budget._lock:
        owner = budget._owner() if budget._owner is not None else None
        if (not budget._active or budget._thread != threading.get_ident()
                or not matching_task(budget._task) or _EVALUATION.get() is not budget or budget._generation is not nonce
                or owner is None or budget._moe() is not moe
                or getattr(owner, "moe_cortex", None) is not moe):
            return None
    return budget
