"""External, revocable CAM evaluation leases and actual native transaction identity.

ContextVars transport a reference, never authority: copy_context and asyncio
tasks can copy that reference indefinitely. Both the actual transaction registry
and a shared lease lifetime must admit a call. Nothing here is an owner field,
checkpoint input, or authorization to mutate a receiver. A top-level trial may
span sequential actual evaluations; a nested trial is restricted to its
containing transaction and descendants.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import threading

_LOCK = threading.RLock()
_TRANSACTIONS = ContextVar("cam_actual_evaluation_transactions", default=())
_LOCAL_LEASES = ContextVar("cam_local_evaluation_leases", default=())
# Strong references exist only while the matching transaction/lease is active.
# Keys use identity, not caller-overridable equality/hash.
_OWNERS = {}
_LEASES = {}


def _execution():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return threading.current_thread(), task


def _depth(owner):
    value = getattr(owner, "_evaluation_depth", 0)
    if type(value) is not int or value < 0:
        raise RuntimeError("Invalid native read-only evaluation depth")
    return value


@dataclass(eq=False)
class _Transaction:
    owner: object | None
    owner_id: int
    execution: tuple
    parent: _Transaction | None
    depth: int
    active: bool = True
    ready: bool = False


def _actual(owner):
    """Call under lock: only the current, entered, exact owner is admissible."""
    frames = _TRANSACTIONS.get()
    stack = _OWNERS.get(id(owner))
    if not frames or not stack:
        return None
    tx = frames[-1]
    if (tx.owner is not owner or stack[-1] is not tx or not tx.active or not tx.ready
            or tx.execution != _execution() or _depth(owner) != tx.depth
            or getattr(owner, "learning_enabled", None) is not False):
        return None
    return tx


@contextmanager
def _reserve_transaction(owner):
    execution = _execution()
    key = id(owner)
    with _LOCK:
        leases = _LEASES.get(key, {})
        if any(lease.execution != execution for lease in leases.values()):
            raise RuntimeError("Native read-only evaluation lease belongs to another thread/task")
        if any(lease not in _LOCAL_LEASES.get() for lease in leases.values()):
            raise RuntimeError("Native read-only evaluation lease is not present in this execution context")
        if leases and any(frame.owner_id == key and not frame.active for frame in _TRANSACTIONS.get()):
            raise RuntimeError("CAM read-only evaluation cannot reuse a retired transaction context")
        stack = _OWNERS.get(key, [])
        parent = stack[-1] if stack else None
        if parent is not None and _actual(owner) is not parent:
            raise RuntimeError("Native read-only evaluation owner is busy in another transaction/context")
        if _depth(owner) != len(stack):
            raise RuntimeError("Native read-only evaluation depth does not match actual transaction")
        tx = _Transaction(owner, key, execution, parent, len(stack) + 1)
        # Discard stale frames copied from completed transactions; they never
        # grant a new lease or make an unrelated later evaluation nested.
        live = tuple(frame for frame in _TRANSACTIONS.get()
                     if frame.active and frame.execution == execution)
        token = _TRANSACTIONS.set((*live, tx))
        _OWNERS.setdefault(key, []).append(tx)
    try:
        yield tx
    finally:
        # Revoke the shared object before resetting a context-local token.
        # Another copied Context can still see tx but cannot enter it.
        with _LOCK:
            tx.ready = tx.active = False
            stack = _OWNERS[key]
            if stack[-1] is not tx:
                raise RuntimeError("Native read-only evaluation transaction exit out of order")
            stack.pop()
            if not stack:
                del _OWNERS[key]
            # A user-retained copied Context must not pin the whole owner or
            # Task indefinitely after legitimate rollback and deregistration.
            tx.owner=None;tx.execution=();tx.parent=None
        _TRANSACTIONS.reset(token)


def tracked_evaluation(method):
    """Decorate the genuine Flat evaluation context manager, not a depth flag.

    Reserve before the native snapshot and revoke before rollback begins.
    The reservation remains held until the native restore finishes, including
    exceptional exits. No lease metadata enters runtime-state serialization.
    """
    @wraps(method)
    @contextmanager
    def wrapped(owner, *args, **kwargs):
        with _reserve_transaction(owner) as tx:
            with method(owner, *args, **kwargs) as result:
                with _LOCK:
                    if (result is not owner or _depth(owner) != tx.depth
                            or getattr(owner, "learning_enabled", None) is not False):
                        raise RuntimeError("Native read-only evaluation failed to enter its actual transaction")
                    tx.ready = True
                try:
                    yield result
                finally:
                    with _LOCK:
                        tx.ready = False
    return wrapped


@dataclass(eq=False)
class EvaluationLease:
    owner: object | None
    kind: str
    execution: tuple
    bound: _Transaction | None
    active: bool = True

    def transaction(self, owner):
        """Return the exact active transaction; invalid live uses fail closed."""
        with _LOCK:
            if not self.active or self.owner is not owner:
                return None
            if (self.execution != _execution()
                    or self not in _LOCAL_LEASES.get()
                    or _LEASES.get(id(owner), {}).get(self.kind) is not self):
                raise RuntimeError("CAM read-only evaluation lease belongs to another thread/task/context")
            actual = _actual(owner)
            if actual is None:
                raise RuntimeError("CAM interventions require actual native read-only evaluation")
            if self.bound is not None:
                cur = actual
                while cur is not None and cur is not self.bound:
                    cur = cur.parent
                if cur is None or not self.bound.active or not self.bound.ready:
                    raise RuntimeError("CAM read-only evaluation lease escaped its enclosing transaction")
            return actual

    def permits(self, owner):
        return self.transaction(owner) is not None

    def revoke(self):
        # Shared revocation is visible to every copied ContextVar reference.
        with _LOCK:
            if not self.active:
                return
            self.active = False
            _LOCAL_LEASES.set(tuple(lease for lease in _LOCAL_LEASES.get() if lease.active))
            by_kind = _LEASES.get(id(self.owner))
            if by_kind is not None and by_kind.get(self.kind) is self:
                del by_kind[self.kind]
                if not by_kind:
                    del _LEASES[id(self.owner)]
            self.owner=None;self.bound=None;self.execution=()


def open_evaluation_lease(owner, kind, *, nested=None):
    """A nested lease binds the current actual transaction; top-level spans
    multiple later sequential transactions in the original thread/task.
    A copied live context cannot open another same-kind scope for this owner.
    """
    with _LOCK:
        depth = _depth(owner)
        actual = _actual(owner)
        is_nested = actual is not None
        if ((nested is not None and (type(nested) is not bool or nested is not is_nested))
                or bool(depth) != is_nested
                or (_OWNERS.get(id(owner)) and not is_nested)):
            raise ValueError("CAM trial has the wrong actual native read-only evaluation boundary")
        execution = _execution()
        current = _LEASES.get(id(owner), {})
        local=tuple(lease for lease in _LOCAL_LEASES.get() if lease.active)
        if (kind in current or any(x.execution != execution or x not in local
                                  for x in current.values())):
            raise ValueError("One exact CAM read-only evaluation lease per owner and kind required")
        if not current:
            # Explicit new authorization may be made in a context copied
            # from an old completed trial. Remove its retired transaction
            # frames so it cannot impersonate old ancestry.
            _TRANSACTIONS.set(tuple(frame for frame in _TRANSACTIONS.get() if frame.active))
        lease = EvaluationLease(owner, kind, execution, actual)
        _LEASES.setdefault(id(owner), {})[kind] = lease
        _LOCAL_LEASES.set((*local,lease))
        return lease
