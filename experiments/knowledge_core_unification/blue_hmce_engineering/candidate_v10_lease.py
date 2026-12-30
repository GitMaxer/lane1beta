"""Experimental lease wrapper for frozen V10; no native hooks or output authority.

Scope: ordinary public API misuse/concurrency, not adversarial Python reflection.
The underlying adapter remains responsible for physical-event provenance.
"""
from __future__ import annotations
import asyncio
import contextlib
import functools
import threading
from candidate_v10 import CandidateV10, Flags, _Owner, require

def _task():
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None

class _TaskOwner(_Owner):
    def __init__(self, *args, **kwargs):
        self._task = _task()
        super().__init__(*args, **kwargs)
    def check(self):
        super().check()
        require(self._task is _task(), "live owner asyncio task scope")

class LeasedCandidateV10(CandidateV10):
    """Fixed lifetime Flags and nonblocking owner/config lease.

    Configuration calls may nest for existing V10 helper composition, but
    owner opening, callbacks, a foreign thread/task, or a suspended owner
    cannot open a competing scope or alter configuration via public methods.
    """
    def __init__(self, flags=Flags()):
        self._lease_lock = threading.RLock()
        self._lease_phase = "idle"
        self._config_task = None
        super().__init__(flags)

    @property
    def flags(self):
        return self._fixed_flags

    @flags.setter
    def flags(self, flags):
        require(not hasattr(self, "_fixed_flags"), "immutable V10 lifetime flags")
        require(type(flags) is Flags, "exact config flags")
        self._fixed_flags = flags

    @contextlib.contextmanager
    def _configuration(self):
        require(self._lease_lock.acquire(blocking=False), "competing owner/config lease")
        entered = False
        try:
            require(self._lease_phase == "idle" or
                    (self._lease_phase == "configuring" and self._config_task is _task()),
                    "owner opening/live prohibits configuration")
            if self._lease_phase == "idle":
                self._lease_phase = "configuring"
                self._config_task = _task()
                entered = True
            yield
        finally:
            if entered:
                self._config_task = None
                self._lease_phase = "idle"
            self._lease_lock.release()

    @contextlib.contextmanager
    def owner_scope(self, core, digest_fn, provider_sha, *, evidence="native_adapter"):
        require(self._lease_lock.acquire(blocking=False), "competing owner/config lease")
        entered = False
        owner = None
        try:
            require(self._lease_phase == "idle", "competing or reentrant owner/config lease")
            self._no_active()
            self._lease_phase = "opening"
            entered = True
            owner = _TaskOwner(core,digest_fn,provider_sha,evidence)
            self._owner = owner
            self._lease_phase = "live"
            yield owner
        finally:
            if entered:
                if self._tx is not None:
                    self._tx.closed = True
                self._tx = None
                if owner is not None:
                    owner.closed = True
                self._owner = None
                self._lease_phase = "idle"
            self._lease_lock.release()

def _guard_configuration(method):
    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        with self._configuration():
            return method(self,*args,**kwargs)
    return guarded

# Complete public V10 configuration surface. Read-only snapshot/delivery methods
# retain original contract; public begin_source checks existing owner/task.
CONFIG_METHODS = ("enroll_v7","attach_v7_property","configure_v8",
                  "append_v8_window","admit_observed_v8_window",
                  "correct_observed_v8","revise_v8","configure_v9")
for _name in CONFIG_METHODS:
    setattr(LeasedCandidateV10, _name,
            _guard_configuration(getattr(CandidateV10,_name)))
