"""Detached lease for the archived HMCE2 Wave3 component only.
No default activation or authority claim. Caller must install exactly the
archived component in an isolated disposable process.
"""
from contextlib import contextmanager
import asyncio
import os
import threading
from ziwago.core.dendrite import DendriticTree
from ziwago.core.dendritic_binding import BranchBinding, BranchProfile, _ACTIVE

def _actor():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return os.getpid(), threading.current_thread(), task

class RevocableBinding:
    """One-use exact-owner lease, bounded before applying an experimental shift.

    No native rollback claim: a caller may still invoke stock tree.step after
    revocation. Closed/copied scopes cannot alter the binding or capture;
    exhaustion ends experimental modulation rather than silently dropping
    evidence. This is a cooperative harness, not a sandbox against Python
    mutation or arbitrary forged native callbacks.
    """
    def __init__(self, owners, profile, *, mode, grant=False, max_mv=6.,
                 only=None, max_rows=4096):
        if (type(owners) is not tuple or not 1 <= len(owners) <= 64
                or any(type(o) is not DendriticTree for o in owners)):
            raise ValueError("one to 64 exact archived native owners")
        if type(mode) is not str or type(max_rows) is not int or not 1 <= max_rows <= 65536:
            raise ValueError("bounded exact mode/row budget")
        self.__binding = BranchBinding(owners, profile, mode=mode, grant=grant,
                                       max_mv=max_mv, only=only, record=True)
        self.__actor = _actor()
        self.__max_rows = max_rows
        self.__phase = "new"
        self.__pending = None
        self.__calls = 0

    @property
    def status(self):
        return self.__phase

    @property
    def rows(self):
        # Caller gets immutable outer tuple and fresh recursively independent data.
        import copy
        return tuple(copy.deepcopy(self.__binding.receipts))

    def _live(self):
        return (self.__phase == "active" and _actor() == self.__actor
                and _ACTIVE.get() is self)

    def index(self, tree):
        if not self._live():
            return None
        if self.__pending is not None:
            # A previously issued native shift did not complete observe.
            self.__phase = "failed"
            self.__pending = None
            return None
        if self.__calls >= self.__max_rows:
            self.__phase = "exhausted"
            return None
        return self.__binding.index(tree)

    def shift(self, tree, raw):
        if self.index(tree) is None:
            return None
        self.__calls += 1
        self.__pending = (tree, raw)
        try:
            return self.__binding.shift(tree, raw)
        except BaseException:
            self.__phase = "failed"
            self.__pending = None
            raise

    def observe(self, tree, raw, shift, voltage, on, drive, soma):
        if not self._live():
            return
        pending = self.__pending
        if pending is None or pending[0] is not tree or pending[1] is not raw:
            self.__phase = "failed"
            self.__pending = None
            raise RuntimeError("unissued branch observation")
        self.__pending = None
        try:
            self.__binding.observe(tree, raw, shift, voltage, on, drive, soma)
        except BaseException:
            self.__phase = "failed"
            raise
        if self.__calls >= self.__max_rows:
            self.__phase = "exhausted"

    @contextmanager
    def activate(self):
        if self.__phase != "new" or _actor() != self.__actor:
            raise RuntimeError("binding lease not fresh/current actor")
        self.__phase = "active"
        tok = _ACTIVE.set(self)
        try:
            yield self
        finally:
            if self.__phase == "active":
                self.__phase = "closed" if self.__pending is None else "failed"
            self.__pending = None
            _ACTIVE.reset(tok)
