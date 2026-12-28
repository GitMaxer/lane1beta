"""Public Flat.step dispatch at the production lease boundary (component only).

No native cortex/organism is constructed: the genuine public Flat.step and
_require_life run on a small dispatch receiver, with an explicit tick sentinel.
These tests establish rejection *before entry to the physical driver*, not
actual physiological rollback or a general concurrent external writer sandbox.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import Context, copy_context
from types import SimpleNamespace
import pytest
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.evaluation_ownership import (
    tracked_evaluation, require_evaluation_access, _OWNERS, _RECEIVERS, _PROCESS,
)


class DriverBoundary:
    def __init__(self):
        self.cfg = SimpleNamespace(max_step_ticks=4)
        self.calls = []
        self.telemetry_calls = 0

    def tick(self, receiver, x):
        # Deliberately only a component boundary sentinel, not a real native
        # physical tick. Record whether the genuine public method reached it.
        self.calls.append((receiver, x))

    def telemetry(self, receiver):
        self.telemetry_calls += 1
        return {"actual_dispatch_tick_calls": len(self.calls)}


class StepBoundaryReceiver:
    step = Flat.step
    _require_life = Flat._require_life

    def __init__(self):
        self.driver = DriverBoundary()
        self.moe_cortex = SimpleNamespace(n_in=8, w_router=torch.zeros(1, dtype=torch.float32))
        self._evaluation_depth = 0
        self.learning_enabled = True
        self.life_accesses = 0

    @property
    def life(self):
        self.life_accesses += 1
        return self.driver

    @tracked_evaluation
    @contextmanager
    def evaluation_context(self, *, before=None, after=None):
        # Production lease decorator; stand-in snapshot/restore lifecycle.
        if before is not None:
            before()
        old = self.learning_enabled
        self.learning_enabled = False
        self._evaluation_depth += 1
        try:
            yield self
        finally:
            if after is not None:
                after()
            self._evaluation_depth -= 1
            self.learning_enabled = old

    def pin(self):
        return self.life_accesses, len(self.driver.calls), self.driver.telemetry_calls


def refused(receiver, action=None):
    before = receiver.pin()
    with pytest.raises(RuntimeError, match="another or expired evaluation context"):
        (receiver.step if action is None else action)()
    assert receiver.pin() == before


def test_foreign_same_owner_public_step_thread_and_copied_context_before_driver():
    c = StepBoundaryReceiver()
    with c.evaluation_context():
        copied = copy_context()
        with ThreadPoolExecutor(1) as pool:
            refused(c, lambda: pool.submit(c.step).result(timeout=3))
            refused(c, lambda: pool.submit(copied.run, c.step).result(timeout=3))
        refused(c, lambda: Context().run(c.step))
        assert c.pin() == (0, 0, 0)


def test_foreign_distinct_owner_public_step_same_execution_and_thread():
    a, b = StepBoundaryReceiver(), StepBoundaryReceiver()
    with a.evaluation_context():
        refused(b)  # Distinct unreserved native owner shares process RNG.
        with ThreadPoolExecutor(1) as pool:
            refused(b, lambda: pool.submit(b.step).result(timeout=3))
        assert b.pin() == (0, 0, 0)


def test_foreign_async_child_public_step_before_driver():
    c = StepBoundaryReceiver()
    async def run():
        async def child():
            return c.step()
        with c.evaluation_context():
            before = c.pin()
            with pytest.raises(RuntimeError, match="another or expired evaluation context"):
                await asyncio.create_task(child())
            assert c.pin() == before
    asyncio.run(run())


def test_public_step_during_entry_and_rollback_reservation_not_ready():
    c = StepBoundaryReceiver()
    # The lease remains active from before the snapshot through actual scope
    # exit, but native access is not ready in either snapshot/rollback phase.
    with c.evaluation_context(before=lambda: refused(c), after=lambda: refused(c)):
        assert c.pin() == (0, 0, 0)
    assert c.pin() == (0, 0, 0)


def test_retired_context_cannot_borrow_new_live_public_step_scope():
    c = StepBoundaryReceiver()
    with c.evaluation_context():
        retired = copy_context()
    with c.evaluation_context():
        refused(c, lambda: retired.run(c.step))
    # With no active evaluation, a fresh ordinary call is allowed; stale
    # context references do not themselves grant or revoke ordinary access.
    assert retired.run(c.step) == {"actual_dispatch_tick_calls": 1}


def test_ordinary_and_same_owner_nested_step_dispatch_unchanged():
    c = StepBoundaryReceiver()
    x = torch.ones(8, dtype=torch.float32)
    assert c.step(x, dt_ms=2) == {"actual_dispatch_tick_calls": 2}
    assert [r is c and p is x for r, p in c.driver.calls] == [True, True]
    with c.evaluation_context():
        with c.evaluation_context():
            assert c.step(dt_ms=1) == {"actual_dispatch_tick_calls": 3}
            r, p = c.driver.calls[-1]
            assert r is c and torch.equal(p, torch.zeros(8)) and p.dtype == torch.float32
    assert c.pin() == (2, 3, 2)


def test_explicit_same_execution_distinct_owner_lifo_step_unchanged():
    a, b = StepBoundaryReceiver(), StepBoundaryReceiver()
    with a.evaluation_context():
        with b.evaluation_context():
            assert b.step() == {"actual_dispatch_tick_calls": 1}
        assert a.step() == {"actual_dispatch_tick_calls": 1}
    assert a.pin() == b.pin() == (1, 1, 1)


def test_existing_ordinary_invalid_dt_rejected_without_tick():
    c = StepBoundaryReceiver()
    for dt in (0, -1, 1.5, 5, float("nan")):
        with pytest.raises(ValueError, match="tick budget"):
            c.step(dt_ms=dt)
    assert len(c.driver.calls) == c.driver.telemetry_calls == 0


@pytest.fixture(autouse=True)
def exact_component_lease_cleanup():
    assert not _PROCESS and not _OWNERS and not _RECEIVERS
    yield
    assert not _PROCESS and not _OWNERS and not _RECEIVERS
