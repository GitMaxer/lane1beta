"""Pure stdlib lease mechanics; no actual native owner, RNG or Torch import."""
from contextlib import contextmanager
from contextvars import Context, copy_context
from concurrent.futures import ThreadPoolExecutor
import asyncio
import unittest
from ziwago.organism.evaluation_ownership import tracked_evaluation,require_evaluation_access,_OWNERS,_RECEIVERS,_PROCESS


class SyntheticLeaseFixture:
    """Only a state-machine fixture, not evidence of native rollback."""
    def __init__(self):self.moe_cortex=object();self._evaluation_depth=0;self.learning_enabled=True;self.snapshots=0;self.restores=0
    @tracked_evaluation
    @contextmanager
    def evaluate(self,*,before=None,after=None,fail_entry=False,fail_exit=False):
        self.snapshots+=1
        if before:before()
        if fail_entry:raise RuntimeError('synthetic snapshot failure')
        old=self.learning_enabled;self.learning_enabled=False;self._evaluation_depth+=1
        try:yield self
        finally:
            if after:after()
            self._evaluation_depth-=1;self.learning_enabled=old;self.restores+=1
            if fail_exit:raise RuntimeError('synthetic restore failure')
    def guarded(self):require_evaluation_access(self);return 'allowed'


def enter(o):
    with o.evaluate():return 'entered'


class ProcessLeasePure(unittest.TestCase):
    def tearDown(self):self.assertEqual((_PROCESS,_OWNERS,_RECEIVERS),([],{},{}))
    def test_exact_lifo_nesting_distinct_and_same_owner(self):
        a,b=SyntheticLeaseFixture(),SyntheticLeaseFixture()
        with a.evaluate():
            self.assertEqual(a.guarded(),'allowed')
            with self.assertRaisesRegex(RuntimeError,'process RNG'):b.guarded()
            with b.evaluate():
                self.assertEqual(b.guarded(),'allowed')
                with self.assertRaisesRegex(RuntimeError,'process RNG'):a.guarded()
                with b.evaluate():self.assertEqual(b._evaluation_depth,2)
            self.assertEqual(a.guarded(),'allowed')
            with a.evaluate():self.assertEqual(a._evaluation_depth,2)
        self.assertEqual(a.guarded(),b.guarded())
    def test_foreign_before_snapshot_and_through_restore_no_block(self):
        a,b=SyntheticLeaseFixture(),SyntheticLeaseFixture()
        def attempt(pool):
            for call in (lambda:enter(b),b.guarded):
                with self.assertRaisesRegex(RuntimeError,'process RNG'):pool.submit(call).result(timeout=2)
            self.assertEqual(b.snapshots,0)
        with ThreadPoolExecutor(1) as pool:
            with a.evaluate(before=lambda:attempt(pool),after=lambda:attempt(pool)):
                attempt(pool);copied=copy_context()
                with self.assertRaisesRegex(RuntimeError,'process RNG'):pool.submit(lambda:copied.run(enter,b)).result(timeout=2)
                with self.assertRaisesRegex(RuntimeError,'process RNG'):Context().run(enter,b)
        self.assertEqual(enter(b),'entered');self.assertEqual(b.snapshots,1)
    def test_async_foreign_task_and_exact_parent_nested(self):
        a,b=SyntheticLeaseFixture(),SyntheticLeaseFixture()
        async def run():
            async def foreign():return enter(b)
            with a.evaluate():
                with self.assertRaisesRegex(RuntimeError,'process RNG'):await asyncio.create_task(foreign())
                self.assertEqual(b.snapshots,0);self.assertEqual(enter(b),'entered')
        asyncio.run(run())
    def test_all_exception_boundaries_revoke_and_retry(self):
        a,b=SyntheticLeaseFixture(),SyntheticLeaseFixture()
        with self.assertRaisesRegex(RuntimeError,'snapshot failure'):
            with a.evaluate(fail_entry=True):self.fail('entry failure did not propagate')
        self.assertEqual(enter(b),'entered')
        with a.evaluate():
            with self.assertRaisesRegex(RuntimeError,'inner body'):
                with b.evaluate():raise RuntimeError('inner body')
            self.assertEqual(a.guarded(),'allowed')
            with self.assertRaisesRegex(RuntimeError,'restore failure'):
                with b.evaluate(fail_exit=True):pass
            self.assertEqual(a.guarded(),'allowed')
        self.assertEqual(enter(b),'entered')
    def test_shared_receiver_guard_preserved_before_nested_entry(self):
        a,b=SyntheticLeaseFixture(),SyntheticLeaseFixture();b.moe_cortex=a.moe_cortex
        with a.evaluate():
            with self.assertRaisesRegex(RuntimeError,'shared with another'):enter(b)
            self.assertEqual(b.snapshots,0)


if __name__=='__main__':unittest.main()
