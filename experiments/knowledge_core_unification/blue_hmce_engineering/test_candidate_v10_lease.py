"""Lease companion regression; no actual Flat owner or runtime hooks."""
import asyncio
import dataclasses
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from candidate_v10 import CandidateV10, Flags, sha, canon
from candidate_v10_lease import LeasedCandidateV10
from test_candidate_v10 import TestV10, OwnerFixture, owner_digest, Q

class TestLease(TestV10):
    def controller(self,flags=Flags()):
        m=LeasedCandidateV10(flags)
        m.enroll_v7(self.train,seed=3713)
        return m

    def test_fixed_flags_and_ordinary_snapshot(self):
        for f in (Flags(),Flags(observation=True,sidecar=True)):
            a=CandidateV10(f)
            b=LeasedCandidateV10(f)
            self.assertEqual(a.snapshot(),b.snapshot())
            with self.assertRaises(ValueError):
                b.flags=dataclasses.replace(f,filter=True)
            self.assertEqual(a.snapshot(),b.snapshot())
            with b.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence="fixture") as o:
                with self.assertRaises(ValueError):
                    b.flags=Flags()
                self.assertEqual(b.flags,f)
            self.assertTrue(o.closed)

    def test_reentrant_open_callback_and_atomic_release(self):
        m=LeasedCandidateV10()
        core=OwnerFixture()
        calls=[]
        def digest(c):
            for f in (lambda: m.configure_v8(),
                      lambda: m.owner_scope(core,owner_digest,self.fixture.provider_sha,evidence="fixture").__enter__()):
                with self.assertRaises(ValueError):
                    f()
                calls.append(True)
            return owner_digest(c)
        with m.owner_scope(core,digest,self.fixture.provider_sha,evidence="fixture") as o:
            self.assertEqual(len(calls),2)
            self.assertTrue(m._owner is o)
        self.assertTrue(o.closed)
        self.assertIsNone(m._v8)
        m.configure_v8()
        self.assertIsNotNone(m._v8)

    def test_foreign_thread_open_and_config(self):
        m=LeasedCandidateV10()
        core=OwnerFixture()
        opened=threading.Event()
        release=threading.Event()
        def digest(c):
            opened.set()
            self.assertTrue(release.wait(5))
            return owner_digest(c)
        def run():
            with m.owner_scope(core,digest,self.fixture.provider_sha,evidence="fixture"):
                pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            f=pool.submit(run)
            try:
                self.assertTrue(opened.wait(5))
                with self.assertRaises(ValueError):
                    m.configure_v8()
                with self.assertRaises(ValueError):
                    with m.owner_scope(core,owner_digest,self.fixture.provider_sha,evidence="fixture"):
                        pass
            finally:
                release.set()
            f.result(timeout=5)
        self.assertIsNone(m._owner)
        self.assertIsNone(m._v8)
        m.configure_v8()

    def test_foreign_task_and_post_exit_token(self):
        m=self.controller(Flags(observation=True))
        b=self.bpe()
        c=OwnerFixture()
        async def run():
            with m.owner_scope(c,owner_digest,self.fixture.provider_sha,evidence="fixture") as o:
                tx=m.begin_source(o,b)
                async def foreign():
                    with self.assertRaises(ValueError):
                        tx.filter_plan("primary_clause",*self.stock(b))
                    with self.assertRaises(ValueError):
                        m.configure_v8()
                    with self.assertRaises(ValueError):
                        with m.owner_scope(c,owner_digest,self.fixture.provider_sha,evidence="fixture"):
                            pass
                await asyncio.create_task(foreign())
                f=tx.filter_plan("primary_clause",*self.stock(b))
                receipt,status=self.finish(tx,f)
                self.assertEqual(status,"observed_no_training_authority")
            with self.assertRaises(ValueError):
                o.current()
            with self.assertRaises(ValueError):
                tx.sidecar_plan(Q)
        asyncio.run(run())
        self.assertEqual(len(m._observations),1)

    def test_failed_open_releases_unchanged(self):
        m=LeasedCandidateV10()
        before=m.snapshot()
        def bad(c):
            raise RuntimeError("deliberate open failure")
        with self.assertRaises(RuntimeError):
            with m.owner_scope(OwnerFixture(),bad,self.fixture.provider_sha,evidence="fixture"):
                pass
        self.assertEqual(m.snapshot(),before)
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence="fixture"):
            pass
        self.assertEqual(m.snapshot(),before)

if __name__=="__main__":
    unittest.main()
