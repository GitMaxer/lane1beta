"""Lifecycle, structure, and real detached A/B reader parity."""
import unittest
from dataclasses import replace
import numpy as np

from ..hkb.bound_world import (HOME, PATHS, calibration, world, report, record,
                              read_packet, target)
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query, decode, encode, LABELS
from ..hkb.superposition import Memory, Page, address, values, _probe
from ..hkb.trajectory import freeze, travel
from ..hmce.vsa2_projector.atlas_benchmark import World
from ..hmce.vsa2_projector.semantic_atlas import Catalog
from ..global_merge.unified_read import read
from .local_refresh import Snapshot, refresh


def parity(test, candidate, reference):
    a = {s.key for p in candidate.pages for s in p.slots}
    b = {s.key for p in reference.pages for s in p.slots}
    test.assertEqual(a, b)
    for key in sorted(a):
        s, f = candidate.recover(key)
        t, g = reference.recover(key)
        test.assertEqual((s,t), ("recovered","recovered"))
        test.assertEqual(f.mask, g.mask)
        np.testing.assert_allclose(values(f), values(g), atol=1e-10, rtol=0)


class LocalRefreshTests(unittest.TestCase):
    def test_multi_seed_width_update_conflict_revoke_and_insert(self):
        for seed in (17431, 17437, 17441):
            for width in (256, 512):
                with self.subTest(seed=seed,width=width):
                    w = world(seed, 25, reserved=("new",))
                    b = w.body
                    base = Memory.acquire(b,("sense",),width=width,seed=seed)
                    snap = Snapshot.capture(base)
                    self.assertIs(refresh(snap).snapshot,snap)
                    old = base.pages
                    for group in ("red","blue"):
                        change = b.write(report("obs-held-0",group,"held-0",
                            w.states["held-2"],1),expected_prior=0)
                        self.assertFalse(snap.memory.current())
                        result = refresh(snap)
                        snap = result.snapshot
                        self.assertGreater(result.reused_pages, 0)
                        parity(self, snap.memory, Memory.acquire(b,("sense",),width=width,seed=seed))
                    first = b._active["obs-held-0.red"][0]
                    from ..hkb.body import _receipt
                    b.revoke(_receipt(first))
                    snap = refresh(snap).snapshot
                    parity(self,snap.memory,Memory.acquire(b,("sense",),width=width,seed=seed))
                    record(b,"added","new",w.states["held-3"])
                    snap = refresh(snap).snapshot
                    parity(self,snap.memory,Memory.acquire(b,("sense",),width=width,seed=seed))
                    self.assertEqual(snap.memory.recover(address(Query.parse(read_packet("new"))))[0],"recovered")
                    self.assertTrue(any(p is q for p in old for q in snap.memory.pages))

    def test_cross_context_conflict_and_moved_event(self):
        w = world(17453, 12, reserved=("new",))
        b=w.body
        snap=Snapshot.capture(Memory.acquire(b,("sense",)))
        # Keep the SAME scoped event, changing context and identity for one
        # witness. This also invalidates the unchanged second witness north.
        change=b.write(report("obs-held-0","red","new",w.states["held-0"],1,
                               place=("lab","south",7)),expected_prior=0)
        self.assertIn(HOME+("sense",),change.invalidated)
        t=refresh(snap)
        parity(self,t.snapshot.memory,Memory.acquire(b,("sense",)))
        self.assertEqual(t.snapshot.memory.recover(address(Query.parse(w.queries["held-0"])))[0],"missing")
        # Revision moves same source to an entirely new event ID. The old
        # and new event cohorts must both be registered as dependencies.
        row=decode(report("obs-held-0","red","new",w.states["held-2"],2))
        row["event"]="new-event";row["context"]="south"
        b.write(encode(row),expected_prior=1)
        parity(self,refresh(t.snapshot).snapshot.memory,Memory.acquire(b,("sense",)))

    def test_corruption_cannot_be_blessed_by_a_new_epoch(self):
        w=world(17459,25)
        b=w.body
        m=Memory.acquire(b,("sense",))
        snap=Snapshot.capture(m)
        key=address(Query.parse(w.queries["held-0"]))
        page=next(p for p in m.pages if any(s.key==key for s in p.slots))
        # Corrupt an untouched page, then perform a legitimate unrelated write.
        corrupted=replace(page,signal=bytes(len(page.signal)))
        altered=replace(m,pages=tuple(corrupted if p is page else p for p in m.pages))
        self.assertFalse(altered.content_current())
        for g in ("red","blue"):
            b.write(report("obs-held-24",g,"held-24",w.states["held-23"],1),expected_prior=0)
        # Wave14's original refresh rehashed this corrupted page under a
        # new generation; the hardened shared reference must fail closed.
        with self.assertRaises(ValueError):
            altered.refresh()
        with self.assertRaises(ValueError):
            refresh(replace(snap,memory=altered))
        with self.assertRaises(ValueError):
            refresh(replace(snap,dependencies=snap.dependencies[:-1]))
        self.assertEqual(refresh(snap).snapshot.memory.recover(key)[0],"recovered")

    def test_real_detached_unified_read_fixed_view_and_theta(self):
        for seed in (17461,17467):
            s=World(seed);s.ctx=HOME[1];a=Catalog("local-m")
            a.birth(s.ctx,s.obs(s.x(0,128)),s.obs(s.x(0,48)),s.obs(s.x(4,48)))
            w=world(seed,25);b=w.body;q=w.queries["held-0"];protected=w.queries["held-24"]
            view=s.x(0,1)[0]
            snap=Snapshot.capture(Memory.acquire(b,("sense",),seed=seed))
            cal,maps,_=calibration(seed);theta=freeze(cal,HOME,("a","b"));path=PATHS[1]
            before=read(snap.memory,theta,q,a,view,path)
            p0=read(snap.memory,theta,protected,a,view,path)
            self.assertEqual(before.status,"inferred")
            for i,g in enumerate(("red","blue")):
                b.write(report("obs-held-0",g,"held-0",w.states["held-2"],1),expected_prior=0)
                self.assertEqual(read(snap.memory,theta,q,a,view,path).status,"stale")
                snap=refresh(snap).snapshot
                f=read(snap.memory,theta,q,a,view,path)
                self.assertEqual(f.status,("disputed_field","inferred")[i])
            self.assertEqual(f.theta,before.theta);self.assertEqual(f.atlas,before.atlas)
            self.assertNotEqual(f.memory,before.memory)
            self.assertNotEqual(decode(f.trajectory)["inferred"],decode(before.trajectory)["inferred"])
            inferred=dict(decode(f.trajectory)["inferred"])
            truth=target(w.states["held-2"],path,maps)
            for i,p in truth.items():
                np.testing.assert_allclose(inferred[LABELS[i]],p,atol=1e-10,rtol=0)
            p1=read(snap.memory,theta,protected,a,view,path)
            # Untouched page: exact numerical trajectory, factual frame and source IDs.
            x,y=decode(p0.trajectory),decode(p1.trajectory)
            x.pop("memory");y.pop("memory")
            self.assertEqual(x,y)
            self.assertEqual(read(snap.memory,theta,q,a,np.full(64,1000.),path).status,"unknown")
            with self.assertRaises(ValueError): b.write(f.wire())

if __name__=="__main__":
    unittest.main()
