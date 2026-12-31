"""Private copy-on-write page refresh must preserve the common owner's exact result."""
import unittest
from dataclasses import replace
import numpy as np
from .experience_core import ExperienceCore
from ..hkb.bound_world import HOME,world,report
from ..hkb.revision_refresh import RevisionMemory
from ..hkb.superposition import Memory

def changes(w,who,revision):
    new={k:tuple(np.roll(p,revision%3).tolist()) for k,p in w.states[who].items()}
    return tuple(report("obs-"+who,g,who,new,revision) for g in ("red","blue"))

class ExperienceRefresh(unittest.TestCase):
    def test_multilayout_private_fork_and_sparse_refresh(self):
        w=world(9719,192)
        c=ExperienceCore(w.body,"private-refresh",scope=HOME[0])
        b=c._active()[1]
        keys=((("sense",),256,9413),(("sense",),512,9421))
        old=[c._read_memory(b,k) for k in keys]
        who=old[0].pages[0].slots[0].key[5]
        frozen=c.snapshot()
        # Invalid last operation rolls back the entire staged update.
        with self.assertRaises(ValueError):
            c.revise(changes(w,who,1),revocations=(("missing",0,"g","0"*64,"bad"),),
                     expected_digest=c.digest())
        self.assertEqual(c.snapshot(),frozen)
        self.assertEqual([c._read_memory(b,k) for k in keys],old)
        self.assertTrue(all(m.current() for m in old))
        c.revise(changes(w,who,1),expected_digest=c.digest())
        self.assertEqual(set(c._trackers),set(keys))
        b2=c._active()[1]
        self.assertIsNot(b,b2)
        for k,m in zip(keys,old):
            n=c._read_memory(b2,k)
            full=Memory.acquire(b2,k[0],width=k[1],seed=k[2])
            self.assertEqual(n,full)
            self.assertGreater(sum(x is y for x,y in zip(n.pages,m.pages)),0)
            self.assertTrue(m.current())
        # Two revisions before a read intentionally do not reuse stale tracking.
        c.revise(changes(w,who,2),expected_digest=c.digest())
        c.revise(changes(w,who,3),expected_digest=c.digest())
        self.assertFalse(c._trackers)
        b3=c._active()[1]
        for k in keys:
            self.assertEqual(c._read_memory(b3,k),Memory.acquire(b3,k[0],width=k[1],seed=k[2]))
        self.assertEqual(ExperienceCore.restore(frozen).snapshot(),frozen)
    def test_fork_refuses_same_namespace_different_journal(self):
        w=world(9721,12)
        m=Memory.acquire(w.body,("sense",))
        foreign=world(9723,12)
        with self.assertRaises(ValueError):
            RevisionMemory.fork_same_generation(m,foreign.body)
