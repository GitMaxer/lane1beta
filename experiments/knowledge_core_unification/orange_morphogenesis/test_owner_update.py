import unittest
from dataclasses import replace
from ..hkb.bound_world import world,report,read_packet
from ..hkb.body import _receipt
from ..hkb.contract import Query,decode,encode
from ..hkb.superposition import Memory,address
from .local_refresh import Snapshot,refresh
from .owner_update import write,revoke
from .test_local_refresh import parity


class OwnerUpdateTests(unittest.TestCase):
    def test_owner_lifecycle_no_second_index(self):
        for seed in (17651,17657,17669):
            for width in (256,512):
                w=world(seed,25,reserved=("new",));b=w.body
                m=Memory.acquire(b,("sense",),width=width,seed=seed)
                for g in ("red","blue"):
                    pkt=report("obs-held-0",g,"held-0",w.states["held-2"],1)
                    t=write(m,pkt,expected_prior=0)
                    self.assertFalse(m.current());self.assertGreater(t.reused_pages,0)
                    m=t.memory
                    parity(self,m,Memory.acquire(b,("sense",),width=width,seed=seed))
                    replay=write(m,pkt,expected_prior=1)
                    self.assertIs(replay.memory,m);self.assertEqual(replay.mode,"noop")
                t=revoke(m,_receipt(b._active["obs-held-0.red"][0]))
                m=t.memory
                parity(self,m,Memory.acquire(b,("sense",),width=width,seed=seed))
                for g in ("red","blue"):
                    m=write(m,report("new",g,"new",w.states["held-1"])).memory
                parity(self,m,Memory.acquire(b,("sense",),width=width,seed=seed))
                self.assertEqual(m.recover(address(Query.parse(read_packet("new"))))[0],"recovered")

    def test_cross_context_moved_event_and_stale_owner(self):
        w=world(17681,16,reserved=("new",));b=w.body
        m=Memory.acquire(b,("sense",))
        t=write(m,report("obs-held-0","red","new",w.states["held-0"],1,
                     place=("lab","south",7)),expected_prior=0)
        parity(self,t.memory,Memory.acquire(b,("sense",)))
        row=decode(report("obs-held-0","red","new",w.states["held-2"],2))
        row["event"]="new-event";row["context"]="south"
        t=write(t.memory,encode(row),expected_prior=1)
        parity(self,t.memory,Memory.acquire(b,("sense",)))
        b.write(report("obs-held-2","red","held-2",w.states["held-1"],1),expected_prior=0)
        before=b.dumps()
        with self.assertRaises(ValueError):
            write(t.memory,report("obs-held-3","red","held-3",w.states["held-1"],1),expected_prior=0)
        self.assertEqual(b.dumps(),before)

    def test_fragmentation_compaction_and_rejected_mutation(self):
        reserved=tuple(f"new-{i}" for i in range(12))
        w=world(17687,4,reserved=reserved);b=w.body
        m=Memory.acquire(b,("sense",),width=512)
        compactions=0
        for who in reserved:
            for g in ("red","blue"):
                r=write(m,report(who,g,who,w.states["held-1"]),max_fragmentation=1)
                m=r.memory;compactions+=r.mode=="compacted"
            parity(self,m,Memory.acquire(b,("sense",),width=512))
        self.assertGreater(compactions,0)
        old=b.dumps()
        with self.assertRaises(ValueError):
            write(m,report("obs-held-0","red","held-0",w.states["held-2"],3),expected_prior=2)
        self.assertEqual(b.dumps(),old)
        self.assertTrue(m.current())
        with self.assertRaises(ValueError):
            revoke(m,("bad",0,"g","raw","claim"))
        self.assertEqual(b.dumps(),old)


if __name__=="__main__":
    unittest.main()
