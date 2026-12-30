import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,record,report,HOME
from experiments.knowledge_core_unification.hkb.revision_refresh import RevisionMemory
from experiments.knowledge_core_unification.hkb.superposition import Memory

def changed(w,who):
    return {k:tuple(np.roll(p,1).tolist()) for k,p in w.states[who].items()}

class RevisionRefreshTests(unittest.TestCase):
    def parity(self,old,out):
        expected=old.refresh()
        self.assertEqual(out.memory,expected)
        self.assertEqual(out.memory.generation,expected.generation)
        self.assertEqual(out.memory.pages,expected.pages)
    def test_exact_local_repair(self):
        w=world(9413,192);m=Memory.acquire(w.body,("sense",));r=RevisionMemory(m)
        who=m.pages[0].slots[0].key[5]
        record(r,"obs-"+who,who,changed(w,who),1)
        out=r.refresh()
        self.assertEqual(out.mode,"incremental")
        self.assertEqual((out.rebuilt_pages,out.reused_pages),(1,15))
        self.assertEqual(out.candidate_fact_reads,13)
        self.parity(m,out)
        w=world(9413,192);m=Memory.acquire(w.body,("sense",));r=RevisionMemory(m,cap=2)
        who=m.pages[0].slots[0].key[5]
        record(r,"obs-"+who,who,changed(w,who),1)
        out=r.refresh()
        self.assertEqual(out.mode,"full");self.parity(m,out)
    def test_conservative_fallbacks(self):
        who="held-0"
        actions=[
            (lambda w,r:r.write(report("obs-"+who,"red",who,w.states[who],1,place=(HOME[0],"south",HOME[2])),expected_prior=0),"full",4096),
            (lambda w,r:r.revoke(w.receipts[who][0]),"full",4096),
            (lambda w,r:record(r,"new","new-id",w.states[who]),"full",4096),
            (lambda w,r:record(w.body,"obs-"+who,who,changed(w,who),1),"full",4096),
            (lambda w,r:record(r,"obs-"+who,who,changed(w,who),1),"full",1),
            (lambda w,r:r.write(report("obs-"+who,"red",who,w.states[who]),expected_prior=0),"unchanged",4096),
        ]
        for action,mode,cap in actions:
            with self.subTest(mode=mode,cap=cap):
                w=world(9413,25,reserved=("new-id",));m=Memory.acquire(w.body,("sense",));r=RevisionMemory(m,cap=cap)
                action(w,r);out=r.refresh();self.assertEqual(out.mode,mode);self.parity(m,out)
    def test_cross_context_resolution(self):
        w=world(9413,25);m=Memory.acquire(w.body,("sense",));r=RevisionMemory(m);who="held-0"
        for g in ("red","blue"):
            r.write(report("obs-"+who,g,who,w.states[who],1,place=(HOME[0],"south",HOME[2])),expected_prior=0)
            out=r.refresh();self.assertEqual(out.mode,"full");self.parity(m,out);m=out.memory
