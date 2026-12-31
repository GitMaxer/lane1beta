import unittest
import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_sense_batch_p128.batch import BatchMemory
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.relation_example import event
from experiments.knowledge_core_unification.hkb.superposition import Memory,values
from experiments.knowledge_core_unification.hkb.example import vertex

class BatchTests(unittest.TestCase):
    def test_exact_batch_single_reconstruction_and_close(self):
        body=KnowledgeBody("test",["a","b"],{"p":("agent","patient")})
        def packet(group,rev=0):
            return event("event",group,"a","p","b",partition="fit",revision=rev,scope="x",context="y",time=0,
                         after={"trend":vertex(2)},after_levels={"trend":10})
        for group in ("one","two"):body.write(packet(group))
        m=Memory.acquire(body,("p",),width=256)
        key=("x","y",0,"p","agent","a","patient")
        b=BatchMemory(m,"bulk_svd")
        ref=m.recover(key);self.assertEqual(ref[0],"recovered")
        for _ in range(3):
            r=b.recover(key);self.assertEqual(r[0],"recovered");np.testing.assert_allclose(values(r[1]),values(ref[1]),atol=1e-8,rtol=0.)
        self.assertEqual(b.reconstructed,1)
        body.write(packet("one",1),expected_prior=0)
        self.assertEqual(b.recover(key)[0],"stale")
        b.close();self.assertEqual(b.recover(key)[0],"stale_batch")
        self.assertEqual(b._decoded,{})
