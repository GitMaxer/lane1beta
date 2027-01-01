import unittest
from ..hkb.bound_world import world,report
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.body import _receipt
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from .coalesced import CoalescedGate
from . import test_precision

class FirstTests(test_precision.Tests):
    def setUp(self):
        self.w=world(270401,24);self.o=self.w.body;self.a=self.o._atlas
        self.g=CoalescedGate(HybridMemory.acquire(self.o,("sense",),width=256,seed=270401),self.o)
    def test_destroy_recreate_nested_identity_rollback(self):
        # Move both red/blue sources out of one unique address, then back;
        # that address's original nested posting object is deleted/recreated
        # during the batch. A final stale CAS must restore original object.
        s=self.snapshot()
        ops=[Revoke(_receipt(self.o._active["obs-held-1."+g][0])) for g in ("red","blue")]
        ops += [Write(report("obs-held-1",g,"held-1",self.w.states["held-2"],revision=1),0) for g in ("red","blue")]
        ops += [Write(report("obs-held-2","red","held-2",self.w.states["held-1"],revision=1),99)]
        with self.assertRaises(ValueError):self.g.commit(self.g.prepare(self.g.issued,ops))
        self.exact_rollback(s)

if __name__=="__main__":unittest.main()
