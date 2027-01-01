"""Focused disjointness and actual local source proof regression."""
import unittest
from dataclasses import replace
import numpy as np
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_transfer_prior_jan01.fixture import family,variant
from ..purple_hkb_switch_transfer_jan01.bench import packets
from .fixture import build_split,CANDIDATES,side
from .gate import mask_for,proof,pack,unpack,ROW,upper32,NONE
class Split(unittest.TestCase):
    def test_candidate_exact_partition(self):
        for k,m in CANDIDATES:
            a=mask_for(ALL,0,k,m,0);b=mask_for(ALL,0,k,m,1)
            self.assertFalse((a&b).any());np.testing.assert_array_equal(a|b,OWN==0)
            self.assertTrue(a.any()and b.any())
        # Retained FP32 bounds never underestimate actual FP64 gate error.
        for q in (1e-8,3.456e-7,1e-6):self.assertGreaterEqual(upper32(q),q)
        row=(0,5,1,1,1,8,16,16,1e-8,3.456e-7,bytes([1])*32,bytes([2])*32,bytes([3])*32,bytes([4])*32)
        r=unpack(pack([row]))[0]
        self.assertEqual(len(pack([row])),ROW.size);self.assertEqual(row[:8],r[:8]);self.assertEqual(row[10:],r[10:])
    def test_real_child_source_proof_aba(self):
        a,b=family(282995),family(282997);z=build_split(282991,a,b,(5,1),"structured",False);k,m=5,1;target=z.gate;guard=z.guard
        before=tuple(proof(target.tape,0,k,m,v)for v in (0,1));g=tuple(proof(guard.tape,0,k,m,v)for v in (0,1))
        rows=[s for s in z.fit if slot(s.cell)==0 and side(s.cell,k,m)==0]
        ops=packets(z.w,rows,0,variant(z.w,b,"related"),"related",f"w{z.w.seed}-fit",1)
        self.assertTrue(ops)
        # Exact atomic negative: first valid receipt then stale second.
        with self.assertRaises(ValueError):target.transact([ops[0],replace(ops[1],expected_prior=99)])
        self.assertEqual(tuple(proof(target.tape,0,k,m,v)for v in (0,1)),before)
        target.transact(ops);after=tuple(proof(target.tape,0,k,m,v)for v in (0,1))
        self.assertNotEqual(after[0],before[0]);self.assertEqual(after[1],before[1]);self.assertEqual(tuple(proof(guard.tape,0,k,m,v)for v in (0,1)),g)
        target.transact(packets(z.w,rows,0,variant(z.w,a,"related"),"related",f"w{z.w.seed}-fit",2))
        self.assertNotEqual(proof(target.tape,0,k,m,0),before[0]);self.assertEqual(proof(target.tape,0,k,m,1),before[1])
if __name__=="__main__":unittest.main()
