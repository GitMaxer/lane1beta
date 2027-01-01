"""Focused exact triple support and actual source receipt isolation."""
import unittest
from dataclasses import replace
from itertools import combinations
import numpy as np
from ..purple_hkb_transfer_prior_jan01.fixture import family,variant
from ..purple_hkb_switch_transfer_jan01.bench import packets
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from .routes import HIDDEN,CANDIDATES,TRIPLE_CODES,ALL,mask_for,all_cells,descriptor,side,support_report,route_bytes,pack_layout,unpack_layout,valid_route
from .gate import proof,pack,unpack,ROW
from .fixture import build_triple
class Triple(unittest.TestCase):
    def test_partition_and_compact_layout(self):
        for r in CANDIDATES:
            self.assertTrue(valid_route(r));a=mask_for(ALL,0,r,0);b=mask_for(ALL,0,r,1)
            self.assertFalse((a&b).any());np.testing.assert_array_equal(a|b,OWN==0)
            self.assertTrue(a.any()and b.any())
        for r in HIDDEN:
            layout=pack_layout([r]+[0]*7);self.assertEqual(unpack_layout(layout)[0],r)
            row=(0,r,1,1,8,16,16,1e-8,3e-8,bytes([1])*32,bytes([2])*32,bytes([3])*32,bytes([4])*32,1)
            z=unpack(pack([row]),layout)[0];self.assertEqual(z[:7],row[:7]);self.assertEqual(z[9:],row[9:])
        self.assertEqual(len(route_bytes(HIDDEN[0])),4);self.assertEqual(len(route_bytes(HIDDEN[-1])),11)
        with self.assertRaises(ValueError):unpack_layout(pack_layout([0]*8)+b"\0")
    def test_marginal_and_pair_complete_but_missing_triple(self):
        r=HIDDEN[2];axes,_=descriptor(r);x=all_cells(0,r,0);k=tuple(x[0,list(axes)])
        y=np.array([v for v in x if tuple(v[list(axes)])!=k])
        for a,b in combinations(axes,2):
            self.assertEqual({(v[a],v[b])for v in x},{(v[a],v[b])for v in y})
        q=support_report(y,0,r,0);self.assertTrue(q["marginals"]);self.assertFalse(q["joint"]);self.assertEqual(q["missing_joint_categories"],[k])
    def test_real_triple_receipt_proof(self):
        a,b=family(290991),family(290993);r=HIDDEN[0];z=build_triple(290997,a,b,r,"structured",False);target=z.gate;guard=z.guard
        before=tuple(proof(target.tape,0,r,v)for v in (0,1));g=tuple(proof(guard.tape,0,r,v)for v in (0,1))
        rows=[s for s in z.fit if slot(s.cell)==0 and side(s.cell,r)==0]
        ops=packets(z.w,rows,0,variant(z.w,b,"related"),"related",f"w{z.w.seed}-fit",1);self.assertTrue(ops)
        with self.assertRaises(ValueError):target.transact([ops[0],replace(ops[1],expected_prior=99)])
        self.assertEqual(tuple(proof(target.tape,0,r,v)for v in (0,1)),before)
        target.transact(ops);self.assertNotEqual(proof(target.tape,0,r,0),before[0]);self.assertEqual(proof(target.tape,0,r,1),before[1]);self.assertEqual(tuple(proof(guard.tape,0,r,v)for v in (0,1)),g)
        target.transact(packets(z.w,rows,0,variant(z.w,a,"related"),"related",f"w{z.w.seed}-fit",2))
        self.assertNotEqual(proof(target.tape,0,r,0),before[0]);self.assertEqual(proof(target.tape,0,r,1),before[1])
if __name__=="__main__":unittest.main()
