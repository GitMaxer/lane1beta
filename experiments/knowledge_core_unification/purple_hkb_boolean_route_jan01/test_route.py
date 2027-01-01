"""Focused exact typed joint routing and actual source receipt regression."""
import unittest
from dataclasses import replace
import numpy as np
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_transfer_prior_jan01.fixture import family,variant
from ..purple_hkb_switch_transfer_jan01.bench import packets
from .fixture import build_split
from .routes import HIDDEN,CANDIDATES,PAIR_CODES,mask_for,domain_levels,full_support,decode,side,arity,all_cells
from .gate import proof,pack,unpack,ROW
class Route(unittest.TestCase):
    def test_exact_disjoint_joint_partition(self):
        for r in CANDIDATES:
            a=mask_for(ALL,0,r,0);b=mask_for(ALL,0,r,1)
            self.assertFalse((a&b).any());np.testing.assert_array_equal(a|b,OWN==0)
            self.assertTrue(a.any()and b.any())
        r=HIDDEN[2];k,j,_=decode(r)
        x=all_cells(0,r,1);y=x[x[:,j]==(x[:,k]+1)%4]
        self.assertEqual(tuple(set(map(int,np.unique(y[:,n])))for n in range(6)),domain_levels(0,r,1))
        self.assertFalse(full_support(y,0,r,1)) # full marginals, missing joint categories
        self.assertTrue(full_support(x,0,r,1))
        row=(0,r,1,1,12,24,24,1e-8,3.456e-7,bytes([1])*32,bytes([2])*32,bytes([3])*32,bytes([4])*32)
        z=unpack(pack([row]))[0]
        self.assertEqual(z[:7],row[:7]);self.assertEqual(z[9:],row[9:]);self.assertEqual(len(pack([row])),ROW.size)
    def test_real_joint_child_receipt_proof(self):
        a,b=family(284995),family(284997);r=HIDDEN[0];z=build_split(284991,a,b,r,"structured",False);target=z.gate;guard=z.guard
        before=tuple(proof(target.tape,0,r,v)for v in (0,1));g=tuple(proof(guard.tape,0,r,v)for v in (0,1))
        rows=[s for s in z.fit if slot(s.cell)==0 and side(s.cell,r)==0]
        ops=packets(z.w,rows,0,variant(z.w,b,"related"),"related",f"w{z.w.seed}-fit",1);self.assertTrue(ops)
        with self.assertRaises(ValueError):target.transact([ops[0],replace(ops[1],expected_prior=99)])
        self.assertEqual(tuple(proof(target.tape,0,r,v)for v in (0,1)),before)
        target.transact(ops);self.assertNotEqual(proof(target.tape,0,r,0),before[0]);self.assertEqual(proof(target.tape,0,r,1),before[1]);self.assertEqual(tuple(proof(guard.tape,0,r,v)for v in (0,1)),g)
        target.transact(packets(z.w,rows,0,variant(z.w,a,"related"),"related",f"w{z.w.seed}-fit",2))
        self.assertNotEqual(proof(target.tape,0,r,0),before[0]);self.assertEqual(proof(target.tape,0,r,1),before[1])
if __name__=="__main__":unittest.main()
