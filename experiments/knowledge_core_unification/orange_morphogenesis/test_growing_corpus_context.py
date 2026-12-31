import unittest
from dataclasses import replace
import numpy as np
from scipy import sparse
from .corpus_context_bank import Packet,ContextBank
from .growing_corpus_context import NewSource,GrowthBank
class TestGrowthBank(unittest.TestCase):
    def test_acquire_current_revoke(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]])
        base=ContextBank(keys,proj,fit,[a,b],min_sources=1,radius=1);p=base.pin();old=base.diagnostic_state();new=np.eye(64)[5:7]
        self.assertIsNone(base.admit(new[0],expected_pin=p))
        s1=NewSource.observed('s1','a'*64,sparse.csr_matrix([[2,0,0,0,0],[0,0,0,2,0]]));s2=NewSource.observed('s2','b'*64,sparse.csr_matrix([[0,2,0,0,0],[0,0,0,0,2]]));g=GrowthBank(base,new,[s1,s2],min_sources=1);q=g.pin()
        r=g.admit(new[0],expected_pin=q);self.assertIsNotNone(r);self.assertIsNone(r.base_receipt);self.assertEqual(r.row,5);self.assertIsNone(g.resolve(replace(r,row=6),new[0],expected_pin=q))
        z=g.admit(keys[0],expected_pin=q);self.assertIsNotNone(z.base_receipt);np.testing.assert_array_equal(g.resolve(z,keys[0],expected_pin=q),base.resolve(z.base_receipt,keys[0],expected_pin=p));self.assertEqual(old,base.diagnostic_state())
        qq=g.revoke('s1',expected_pin=q);self.assertIsNone(g.resolve(r,new[0],expected_pin=q));ref=GrowthBank(base,new,[s2],min_sources=1);self.assertEqual(g.diagnostic_new(),ref.diagnostic_new())
        base.revoke('a',expected_pin=p);self.assertIsNone(g.admit(new[0],expected_pin=qq))
