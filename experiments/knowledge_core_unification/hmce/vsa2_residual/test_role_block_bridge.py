"""Source-only orientation handoff refuses uncertainty and mismatched receipts."""
import unittest
import numpy as np
from .role_block_bridge import Candidate,from_candidate,arrange_slots,input_pin
from .block_operator import ROLE_SCHEMA


class RoleBridgeTests(unittest.TestCase):
    def test_bound_orientation_and_ambiguity(self):
        x=np.random.default_rng(814177).normal(size=(7,64))
        spans=((0,2),(5,6));p='a'*64;a='b'*64
        ip=input_pin(x,spans)
        c=Candidate('accepted',p,a,ip,1,0,.4,.1)
        r=from_candidate(x,spans,c,producer_pin=p,anchor_pin=a)
        self.assertEqual((r.status,r.schema,r.agent),('candidate',ROLE_SCHEMA,1))
        np.testing.assert_array_equal(r.vector,arrange_slots(x,spans,1))
        self.assertFalse(r.execution_permitted)
        uncertain=Candidate('uncertain',p,a,ip,None,None,.0,.1)
        self.assertIsNone(from_candidate(x,spans,uncertain,producer_pin=p,anchor_pin=a).vector)
        bad=Candidate('accepted',p,a,ip,0,0,.4,.1)
        self.assertIsNone(from_candidate(x,spans,bad,producer_pin=p,anchor_pin=a).vector)
        self.assertEqual(from_candidate(x,spans,c,producer_pin='c'*64,anchor_pin=a).status,'foreign_or_stale_orientation')
        changed=x.copy();changed[4,0]+=.001
        self.assertEqual(from_candidate(changed,spans,c,producer_pin=p,anchor_pin=a).status,'foreign_or_stale_orientation')
        with self.assertRaises(ValueError):from_candidate(x,((0,3),(2,6)),c,producer_pin=p,anchor_pin=a)


if __name__=='__main__':unittest.main()
