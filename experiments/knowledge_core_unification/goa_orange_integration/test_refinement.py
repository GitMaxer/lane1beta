import unittest
import numpy as np
from ..goa_orange_reading.fixtures import make_bank,records
from ..goa_orange_reading.reading import LocalReadingSession
from .refinement import refine,refine_with_incumbent

class TestRefinement(unittest.TestCase):
    def test_exact_certified_staged_and_budget(self):
        b,_=make_bank(n=80,zones=8);c=b.pages[0].code
        a=b.plan(c,[1.]+[.25]*7,[0.]*8,[.5]*4,8)
        s=LocalReadingSession(b);full=s.read(c,a,limit=1,threshold=.2)
        r=refine(s,c,a,limit=1,threshold=.2,active=(0,1,2))
        self.assertEqual(r.status,'certified_topk');self.assertEqual(records(r.result),records(full));self.assertLess(len(r.visited_zones),len(a.zones))
        empty=refine(s,c,a,limit=1,max_zones=0);self.assertEqual(empty.status,'budget_exhausted');self.assertIsNone(empty.result)

    def test_uniform_negative_control_and_cap(self):
        b,_=make_bank(n=40,zones=4);c=b.pages[0].code;a=b.plan(c,[1.]*4,[0.]*4,[.5]*4,4,adaptive=False)
        s=LocalReadingSession(b);r=refine(s,c,a,limit=1,max_zones=1)
        self.assertEqual(r.status,'budget_exhausted');self.assertFalse(r.result.certified_global_topk)
        full=refine(s,c,a,limit=2,zone_batch=2);self.assertEqual(full.status,'certified_topk')
        self.assertEqual(records(full.result),records(s.read(c,a,limit=2)))

    def test_carried_exact_certification_and_partial(self):
        b,_=make_bank(n=40,zones=4);c=b.pages[0].code;a=b.plan(c,[1.]*4,[0.]*4,[.5]*4,4,adaptive=False)
        reset=refine(LocalReadingSession(b),c,a,limit=2)
        carry=refine_with_incumbent(LocalReadingSession(b),c,a,limit=2)
        self.assertEqual(records(carry.result),records(reset.result));self.assertEqual(carry.status,reset.status)
        self.assertLessEqual(carry.result.counts.payload_bytes_read,reset.result.counts.payload_bytes_read)
        cap=refine_with_incumbent(LocalReadingSession(b),c,a,limit=2,max_zones=1)
        self.assertEqual(cap.status,'budget_exhausted');self.assertFalse(cap.result.certified_global_topk)

    def test_wrong_activation_and_unauthorized_order(self):
        b,_=make_bank(n=12,zones=4);c=b.pages[0].code;a=b.plan(c,[1.]*4,[0.]*4,[.5]*4,4,adaptive=False);s=LocalReadingSession(b)
        with self.assertRaises(ValueError):refine(s,b.pages[1].code,a)
        with self.assertRaises(ValueError):refine(s,c,a,zones=(1,))

if __name__=='__main__':unittest.main()
