import unittest
from living_connectome import Edge, propose, eligibility

class Tests(unittest.TestCase):
    def test_swap(self):
        self.assertEqual(propose([Edge(0,2,0)],[Edge(1,2,1)],3),(Edge(1,2,1),))
    def test_protection(self):
        e=Edge(0,2,0,True)
        self.assertEqual(propose([e],[Edge(1,2,9)],3),(e,))
    def test_fanin(self):
        e=Edge(0,2,0)
        self.assertEqual(propose([e],[Edge(1,0,9)],3),(e,))
    def test_margin(self):
        e=Edge(0,2,0)
        self.assertEqual(propose([e],[Edge(1,2,1)],3,margin=1),(e,))
    def test_budget(self):
        e=[Edge(0,3,0),Edge(1,3,0)]
        r=propose(e,[Edge(2,3,9),Edge(4,3,8)],5)
        self.assertEqual(len(r),2); self.assertEqual(sum(v in e for v in r),1)
    def test_invalid(self):
        with self.assertRaises(ValueError): propose([Edge(0,0,1)],[],3)
    def test_trace(self):
        self.assertAlmostEqual(eligibility(eligibility(0,1,-1,5,10),1,-1,5,10),eligibility(0,1,-1,10,10))
    def test_decay(self):
        self.assertLess(eligibility(1,0,0,10,10),1)
if __name__=='__main__': unittest.main()
