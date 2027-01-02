import unittest
from fractions import Fraction as F
from .multi_frequency_phase_lift import *

class TestPhaseLift(unittest.TestCase):
    def test_quadratic_exact(self):
        self.assertEqual(ROOT*ROOT,Q2(2))
        self.assertEqual((Q2(3,2)/Q2(3,2)),ONE)
        self.assertLess(Q2(F(7,5)),ROOT)
        self.assertGreater(Q2(F(99,70)),ROOT)
        self.assertEqual((-ROOT).floor(),-2)
        self.assertEqual((ROOT*1000).floor(),1414)
    def test_strict_containment(self):
        for b in (8,12,16):
            for name,ch in modes(b).items():
                for x in (Q2(0),Q2(1),Q2(F(1,7)),Q2(F(1,3)),Q2(F(45,99)),ROOT/3):
                    self.assertTrue(contains(decode(encode(x,ch),ch),x),(name,x))
    def test_ood_alias(self):
        for x in (Q2(F(-1,7)),Q2(F(8,7))):
            ch=modes(12)['single']
            self.assertIsNone(encode(x,ch))
            self.assertTrue(decode(encode(x,ch,guard=False),ch))
        self.assertIsNone(direct_encode(Q2(2),12))
    def test_disjoint_intersections(self):
        self.assertEqual(intersect([(ZERO,Q2(F(1,4)),False)],[(Q2(F(1,2)),ONE,True)]),[])
        self.assertEqual(intersect([(ZERO,Q2(F(1,2)),True)],[(Q2(F(1,2)),ONE,True)]),[(Q2(F(1,2)),Q2(F(1,2)),True)])
    def test_direct_and_mixed(self):
        x=Q2(F(123,997))
        for b in (8,12,16):
            d=direct_decode(direct_encode(x,b),b)
            self.assertEqual(d[0][1]-d[0][0],Q2(F(1,1<<b)))
            ch=modes(b)['mixed_radix'];r=decode(encode(x,ch),ch)
            self.assertEqual(len(r),1)
            self.assertEqual(r,d)
    def test_streaming_oracle(self):
        for bits in (8,12,16):
            for ch in modes(bits).values():
                for x in (Q2(0),Q2(1),Q2(F(123,997)),Q2(F(1,7)),ROOT/3):
                    c=encode(x,ch)
                    self.assertEqual(decode(c,ch),decode_full(c,ch))
    def test_endpoint_and_conflict(self):
        for bits in (8,12,16):
            ch=modes(bits)['mixed_radix'];r=decode(encode(ZERO,ch),ch)
            self.assertTrue(contains(r,ZERO));self.assertTrue(contains(r,ONE));self.assertEqual(len(r),2)
        self.assertEqual(decode((0,5),((ONE,4),(ONE,4))),[])
        self.assertEqual(decode((7,7),((ONE,4),(ONE,4))),[(Q2(F(7,16)),Q2(F(8,16)),False)])
    def test_invalid(self):
        with self.assertRaises(ValueError):phase_union(32,ONE,4)
        with self.assertRaises(ValueError):phase_union(0,Q2(-1),4)
        with self.assertRaises(ValueError):decode((),((ONE,4),))
