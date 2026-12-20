import unittest
import numpy as np
from ziwago.scco.relational_order import OrderBank
class TestOrderBank(unittest.TestCase):
    def make(self):
        m=OrderBank(3,horizon=8,budget=1,min_each=1)
        for t,x in enumerate(([1,0,0],[0,1,0],[1,0,0])):m.step(t,x,[1,1,1])
        self.assertEqual(m.freeze(),((0,1),));return m
    def test_reverse_tie_and_expiry(self):
        m=self.make();np.testing.assert_equal(m.step(3,[0,0,0],[1]*3),[0,1]);np.testing.assert_equal(m.step(4,[0,1,0],[1]*3),[1,0]);np.testing.assert_equal(m.step(5,[1,1,0],[1]*3),[0,0]);m.step(6,[1,0,0],[1]*3)
        for t in range(7,14):m.step(t,[0]*3,[1]*3)
        np.testing.assert_equal(m.step(14,[0]*3,[1]*3),[0,0])
    def test_chemistry_at_event(self):
        m=self.make();np.testing.assert_equal(m.step(3,[0,1,0],[1,0,1]),[0,0]);np.testing.assert_equal(m.step(4,[0]*3,[1]*3),[0,0]);np.testing.assert_equal(m.step(5,[0,1,0],[1]*3),[1,0])
    def test_bad_input_no_mutation(self):
        m=self.make();before=m.last.copy()
        for t,x,r in [(4,[0]*3,[1]*3),(3,[2,0,0],[1]*3),(3,[0]*3,[1,np.nan,1])]:
            with self.assertRaises(ValueError):m.step(t,x,r)
        np.testing.assert_equal(m.last,before);self.assertEqual(m.next_tick,3)
    def test_budget_and_unidirectional(self):
        m=OrderBank(3,budget=1,min_each=1)
        m.step(0,[1,0,0],[1]*3);m.step(1,[0,1,0],[1]*3);self.assertEqual(m.freeze(),());np.testing.assert_equal(m.step(2,[1,0,0],[1]*3),[0,0])

class TestPairFunctionalCredit(unittest.TestCase):
    def test_selection_ignores_test_labels(self):
        import torch
        from analyze_order_25 import pair_fec
        torch.set_num_threads(1)
        y=np.arange(36)%2;f={'recency':np.zeros((36,3)), 'order':np.c_[1-y,y,np.zeros((36,2))]}
        a=pair_fec(f,y,0,24,16);z=y.copy();z[24:]=1-z[24:];b=pair_fec(f,z,0,24,16)
        self.assertEqual(a[:3],b[:3]);self.assertEqual(a[0],[0]);self.assertTrue(all(torch.equal(i,j) for i,j in zip(a[3],b[3])))
