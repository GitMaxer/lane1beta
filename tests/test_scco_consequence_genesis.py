import unittest
import numpy as np
from ziwago.scco.consequence_genesis import ConsequenceGenesis,Outcome

class TestConsequenceGenesis(unittest.TestCase):
    def bank(self):return ConsequenceGenesis(4,budget=1,min_each=2,min_class=2)
    def train(self,b,shuffle=False):
        for ep in range(16):
            y=(ep//2)%2
            for i in (y,1-y):
                x=np.zeros(4,np.uint8);x[i]=1;b.step(b.next_tick,x,np.ones(4))
            b.commit(ep);b.resolve(Outcome(ep,b.next_tick,(ep%2) if shuffle else y))
        return b.freeze()
    def test_selects_predictive_order(self):
        g,a=self.train(self.bank());self.assertEqual(g,((0,1),));self.assertEqual(a['scores'],[2.]);self.assertEqual(a['candidate_visits'],96)
    def test_unrelated_outcomes_rejected(self):
        g,_=self.train(self.bank(),True);self.assertEqual(g,())
    def test_commit_immutable_and_delayed(self):
        b=self.bank();b.step(0,[1,0,0,0],[1]*4);b.step(1,[0,1,0,0],[1]*4);b.commit(0);z=b.pending[2].copy();self.assertFalse(b.pending[2].flags.writeable)
        with self.assertRaises(ValueError):b.resolve(Outcome(0,1,0))
        with self.assertRaises(ValueError):b.resolve({'episode':0,'tick':2,'label':0})
        with self.assertRaises(ValueError):b.commit(1)
        b.step(2,[1,0,0,0],[1]*4);np.testing.assert_array_equal(b.pending[2],z);b.resolve(Outcome(0,3,0))
        self.assertEqual(b.receipts,1)
        with self.assertRaises(ValueError):b.resolve(Outcome(0,3,0))
    def test_silence_chemistry_tie_and_expiry(self):
        b=ConsequenceGenesis(4,budget=1,horizon=2);b.step(0,[1,1,0,0],[1]*4);b.commit(0);self.assertFalse(b.pending[2].any());b.resolve(Outcome(0,1,0));b.step(1,[0,0,1,0],[0]*4);b.commit(1);self.assertFalse(b.pending[2].any());b.resolve(Outcome(1,2,1));b.step(2,[0]*4,[1]*4);b.step(3,[0]*4,[1]*4);b.commit(2);self.assertFalse(b.pending[2].any())
    def test_bounded_receipts_and_freeze(self):
        b=ConsequenceGenesis(4,budget=1,max_receipts=4)
        for ep in range(4):
            b.step(ep,[0]*4,[1]*4);b.commit(ep);b.resolve(Outcome(ep,ep+1,ep%2))
        b.step(4,[0]*4,[1]*4)
        with self.assertRaises(ValueError):b.commit(4)
        g,a=b.freeze();self.assertEqual(g,());self.assertIsNone(b.sums);self.assertEqual(a['receipts'],4)
        with self.assertRaises(ValueError):b.step(5,[0]*4,[1]*4)
