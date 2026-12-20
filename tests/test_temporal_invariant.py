import unittest
import numpy as np
from ziwago.scco.temporal_invariant import TemporalRelations,Relation

class TemporalInvariantTests(unittest.TestCase):
    def trained(self,mode='multi'):
        m=TemporalRelations(4,budget=2,min_lift=.005)
        # Same directed motif at two lags; isolated blocks ensure no overlap.
        for t in range(24*100):
            i=t//100;u=t%100;gap=3 if i%2==0 else 20
            x=np.zeros(4,np.uint8);x[0]=u==0;x[1]=u==gap
            m.step(t,x,np.ones(4))
        m.freeze(mode);return m
    def test_multi_requires_multiple_bands(self):
        m=self.trained();self.assertIn(Relation(0,1,(0,1,2,3)),m.graph);self.assertIsNone(m.hits)
        # Identical motif but only one evidence band.
        q=TemporalRelations(2,budget=1,min_lift=.005)
        for t in range(2400):q.step(t,[t%100==0,t%100==3],[1,1])
        self.assertEqual(q.freeze('multi'),())
    def test_unseen_delay_and_order(self):
        m=self.trained();slot=m.graph.index(Relation(0,1,(0,1,2,3)));n=m.next_tick
        for i in range(150):
            out=m.step(n+i,[i==1,i in (0,41,90),0,0],[1]*4)
            self.assertEqual(int(out[slot]),int(i==41))
    def test_chemistry_at_source_and_target(self):
        m=self.trained();slot=m.graph.index(Relation(0,1,(0,1,2,3)));n=m.next_tick
        for i in range(220):
            x=[i in (0,80,160),i in (10,90,170),0,0]
            r=[.1 if i==0 else 1,.1 if i==90 else 1,1,1]
            out=m.step(n+i,x,r);self.assertEqual(int(out[slot]),int(i==170))
    def test_no_same_tick_or_self(self):
        m=self.trained();slot=m.graph.index(Relation(0,1,(0,1,2,3)));n=m.next_tick
        self.assertEqual(m.step(n,[1,1,0,0],[1]*4)[slot],0)
        self.assertTrue(all(c.source!=c.target for c in m.graph))
    def test_validation_atomic(self):
        m=TemporalRelations(3,budget=2,start_tick=5)
        for t,x,r in [(6,[1,0,0],[1]*3),(5,[2,0,0],[1]*3),(5,[1,0,0],[np.nan,1,1])]:
            with self.assertRaises(ValueError):m.step(t,x,r)
        self.assertEqual(m.next_tick,5);self.assertEqual(m.n,0);self.assertFalse(m.hits.any())
        with self.assertRaises(ValueError):TemporalRelations(257)
        with self.assertRaises(ValueError):TemporalRelations(3,bands=range(1,10),budget=2)
    def test_short_window_control(self):
        m=self.trained('short');slot=m.graph.index(Relation(0,1,(0,)));n=m.next_tick
        for i in range(100):
            out=m.step(n+i,[i==0,i in (3,20),0,0],[1]*4)
            self.assertEqual(int(out[slot]),int(i==3))
