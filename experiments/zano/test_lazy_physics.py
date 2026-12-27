import unittest
import math
from lazy_physics import LazyState

class Tests(unittest.TestCase):
    def test_dense_parity(self):
        s=LazyState(.2,.8,50)
        x=.2; target=.8
        events={17:.1,101:.9,400:0.}
        a=-math.expm1(-1/50)
        for t in range(1,1001):
            x=(1-a)*x+a*target
            if t in events:
                target=events[t]; s.event(t,target)
            self.assertAlmostEqual(s.read(t),x,places=12)
        s.advance(1000)
        self.assertEqual(s.updates,4)
    def test_event_causality(self):
        s=LazyState(0,0,10)
        self.assertEqual(s.event(100,1),0)
        self.assertGreater(s.read(101),0)
    def test_read_pure(self):
        s=LazyState(0,1,10)
        s.read(100)
        self.assertEqual(s.tick,0)
        self.assertEqual(s.updates,0)
    def test_invalid(self):
        s=LazyState(0,1,10); s.advance(5)
        with self.assertRaises(ValueError): s.event(4,0)
        with self.assertRaises(ValueError): s.event(6,float("nan"))
        self.assertEqual(s.tick,5)
