import unittest
from lazy_physics import LazyState
from event_scheduler import Scheduler
class Tests(unittest.TestCase):
    def test_crossing(self):
        s=Scheduler([LazyState(0,1,10)],.5)
        self.assertEqual(s.advance(6),[])
        self.assertEqual(s.advance(7),[(7,0)])
    def test_cancel(self):
        s=Scheduler([LazyState(0,1,10)],.5)
        s.event(3,0,0)
        self.assertEqual(s.advance(100),[])
    def test_order(self):
        s=Scheduler([LazyState(0,1,20),LazyState(0,1,10)],.5)
        self.assertEqual(s.advance(100),[(7,1),(14,0)])
    def test_retarget(self):
        s=Scheduler([LazyState(0,0,10)],.5)
        s.event(100,0,1)
        self.assertEqual(s.advance(200),[(107,0)])
    def test_unreachable(self):
        s=Scheduler([LazyState(0,.5,10)],.5)
        self.assertEqual(s.advance(1000),[])
