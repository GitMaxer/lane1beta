import unittest
from .arrival_native import ClockLedger
class ActualClock(unittest.TestCase):
    def test_strict_clock_and_ambiguity(self):
        x=ClockLedger(17)
        with self.assertRaises(ValueError):x.receive(19,[0])
        x.receive(18,[0]);x.receive(19,[1]);self.assertEqual(x.relation(0,1),0)
        self.assertEqual(x.relation(1,0),2)
        with self.assertRaises(ValueError):x.receive(19,[0])
        x.receive(20,[0]);self.assertIsNone(x.relation(0,1))
        y=ClockLedger(0);y.receive(1,[0,1]);self.assertEqual(y.relation(0,1),1)

    def test_unresolved_interference(self):
        x=ClockLedger(0);x.receive(1,[0]);x.receive(2,[None]);x.receive(3,[1]);self.assertIsNone(x.relation(0,1))
