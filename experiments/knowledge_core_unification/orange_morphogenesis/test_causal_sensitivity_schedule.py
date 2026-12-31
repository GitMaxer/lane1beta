import unittest,numpy as np
from .causal_sensitivity_schedule import CausalPulseSchedule,sensitivity
class TestSchedule(unittest.TestCase):
    def test_exact_quota_and_causal(self):
        for seq in ([0.]*16,[1.]*16,[.1,.2,.3,.4]*4):
            x=CausalPulseSchedule(16,4,.3);v=[x.tick(s) for s in seq];self.assertEqual(sum(v),4);self.assertEqual(x.used,4)
            with self.assertRaises(ValueError):x.tick(0.)
        a=CausalPulseSchedule(16,4,.4);b=CausalPulseSchedule(16,4,.4);self.assertEqual([a.tick(.2) for _ in range(5)],[b.tick(.2) for _ in range(5)]);self.assertEqual(sensitivity(np.array([.1,.2,0.,1.]),np.array([0.,1.,0.,0.]),np.array([False,False,True,False])),.25)
