"""A protected adverse effect is counted even when destination q is zero."""
import unittest
from verify_hazard import harm_aggregate

class Hazard(unittest.TestCase):
    def test_inactive_receiver_does_not_hide_harm(self):
        r=dict(source=0,destination=1,pulse_step=0,lag=1,dose=.10,receiver_live=False,
               protected=[1]+[0]*63,base_margin=[.1]*64,other_margin=[-.1]+[.1]*63,
               base_sd=[.01]*64,base_spike=[1]*64,other_spike=[0]+[1]*63)
        a=harm_aggregate([r])
        self.assertEqual(a["live_receiver_events"],0)
        self.assertEqual(a["protected_eroded_cells"],1)
        self.assertEqual(a["protected_spike_changes"],1)
        self.assertEqual(a["hazard_edges"],1)
        self.assertGreater(a["positive_harm_sum"],0.)
