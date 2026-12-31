"""The combined shared owner never turns numerical candidate into authority."""
import unittest
from .wave17_concordance import panel


class ConcordanceRegression(unittest.TestCase):
    def test_fixed_query_relation_and_address_intervention(self):
        outcome = panel(12251, 256)
        trace = outcome["trace"]
        self.assertEqual(len(trace["initial"]), 4)
        self.assertEqual(outcome["initially_refused"], {2: "unknown"})
        self.assertEqual(trace["address_swap"][:2], [
            (0, "held-1", "independent_orientation_disagrees"),
            (1, "held-0", "independent_orientation_disagrees"),
        ])
        self.assertEqual(trace["relation_restore"], trace["initial"])
        self.assertEqual(trace["relation_revoked"], 3)
        self.assertEqual(trace["chart_revoked"], 3)
        self.assertGreater(outcome["changed_l2"], .01)
        self.assertLess(outcome["restored_error"], 1e-8)
        self.assertEqual(outcome["physical_ticks"], 0)
        self.assertFalse(outcome["execution_permitted"])
