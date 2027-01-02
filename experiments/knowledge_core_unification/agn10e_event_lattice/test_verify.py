"""Small independent receipt arithmetic, explicitly synthetic."""
import unittest
from verify import ARMS,matches,receipts

def path(doses):
    return dict(per_atom=[dict(zone=0,atom=0,dose=sum(doses))],
        actions=[dict(zone=0,atom=0,step=i,dose=d) for i,d in enumerate(doses)],
        total_dose=sum(doses))

def panel(doses):
    return dict(sessions=[dict(phase=1,group=0,costs={a:[path(doses[a])] for a in ARMS})])

class IndependentVerifier(unittest.TestCase):
    def test_inactive_not_qualification(self):
        p=panel({a:[0.,0.] for a in ARMS});r=matches(p,"temporal")
        self.assertFalse(r["all_exact"]);self.assertEqual(r["matched_groups"],0)
    def test_timing_control_compares_total_but_reports_event(self):
        doses={a:[.025,.025] for a in ARMS};doses["pulse"]=[.05,0.]
        r=matches(panel(doses),"temporal")
        self.assertTrue(r["all_exact"]);self.assertEqual(r["matched_groups"],1)
        self.assertAlmostEqual(r["arms"]["pulse"]["max_event_error"],.025)
    def test_same_total_wrong_event_is_not_exact(self):
        doses={a:[.025,.025,0.] for a in ARMS};doses["no_trace"]=[0.,.025,.025]
        r=matches(panel(doses),"temporal")
        self.assertFalse(r["all_exact"]);self.assertEqual(r["arms"]["no_trace"]["exact"],0)
        self.assertEqual(r["matched_groups"],0)
    def test_duplicate_atom_or_event_rejected(self):
        p=path([.025]);p["actions"].append(p["actions"][0])
        with self.assertRaises(AssertionError):receipts(p)
