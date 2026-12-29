"""Wave71 pure bounded, mass-matched origin planning."""
import unittest
from ziwago.scco.origin_pair import match_origin_dose


class OriginDose(unittest.TestCase):
    def test_equal_actual_slow_and_fast(self):
        r=match_origin_dose({"fresh_post":lambda f:(.02*f,.02*f),"carried":lambda f:(.04*f,.04*f)})
        self.assertTrue(r["matched"])
        self.assertEqual(r["target_slow_l1"],.02)
        self.assertEqual(r["plans"]["fresh_post"]["factor"],1.)
        self.assertAlmostEqual(r["plans"]["carried"]["factor"],.5)
    def test_abstain_without_positive_mass(self):
        r=match_origin_dose({"fresh_post":lambda f:(0.,0.),"carried":lambda f:(.04*f,.04*f)})
        self.assertFalse(r["matched"])
        self.assertEqual(r["status"],"no_common_positive_dose")
    def test_abstain_if_fast_not_matched(self):
        r=match_origin_dose({"fresh_post":lambda f:(.02*f,.01*f),"carried":lambda f:(.04*f,.04*f)})
        self.assertFalse(r["matched"])
        self.assertEqual(r["status"],"unmatched_representable_dose")
    def test_abstain_unrepresentable_slow(self):
        r=match_origin_dose({"fresh_post":lambda f:(.03*f,.03*f),"carried":lambda f:(.04*int(f),.04*int(f))})
        self.assertFalse(r["matched"])
    def test_bad_previews(self):
        with self.assertRaises(ValueError):
            match_origin_dose({"fresh_post":lambda f:(.02*f,.03*f)})
        with self.assertRaises(ValueError):
            match_origin_dose({"fresh_post":lambda f:(float("nan"),0.),"carried":lambda f:(0.,0.)})
