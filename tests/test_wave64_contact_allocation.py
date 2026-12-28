"""Small deterministic contracts for Wave64's exact allocation planner."""
import unittest
from ziwago.scco.contact_allocation import plan_split, split_capacity, rank_capacity
from ziwago.scco.replay_mass import MASS_TOL


class Wave64Contracts(unittest.TestCase):
    def test_post_sufficient_never_uses_support(self):
        r=plan_split(lambda f:.2*f,lambda f:.8*f,.5,.04,.5)
        self.assertAlmostEqual(r["predicted_l1"],.04)
        self.assertEqual(r["support_cap_l1"],0.)
        self.assertEqual(r["support_factor"],0.)

    def test_deficit_first_and_absolute_share(self):
        r=plan_split(lambda f:.04*f,lambda f:.8*f,.5,.1,.5)
        self.assertAlmostEqual(r["post_predicted_l1"],.02)
        self.assertAlmostEqual(r["support_predicted_l1"],.05)
        self.assertAlmostEqual(r["predicted_l1"],.07)
        self.assertEqual(r["post_factor"],.5)
        self.assertEqual(split_capacity(.02,.42,.1,.5),(.02,.05))

    def test_no_post_is_not_unrestricted_fallback(self):
        r=plan_split(lambda f:0.,lambda f:.8*f,.5,.1,.5)
        self.assertLessEqual(r["support_predicted_l1"],.05+MASS_TOL)
        strict=plan_split(lambda f:0.,lambda f:.8*f,.5,.1,0.)
        self.assertEqual(strict["predicted_l1"],0.)

    def test_same_class_capacity_does_not_borrow(self):
        def row(m,cohort,event,lane): return {"predicted_l1":m,"status":"positive","cohort":cohort,"event_id":event,"lane":lane}
        rows=[row(.1,"fresh","a","distinct"),row(.09,"fresh","b","distinct"),row(.2,"carried",None,None)]
        order,r,forecast=rank_capacity([0,1,2],rows,[.001,.05,None],allowance=.05,slots=1,positives={},distinct_counts={},share=0.)
        self.assertEqual(order[0],1)
        self.assertFalse(r["borrowed"])
        self.assertEqual(r["reason"],"same_class_capacity")
        self.assertEqual(forecast[1]["post_forecast_l1"],.05)

    def test_reject_invalid_mass(self):
        with self.assertRaises(ValueError): split_capacity(.2,.1,.05,.5)
        with self.assertRaises(ValueError): split_capacity(.1,.2,.05,1.)
