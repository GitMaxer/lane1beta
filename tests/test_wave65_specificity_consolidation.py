"""Wave65 pure planner/ledger contracts, including Wave64's observed failure."""
import unittest
from ziwago.scco.contact_allocation import rank_capacity
from ziwago.scco.specificity_consolidation import (
    rank_post_priority, plan_specificity_split, settle_specificity,
    SUPPORT_FRACTION, ROUNDING_RESERVE,
)


class Wave65Contracts(unittest.TestCase):
    def test_support_cannot_qualify_weak_post_candidate(self):
        def row(m,cohort,event,lane):
            return {"predicted_l1":m,"status":"positive","cohort":cohort,
                    "event_id":event,"lane":lane}
        rows=[row(.185,"fresh","a","distinct"),row(.09,"fresh","b","distinct"),
              row(.2,"carried",None,None)]
        args=dict(allowance=.05,slots=2,positives={},distinct_counts={})
        _,prior,_=rank_capacity([0,1,2],rows,[.00007829,.0331925,None],**args,share=.5)
        self.assertEqual(prior["selected_index"],0)  # Wave64 support masked insufficiency.
        order,r,forecast=rank_post_priority([0,1,2],rows,[.00007829,.0331925,None],**args)
        self.assertEqual(order[0],1)
        self.assertEqual(r["ranking_basis"],"post_only_fresh")
        self.assertEqual(r["selected_support_forecast_l1"],0.)
        self.assertEqual(r["selected_predicted_l1"],.0331925)
        self.assertEqual(forecast[0]["predicted_l1"],.00007829)
        self.assertFalse(r["borrowed"])

    def test_no_post_is_not_eligible_even_with_full_capacity(self):
        rows=[{"predicted_l1":.2,"status":"positive","cohort":"fresh","event_id":"a","lane":"distinct"}]
        _,r,forecast=rank_post_priority([0],rows,[0.],allowance=.05,slots=1,positives={},distinct_counts={})
        self.assertIsNone(r["selected_index"])
        self.assertEqual(forecast[0]["status"],"no_capacity")

    def test_capture_and_cumulative_support_limits(self):
        p=plan_specificity_split(lambda f:.04*f,lambda f:.8*f,.5,.1,prior_post=0.,prior_support=0.)
        self.assertAlmostEqual(p["post_predicted_l1"],.02)
        self.assertAlmostEqual(p["support_cap_l1"],.02/3-ROUNDING_RESERVE)
        self.assertGreater(p["support_predicted_l1"],0.)
        self.assertLessEqual(p["support_predicted_l1"],p["post_predicted_l1"]/3)
        r=settle_specificity(p["specificity"],p["post_predicted_l1"],p["support_predicted_l1"],prior_post=0.,prior_support=0.)
        self.assertLessEqual(r["support_fraction_after"],SUPPORT_FRACTION)
        q=plan_specificity_split(lambda f:.01*f,lambda f:2*f,.5,.1,
            prior_post=r["post_after_l1"],prior_support=r["support_after_l1"])
        self.assertLessEqual(q["support_predicted_l1"],q["post_predicted_l1"]/3)
        t=settle_specificity(q["specificity"],q["post_predicted_l1"],q["support_predicted_l1"],
            prior_post=r["post_after_l1"],prior_support=r["support_after_l1"])
        self.assertLessEqual(t["support_fraction_after"],SUPPORT_FRACTION)

    def test_prior_post_cannot_subsidize_zero_post_or_micro_support(self):
        for post in (0.,1e-9):
            p=plan_specificity_split(lambda f:post*f,lambda f:.8*f,.5,.1,prior_post=.1,prior_support=0.)
            self.assertEqual(p["support_factor"],0.)
            self.assertEqual(p["support_predicted_l1"],0.)
        self.assertEqual(plan_specificity_split(lambda f:0.,lambda f:0.,.5,.1,prior_post=.1,prior_support=0.)
                         ["specificity"]["reason"],"zero_post_abstain")

    def test_post_fills_allowance(self):
        p=plan_specificity_split(lambda f:.2*f,lambda f:.8*f,.5,.04,prior_post=0.,prior_support=0.)
        self.assertAlmostEqual(p["post_predicted_l1"],.04)
        self.assertEqual(p["support_cap_l1"],0.)
        self.assertEqual(p["specificity"]["reason"],"post_filled_allowance")

    def test_reject_stale_or_invalid_actual_ledger(self):
        p=plan_specificity_split(lambda f:.04*f,lambda f:.8*f,.5,.1,prior_post=0.,prior_support=0.)
        rec=p["specificity"]
        for post,support in ((0.,1e-9),(.02,.01),(1e-9,1e-8)):
            with self.assertRaises(RuntimeError):
                settle_specificity(rec,post,support,prior_post=0.,prior_support=0.)
        with self.assertRaises(RuntimeError):
            settle_specificity(rec,.02,0.,prior_post=.01,prior_support=0.)
        with self.assertRaises(ValueError):
            plan_specificity_split(lambda f:.04*f,lambda f:.8*f,.5,.1,prior_post=.01,prior_support=.02)
