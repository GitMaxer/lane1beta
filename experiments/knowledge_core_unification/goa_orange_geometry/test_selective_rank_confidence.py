import unittest
import numpy as np
from .selective_rank_confidence import (margin,agreement_confidence,exact_mask,fit_cut,risk)
from .benchmark_selective_source_confidence import plans,source_predictor_choice
from .cross_view_residual_metric import MODES


class SelectiveConfidenceTest(unittest.TestCase):
    def test_exact_group_quota_and_agreement_order(self):
        a=np.array([.8,.7,.01,-.8, .2,-.7,.1,.4]);b=np.array([.6,-.6,.01,-.7,.1,.6,-.1,.4])
        s,agree,disagree=agreement_confidence(a,b)
        self.assertTrue(np.min(s[agree])>np.max(s[disagree]))
        g=np.repeat([1,2],4)
        for cov in (.25,.5,.75):
            m=exact_mask(s,g,cov)
            self.assertEqual(int(m[:4].sum()),int(4*cov));self.assertEqual(int(m[4:].sum()),int(4*cov))
        self.assertEqual(float(margin([0],[0])[0]),0.)
        with self.assertRaises(ValueError):margin([-1],[1])

    def test_cal_cut_exact_ties_and_held_threshold(self):
        s=np.ones(10);u=np.arange(10)/10
        cut=fit_cut(s,u,.4)
        self.assertEqual(cut.cal_count,4);np.testing.assert_array_equal(cut.apply(s,u),u<=.3)
        new=np.array([2.,1.,1.,0.]);tie=np.array([.9,.2,.9,.1])
        np.testing.assert_array_equal(cut.apply(new,tie),[True,True,False,False])
        with self.assertRaises(ValueError):fit_cut(s,np.zeros(10),.5)

    def test_conservative_unsupported_never_counted_correct(self):
        r=risk([1,1,-1,0],[1,1,1,1],[True,False,True,True],[True,True,True,True],[0,0,1,1])
        self.assertEqual(r['accepted_unsupported'],1);self.assertEqual(r['accepted_definite'],3)
        self.assertAlmostEqual(r['conservative_risk'],.625);self.assertAlmostEqual(r['definite_risk'],.375)
        r=risk([1,1],[1,1],[True,False],[False,False],[0,1]);self.assertIsNone(r['conservative_risk'])

    def test_source_only_plan_exact_before_target_argument(self):
        rng=np.random.default_rng(42)
        def source(n):
            a=rng.uniform(-1,1,n);b=rng.uniform(-1,1,n)
            return dict(raw=(a,b),models={m:dict(role=(a,b),combined=(a+b)/2)for m in MODES},groups=np.repeat(np.arange(2),n//2))
        c=source(100);h=source(120);p=plans(c,h,'euclidean','full_psd',41)
        for data in p.values():
            self.assertEqual(data['rows']['0.5']['exact'].sum(),60)
        # Recomputing unchanged source confidence yields identical masks.
        q=plans(c,h,'euclidean','full_psd',41)
        np.testing.assert_array_equal(p['agreement']['rows']['0.5']['exact'],q['agreement']['rows']['0.5']['exact'])
