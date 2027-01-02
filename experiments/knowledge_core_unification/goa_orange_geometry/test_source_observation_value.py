import unittest
import numpy as np
from .source_observation_value import SourceWindowBank,top_slots,fit_risk,weighted_quantile
from .benchmark_source_observation_value import models,apply,compare


class SourceObservationValueTest(unittest.TestCase):
    def test_exact_budget_bank_no_duplicate_and_no_unselected_access(self):
        w=np.ones((5,2,12));w[2:,1,:]=np.nan
        b=SourceWindowBank(w)
        with self.assertRaises(ValueError):b.second([0])
        x=b.first();self.assertEqual(x.shape,(5,12))
        np.testing.assert_array_equal(b.second([1,0]),np.ones((2,12)))
        self.assertEqual(b.counts,(5,2))
        with self.assertRaises(ValueError):b.second([1])
        with self.assertRaises(ValueError):b.second([2])
        with self.assertRaises(ValueError):b.first()
        self.assertEqual(b.counts,(5,2))

    def test_deterministic_source_only_budget_and_fit_risk(self):
        np.testing.assert_array_equal(top_slots([1,2,2,0],2),[1,2])
        with self.assertRaises(ValueError):top_slots([1],2)
        rng=np.random.default_rng(42);x=rng.normal(size=(90,12));g=np.repeat(np.arange(9),10)
        y=2*x[:,0]-x[:,1]
        r=fit_risk(x,y,g)
        self.assertGreater(np.corrcoef(r(x),y)[0,1],.97)
        self.assertEqual(r.nbytes,296)
        self.assertEqual(weighted_quantile([1,2,3],[.2,.3,.5],.5),2)

    def test_real_stage_policy_poison_proof(self):
        rng=np.random.default_rng(42);w=rng.random((80,2,12));g=np.repeat(np.arange(8),10)
        y=w.mean(1)+rng.normal(size=(80,12))*.05
        m=models(w,y,g)
        pred,risk,sel,count=apply(w,m,'expected_gain',23,42,poison_proof=True)
        self.assertEqual(pred.shape,(80,12));self.assertEqual(sel.sum(),23)
        self.assertEqual(count['poison_unselected_exact'],57)
        self.assertTrue(np.all(risk>=0))

    def test_cal_selects_control_without_held_selection(self):
        def row(mse):
            return dict(mse=mse,per_actor={str(a):mse for a in range(20)})
        from .benchmark_source_observation_value import CONTROLS,BUDGETS
        cal={str(b):{m:row(.5 if m=='fixed'else .8)for m in CONTROLS}|{'expected_gain':row(.4)}for b in BUDGETS}
        held={str(b):{m:row(.2 if m=='random'else .7)for m in CONTROLS}|{'expected_gain':row(.45)}for b in BUDGETS}
        out=compare({'budgets':cal},{'budgets':held})
        self.assertEqual(out['0.5']['held']['control'],'fixed')
        self.assertTrue(out['0.5']['cal_promotes'])
