"""Early FIT stop avoids expensive fits; no CAL retry."""
import unittest
from unittest.mock import patch
import numpy as np
from .staged_fit_selection import fit_staged
from .risk_compute_selection import fit_outer,risk_table,decide,qualify

class StagedTests(unittest.TestCase):
    def test_sufficient_mean_skips_expensive_fit(self):
        rng=np.random.default_rng(42)
        X=rng.normal(size=(24,4));Y=np.tile([.2,.3,.4,.5],(24,1))
        g=np.repeat(np.arange(8),3)
        with patch("experiments.knowledge_core_unification.goa_orange.risk_compute_selection.grouped_select",side_effect=AssertionError), patch("experiments.knowledge_core_unification.goa_orange.risk_compute_selection.select_rank_family_fast",side_effect=AssertionError):
            f=fit_staged(X,Y,g,task="wisdm",compact_rank=1,tolerance=1.5)
        self.assertTrue(f.mean_only)
        self.assertEqual(f.expensive_folds,0);self.assertEqual(f.mean_folds,9)
        self.assertEqual(set(f.nested.final.models),{"mean"})
        # The independent CAL target changes. This must not trigger training
        # of a fallback, even if a more complex model might be available.
        q=qualify(f.nested.final,f.decision.model,tolerance=1.5,cal_x=X[:4],
                  cal_y=Y[:4]+100,cal_groups=range(100,104),held_x=X[4:],
                  held_y=Y[4:],held_groups=range(200,220),min_cal_groups=3)
        self.assertEqual(q.status,"cal_refused_no_retry")

    def test_fallback_exact_complete_nested_result(self):
        rng=np.random.default_rng(8);X=rng.normal(size=(24,4));Y=X.copy()
        g=np.repeat(np.arange(8),3)
        f=fit_staged(X,Y,g,task="wisdm",compact_rank=2,tolerance=1.5)
        full=fit_outer(X,Y,g,task="wisdm",compact_rank=2)
        self.assertFalse(f.mean_only);self.assertEqual(f.expensive_folds,9)
        self.assertEqual(f.nested.outer_errors,full.outer_errors)
        self.assertEqual(risk_table(f.nested,1.5),risk_table(full,1.5))
        self.assertEqual(f.decision.model,decide(full,1.5,"cost_full").model)
        for name in full.final.models:
            np.testing.assert_array_equal(f.nested.final.models[name].predict(X),
                                          full.final.models[name].predict(X))

    def test_fit_refusal_and_independent_reference(self):
        rng=np.random.default_rng(7);X=rng.normal(size=(24,4));Y=rng.normal(size=(24,4))
        g=np.repeat(np.arange(8),3)
        Xr=np.vstack((X,X[:3]));Yr=np.vstack((Y,Y[:3]));gr=np.r_[g,[9]*3]
        f=fit_staged(X,Y,g,task="wisdm",compact_rank=2,tolerance=.01,scale_reference=(Xr,Yr,gr))
        self.assertFalse(f.mean_only);self.assertIsNone(f.decision.model)
        self.assertIn(9,f.nested.final.fit_group_ids)
        q=qualify(f.nested.final,f.decision.model,tolerance=.01,cal_x=X[:3],cal_y=Y[:3],
                  cal_groups=(9,50,51),held_x=X[3:],held_y=Y[3:],
                  held_groups=range(100,121),min_cal_groups=3)
        self.assertEqual(q.status,"dependent_cal_or_held")
