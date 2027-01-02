"""Model-family FIT-only risk decisions and one independent CAL attempt."""
import unittest
import numpy as np

from .risk_compute_selection import fit_outer,fit_family,decide,risk_table,qualify


class RiskComputeTests(unittest.TestCase):
    def test_constant_target_cheapest_if_no_effect(self):
        rng=np.random.default_rng(42)
        X=rng.normal(size=(24,4));Y=np.tile([.2,.3,.4,.5],(24,1))
        g=np.repeat(np.arange(8),3)
        f=fit_outer(X,Y,g,task="wisdm",compact_rank=1)
        for policy in ("risk_best_full","cost_full","cost_compact"):
            q=decide(f,1.5,policy)
            self.assertEqual(q.status,"candidate_only")
            self.assertEqual(q.model,"mean")
            self.assertEqual(q.fit_risk.map_bytes,4*8)
            self.assertFalse(q.execution_permitted)

    def test_rank_one_effect_and_cal_refusal_without_retry(self):
        rng=np.random.default_rng(7)
        X=rng.normal(size=(30,3))
        X[:,0]=np.tile([-1.,1.],15)
        Y=np.zeros((30,3));Y[:,0]=X[:,0]
        g=np.repeat(np.arange(10),3)
        f=fit_outer(X,Y,g,task="hapt",compact_rank=1)
        q=decide(f,15.,"cost_compact")
        self.assertEqual(q.status,"candidate_only")
        self.assertEqual(q.model,"rank_small")
        self.assertEqual(q.fit_risk.unknown_target_rank,2)
        self.assertEqual(q.fit_risk.map_bytes,72)
        cal_x=X[:6];cal_y=-Y[:6];held_x=X[6:];held_y=Y[6:]
        bad=qualify(f.final,q.model,tolerance=15.,cal_x=cal_x,cal_y=cal_y,
                   cal_groups=np.arange(100,106),held_x=held_x,held_y=held_y,held_groups=np.arange(200,224),min_cal_groups=3)
        self.assertEqual(bad.status,"cal_refused_no_retry")
        self.assertEqual(bad.served,0)
        leak=qualify(f.final,q.model,tolerance=15.,cal_x=cal_x,cal_y=cal_y,
                   cal_groups=np.arange(6),held_x=held_x,held_y=held_y,
                   held_groups=np.arange(200,224),min_cal_groups=3)
        self.assertEqual(leak.status,"dependent_cal_or_held")

    def test_unpredictable_explicit_fit_refusal(self):
        rng=np.random.default_rng(17)
        X=rng.normal(size=(40,6));Y=rng.normal(size=(40,6));g=np.repeat(np.arange(10),4)
        f=fit_outer(X,Y,g,task="wisdm",compact_rank=2)
        for p in ("risk_best_full","cost_full","cost_compact"):
            q=decide(f,.20,p)
            self.assertEqual(q.status,"fit_refused")
            self.assertIsNone(q.model)

    def test_shared_fit_reference_groups_also_count_for_cal_independence(self):
        rng=np.random.default_rng(44)
        g=np.arange(8);X=rng.normal(size=(8,4));Y=rng.normal(size=(8,4))
        rg=np.repeat(np.arange(9),2);RX=rng.normal(size=(18,4));RY=rng.normal(size=(18,4))
        f=fit_outer(X,Y,g,task="wisdm",compact_rank=1,scale_reference=(RX,RY,rg))
        self.assertIn(8,f.final.fit_group_ids)
        q=qualify(f.final,"mean",tolerance=10.,cal_x=X[:3],cal_y=Y[:3],
                  cal_groups=(8,50,51),held_x=X[3:],held_y=Y[3:],
                  held_groups=tuple(range(100,105)),min_cal_groups=3)
        self.assertEqual(q.status,"dependent_cal_or_held")

    def test_outer_scale_does_not_read_outer_held_group(self):
        rng=np.random.default_rng(19)
        g=np.repeat(np.arange(7),4)
        X=rng.normal(size=(len(g),4));Y=rng.normal(size=(len(g),4))
        X[g==0]+=100;Y[g==0]-=50
        f=fit_outer(X,Y,g,task="wisdm",compact_rank=1)
        keep=g!=0
        direct=fit_family(X[keep],Y[keep],g[keep],task="wisdm",compact_rank=1)
        self.assertLess(float(np.max(abs(direct.source_mean))),2)
        for name in direct.models:
            np.testing.assert_array_equal(f.outer_errors[name][0],
                                           direct.errors(name,X[~keep],Y[~keep]))
        self.assertEqual(f.outer_training_fits,7)


if __name__=="__main__":
    unittest.main()
