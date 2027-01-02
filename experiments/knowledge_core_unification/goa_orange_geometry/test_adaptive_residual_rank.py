import unittest
from unittest import mock
import numpy as np
from .benchmark_adaptive_residual_rank import choose,fold_scores
from .benchmark_predictive_geometry import fit_cross as real_fit_cross


class AdaptiveRankTest(unittest.TestCase):
    def records(self,v1,v2,converged=True):
        return [dict(nll=dict(global_sphere=2,global_diag=2,global_block3=.2,global_full=.1,factor1=v1,factor2=v2),fit_status={'factor1':{'converged':converged},'factor2':{'converged':True}})for _ in range(19)]

    def test_smallest_admissible_and_budget(self):
        r=self.records(.14,.11)
        self.assertEqual(choose(r,192)['selected'],'factor1')
        self.assertEqual(choose(r,288)['selected'],'factor1')
        r=self.records(.18,.13)
        self.assertIsNone(choose(r,192)['selected'])
        self.assertEqual(choose(r,288)['selected'],'factor2')
        self.assertIsNone(choose(self.records(.18,.17),288)['selected'])
        self.assertEqual(choose(self.records(.14,.11,False),288)['selected'],'factor2')
        with self.assertRaises(ValueError):choose(r,512)

    def test_strong_block_gate_and_no_hidden_rank_selection(self):
        r=self.records(.12,.11)
        for f in r:f['nll']['global_block3']=.08
        self.assertIsNone(choose(r,288)['selected'])
        self.assertEqual(choose(r,288)['best_fit_unqualified_audit'],'factor2')

    def test_outer_actor_absent_from_every_point_fit(self):
        rng=np.random.default_rng(42);g=np.repeat(np.arange(6),15)
        x=rng.random((len(g),12));y=x+rng.normal(size=x.shape)*.2
        seen=[]
        def checked(a,b,c):
            seen.append(set(c))
            return real_fit_cross(a,b,c)
        with mock.patch('experiments.knowledge_core_unification.goa_orange_geometry.benchmark_adaptive_residual_rank.fit_cross',side_effect=checked):
            r=fold_scores(x,y,g)
        self.assertEqual(len(seen),6)
        for groups,f in zip(seen,r):
            self.assertNotIn(f['valid_actor'],groups)
            self.assertEqual(groups,set(f['inner_fit_groups']))
            self.assertTrue(all(np.isfinite(v)for v in f['nll'].values()))
