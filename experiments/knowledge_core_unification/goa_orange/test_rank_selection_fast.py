"""Strict-vs-private CV candidate acceleration parity, including ties."""
import unittest
import numpy as np

from .reduced_rank_interspace import select_rank_family
from .rank_selection_fast import select_rank_family_fast
from .test_cross_space_ranked import rectangular_world
from .cross_space_ranked import coalesce_groups


def assert_same(case,a,b):
    case.assertEqual(a.fit_group_scores,b.fit_group_scores)
    case.assertEqual(a.fit_group_count,b.fit_group_count)
    case.assertEqual(a.best_rank.digest,b.best_rank.digest)
    case.assertEqual(a.one_se_rank.digest,b.one_se_rank.digest)
    case.assertEqual(tuple(m.digest for m in a.per_rank),tuple(m.digest for m in b.per_rank))


class RankFastTests(unittest.TestCase):
    def test_exact_folds_and_choices_random(self):
        for seed in range(10,20):
            rng=np.random.default_rng(seed)
            g=np.repeat(np.arange(12),4)
            x=rng.normal(size=(len(g),8))
            y=x@rng.normal(size=(8,5))+rng.normal(0,.1,(len(g),5))
            for kind,frac in (("ridge",(0.,.001,.01,.1,.5)),("isometry",(0.,))):
                a=select_rank_family(x,y,g,ranks=(1,2,4),fractions=frac,kind=kind)
                b=select_rank_family_fast(x,y,g,ranks=(1,2,4),fractions=frac,kind=kind)
                assert_same(self,a,b.selection)
                self.assertFalse(b.execution_permitted)
                self.assertFalse(b.selection.execution_permitted)
                if b.fallback_reason is None:
                    self.assertLess(b.shared_basis_checks,b.private_cv_candidates)

    def test_exact_tie_falls_back(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(24,4));y=np.ones((24,3));g=np.repeat(np.arange(6),4)
        a=select_rank_family(x,y,g,ranks=(1,2),fractions=(0.,.01,.1))
        b=select_rank_family_fast(x,y,g,ranks=(1,2),fractions=(0.,.01,.1))
        self.assertIn(b.fallback_reason,("near_lambda_tie","near_rank_tie","near_compact_boundary"))
        assert_same(self,a,b.selection)

    def test_actual_hkb_support_larger_rectangular(self):
        for ds,dt in ((6,4),(64,128)):
            b,s,a,f,c,h,*_=rectangular_world(ds=ds,dt=dt,nfit=16,ncal=6,
                   low_intrinsic=True,noise=.008,fit_cluster=2)
            sr,tr=a.region("source"),a.region("target")
            x,y=(np.asarray([r.point(k).coordinate for k in f])for r in (sr,tr))
            g=np.asarray(coalesce_groups(sr,tr,f))
            self.assertEqual(len(set(g)),8)
            old=select_rank_family(x,y,g,ranks=(1,2,3))
            new=select_rank_family_fast(x,y,g,ranks=(1,2,3))
            assert_same(self,old,new.selection)


if __name__=="__main__":
    unittest.main()
