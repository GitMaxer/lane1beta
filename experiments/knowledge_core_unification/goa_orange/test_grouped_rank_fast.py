"""Private grouped rank scoring, exact scores/maps and HKB receipt parity."""
import unittest
from unittest.mock import patch
import numpy as np
from .grouped_rank_fast import select_grouped_rank_fast
from .rank_selection_fast import select_rank_family_fast
from .reduced_rank_interspace import select_rank_family
from .cross_space_ranked import align_ranked,project_ranked_current
from .test_cross_space_ranked import rectangular_world

class GroupedRankTests(unittest.TestCase):
    def assert_parity(self,X,Y,g,**kw):
        a=select_rank_family(X,Y,g,**{k:v for k,v in kw.items()if k!="max_workspace_bytes"})
        b=select_grouped_rank_fast(X,Y,g,**kw);c=b.selection
        self.assertEqual(a.fit_group_scores,c.fit_group_scores)
        self.assertEqual(a.best_rank.digest,c.best_rank.digest)
        self.assertEqual(a.one_se_rank.digest,c.one_se_rank.digest)
        self.assertEqual(tuple(m.digest for m in a.per_rank),tuple(m.digest for m in c.per_rank))
        self.assertFalse(b.execution_permitted)
        return b

    def test_exact_rescore_nonfallback_unequal_groups(self):
        for seed in range(6):
            rng=np.random.default_rng(seed);g=np.repeat(np.arange(12),rng.integers(2,8,12))
            X=rng.normal(size=(len(g),8));Y=X@rng.normal(size=(8,6))+rng.normal(size=(len(g),6))
            p=rng.permutation(len(g));X,Y,g=X[p],Y[p],g[p]
            r=self.assert_parity(X,Y,g,ranks=(1,2,4,6))
            self.assertIsNone(r.fallback_reason)
            self.assertEqual(r.group_stats,12);self.assertEqual(r.private_zero_folds,12)
            self.assertEqual(r.gram_eigensystems,12);self.assertEqual(r.exact_rescore_folds,12)
            self.assertGreaterEqual(r.exact_rescore_fractions,12)

    def test_near_tie_rank_deficiency_and_zero_policy(self):
        rng=np.random.default_rng(42);g=np.repeat(np.arange(8),3)
        X=rng.normal(size=(len(g),5));Y=np.tile([1.,2.,3.],(len(g),1))
        r=self.assert_parity(X,Y,g,ranks=(1,2,3))
        self.assertIsNotNone(r.fallback_reason)
        Y=rng.normal(size=(len(g),3))
        r=self.assert_parity(X,Y,g,ranks=(1,2),fractions=(0.,))
        self.assertEqual(r.fallback_reason,"zero_only_reference")
        r=self.assert_parity(X,Y,g,ranks=(1,2),kind="isometry",fractions=(0.,))
        self.assertEqual(r.fallback_reason,"isometry_reference")

    def test_positive_only_policy_and_workspace(self):
        rng=np.random.default_rng(7);g=np.repeat(np.arange(10),3)
        X=rng.normal(size=(len(g),5));Y=X@rng.normal(size=(5,4))+rng.normal(size=(len(g),4))
        r=self.assert_parity(X,Y,g,ranks=(1,2,3),fractions=(.01,.1,.5))
        self.assertEqual(r.private_zero_folds,0)
        r=self.assert_parity(X,Y,g,ranks=(1,2),max_workspace_bytes=0)
        self.assertEqual(r.fallback_reason,"workspace")

    def test_dominant_and_one_row_reference(self):
        rng=np.random.default_rng(43);g=np.repeat(np.arange(8),3)
        X=rng.normal(size=(len(g),5));Y=rng.normal(size=(len(g),3));X[g==0]*=1e6
        r=self.assert_parity(X,Y,g,ranks=(1,2));self.assertEqual(r.fallback_reason,"deleted_group_condition")
        r=self.assert_parity(X[:8],Y[:8],np.arange(8),ranks=(1,2));self.assertEqual(r.fallback_reason,"single_row_reference")

    def test_actual_hkb_current_receipt_and_refusal_parity(self):
        admitted=0
        for seed in (619,631):
            for ds,dt in ((6,4),(8,12),(64,64)):
                b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6,
                    low_intrinsic=True,noise=.008,fit_cluster=2)
                before=b.dumps();kw=dict(fit_anchors=f,validation_anchors=c,ranks=(1,2,3),
                                          tolerance=.08,min_cal_coverage=.20)
                original=align_ranked(a,"source","target",**kw)
                seen=[]
                def new(*args,**kwargs):
                    val=select_grouped_rank_fast(*args,**kwargs);seen.append(val);return val.selection
                with patch("experiments.knowledge_core_unification.goa_orange.cross_space_ranked.select_rank_family",side_effect=new):
                    trial=align_ranked(a,"source","target",**kw)
                self.assertEqual(len(seen),1);self.assertEqual(trial.status,original.status)
                self.assertEqual(trial.validation_overlap_max,original.validation_overlap_max)
                self.assertEqual(trial.validation_coverage,original.validation_coverage)
                if original.candidate is not None:
                    admitted+=1;p,q=original.candidate,trial.candidate
                    self.assertEqual(p.digest,q.digest);self.assertEqual(p.support_digest,q.support_digest)
                    self.assertEqual(p.fit_group_scores,q.fit_group_scores)
                    left=project_ranked_current(b,a,p,h[:2]);right=project_ranked_current(b,a,q,h[:2])
                    self.assertEqual(left,right)
                    self.assertEqual(b.dumps(),before)
                    b.revoke(a.region("target").point(f[0]).pins[0])
                    self.assertEqual(project_ranked_current(b,a,q,h[:2]).status,"stale_support_hkb")
                else:self.assertEqual(b.dumps(),before)
        self.assertGreater(admitted,0)
