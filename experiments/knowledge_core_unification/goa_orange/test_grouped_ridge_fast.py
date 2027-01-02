"""Exact final grouped ridge parity and conservative fallback."""
import unittest
import numpy as np
from .grouped_ridge_fast import select_grouped_fast,strict_group_scores
from .benchmark_wisdm_interspace import grouped_select

class GroupedRidgeTests(unittest.TestCase):
    def assert_parity(self,X,Y,g,solver="spectral",**kw):
        M,t,f=grouped_select(X,Y,g)
        r=select_grouped_fast(X,Y,g,solver=solver,**kw)
        self.assertEqual(r.fraction,f)
        self.assertEqual(r.matrix.tobytes(),M.tobytes())
        self.assertEqual(r.origin.tobytes(),t.tobytes())
        self.assertFalse(r.execution_permitted)
        if len(set(g))<len(g):
            np.testing.assert_allclose(r.scores,strict_group_scores(X,Y,g),rtol=1e-8,atol=1e-9)
        return r

    def test_unequal_group_counts_and_modes(self):
        for seed in range(8):
            rng=np.random.default_rng(seed)
            g=np.repeat(np.arange(12),rng.integers(1,8,size=12))
            X=rng.normal(size=(len(g),8));Y=X@rng.normal(size=(8,5))+rng.normal(size=(len(g),5))
            p=rng.permutation(len(g));X,Y,g=X[p],Y[p],g[p]
            for solver in ("spectral","solve"):
                r=self.assert_parity(X,Y,g,solver)
                self.assertEqual(r.stats_groups,12)
                if r.fallback_reason is None:
                    self.assertEqual(r.zero_fits,12)
                    self.assertEqual(r.eigen_fits,12 if solver=="spectral"else 0)
                    self.assertEqual(r.positive_solves,84 if solver=="solve"else 0)
                with self.assertRaises(ValueError):r.matrix[0,0]=99.

    def test_rank_deficient_and_score_tie(self):
        rng=np.random.default_rng(42);g=np.repeat(np.arange(8),3)
        A=rng.normal(size=(len(g),2));X=A@rng.normal(size=(2,16));Y=np.tile([1.,2.,3.],(len(g),1))
        r=self.assert_parity(X,Y,g)
        self.assertEqual(r.fallback_reason,"score_gap")
        self.assertEqual(r.reference_group_cv_fits,8*8)

    def test_dominant_deleted_group_and_offset(self):
        rng=np.random.default_rng(7);g=np.repeat(np.arange(8),3)
        X=rng.normal(size=(len(g),5));Y=rng.normal(size=(len(g),3))
        X[g==0]*=1e6
        r=self.assert_parity(X,Y,g);self.assertEqual(r.fallback_reason,"deleted_group_condition")
        X=rng.normal(size=(len(g),5))+1e10
        r=self.assert_parity(X,Y,g);self.assertEqual(r.fallback_reason,"offset_condition")

    def test_workspace_and_single_row_reference(self):
        rng=np.random.default_rng(11);g=np.repeat(np.arange(8),3)
        X=rng.normal(size=(len(g),5));Y=rng.normal(size=(len(g),3))
        r=self.assert_parity(X,Y,g,max_workspace_bytes=0);self.assertEqual(r.fallback_reason,"workspace")
        r=self.assert_parity(X[:8],Y[:8],np.arange(8));self.assertEqual(r.fallback_reason,"single_row_reference")

    def test_repeated_group_rows_no_independent_weight(self):
        rng=np.random.default_rng(12);g=np.repeat(np.arange(12),2)
        X=rng.normal(size=(len(g),5));Y=X@rng.normal(size=(5,3))+rng.normal(size=(len(g),3))
        a=self.assert_parity(X,Y,g)
        # Repetition of one complete group cannot increase its relative
        # weight; arithmetic may differ only by floating-point reduction.
        sel=g==0
        b=self.assert_parity(np.r_[X,X[sel],X[sel]],np.r_[Y,Y[sel],Y[sel]],np.r_[g,g[sel],g[sel]])
        self.assertEqual(a.fraction,b.fraction)
        np.testing.assert_allclose(a.matrix,b.matrix,atol=1e-12,rtol=0)

    def test_invalid_nonfinite_and_insufficient_groups(self):
        with self.assertRaises(ValueError):select_grouped_fast(np.ones((4,2)),np.ones((4,2)),[0,0,1,1])
        with self.assertRaises(ValueError):select_grouped_fast(np.full((4,2),np.nan),np.ones((4,2)),range(4))
