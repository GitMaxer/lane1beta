"""Rank-limited geometry contract; no target complement fabrication."""
import unittest
import numpy as np

from .reduced_rank_interspace import fit_family,select_rank_family
from .benchmark_wisdm_interspace import fit_ridge


class ReducedRankTests(unittest.TestCase):
    def test_full_rank_matches_weighted_ridge_reference(self):
        rng=np.random.default_rng(42)
        X=rng.normal(size=(80,12));Y=rng.normal(size=(80,12))
        groups=np.repeat(np.arange(20),4)
        fits=fit_family(X,Y,groups,ranks=(12,),fractions=(0.,.01,.5))
        for f in (0.,.01,.5):
            m=fits[12,f];M,t=fit_ridge(X,Y,groups,f)
            np.testing.assert_allclose(m.predict(X),X@M+t,atol=1e-12)

    def test_exact_low_rank_and_unknown_complement(self):
        rng=np.random.default_rng(7)
        X=rng.normal(size=(72,12));G=np.repeat(np.arange(18),4)
        P=rng.normal(size=(12,2));Q,_=np.linalg.qr(rng.normal(size=(12,2)))
        t=rng.normal(size=12);Y=X@P@Q.T+t
        models=fit_family(X,Y,G,ranks=(2,4,6),fractions=(0.,))
        m=models[2,0.]
        self.assertEqual(m.effective_rank,2)
        self.assertEqual(m.unknown_target_rank,10)
        self.assertEqual(m.map_bytes,(12*2+2*12+12)*8)
        np.testing.assert_allclose(m.predict(X),Y,atol=1e-12)
        known,unknown=m.target_parts(Y)
        np.testing.assert_allclose(unknown,0.,atol=1e-12)
        p=m.project(X[0]);self.assertEqual(len(p.coordinates),2)
        self.assertEqual(p.unknown_target_rank,10);self.assertFalse(p.execution_permitted)
        np.testing.assert_allclose(p.approximate_full,Y[0],atol=1e-12)
        # Add a new target direction not present during FIT; map cannot
        # reconstruct it and reports it as unknown in an evaluation read.
        v=rng.normal(size=12);v-=v@m.Q.T@m.Q
        y=Y[0]+v
        _,unresolved=m.target_parts(y)
        np.testing.assert_allclose(unresolved,v,atol=1e-12)
        self.assertNotEqual(tuple(y),p.approximate_full)
        with self.assertRaises(ValueError):
            m.Q[0,0]=0.

    def test_rank_deficient_source_and_partial_isometry(self):
        rng=np.random.default_rng(9)
        latent=rng.normal(size=(40,2))
        U,_=np.linalg.qr(rng.normal(size=(12,2)))
        V,_=np.linalg.qr(rng.normal(size=(12,2)))
        X=latent@U.T;Y=latent@V.T
        G=np.repeat(np.arange(10),4)
        m=fit_family(X,Y,G,ranks=(6,),fractions=(0.,),kind="isometry")[6,0.]
        self.assertEqual(m.effective_rank,2)
        self.assertEqual(m.unknown_target_rank,10)
        np.testing.assert_allclose(m.predict(X),Y,atol=1e-12)
        z=X[0]@m.P
        self.assertAlmostEqual(np.linalg.norm(X[0]),np.linalg.norm(z@m.Q))
        # A rank-zero source can predict only the affine mean, explicitly
        # marking every target direction unknown.
        m=fit_family(np.zeros_like(X),Y,G,ranks=(4,),fractions=(.1,))[4,.1]
        self.assertEqual(m.effective_rank,0)
        self.assertEqual(m.unknown_target_rank,12)

    def test_fit_group_rank_selection_and_memory(self):
        rng=np.random.default_rng(12)
        X=rng.normal(size=(90,8));G=np.repeat(np.arange(18),5)
        Y=X@rng.normal(size=(8,2))@rng.normal(size=(2,8)) + rng.normal(0,.01,(90,8))
        r=select_rank_family(X,Y,G,ranks=(1,2,4),fractions=(0.,.01,.1))
        self.assertEqual(r.best_rank.requested_rank,2)
        self.assertEqual(r.one_se_rank.requested_rank,2)
        self.assertEqual(r.fit_group_count,18)
        self.assertLess(r.best_rank.map_bytes,(8*8+8)*8)


if __name__=="__main__":
    unittest.main()
