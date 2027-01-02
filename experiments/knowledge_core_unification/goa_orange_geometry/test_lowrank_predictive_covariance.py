import math,unittest
import numpy as np
from .lowrank_predictive_covariance import LowRankCovariance,residual_covariance,spectral_init,factor_em,gaussian_objective


class LowRankCovarianceTest(unittest.TestCase):
    def test_exact_scores_logdet_and_source_only_regions(self):
        rng=np.random.default_rng(42)
        for k in (1,2,3):
            s=LowRankCovariance(np.exp(rng.normal(size=12)),rng.normal(size=(12,k)))
            r=rng.normal(size=(70,12));c=s.dense;p=s.prepare()
            d=np.linalg.norm(np.linalg.solve(np.linalg.cholesky(c),r.T),axis=0)
            np.testing.assert_allclose(s.score(r),d,rtol=1e-12,atol=1e-12)
            self.assertAlmostEqual(p.logdet,np.linalg.slogdet(c)[1],places=11)
            half,logv=p.region(70,3)
            np.testing.assert_allclose(half,np.broadcast_to(3*np.sqrt(np.diag(c)),r.shape))
            self.assertTrue(np.isfinite(logv));self.assertEqual(s.nbytes,(12+12*k)*8)
            with self.assertRaises(ValueError):s.diagonal[0]=0
            with self.assertRaises(ValueError):p.region(1,math.inf)

    def test_positive_floor_and_extreme_stable_identity(self):
        # Direct inverse subtraction loses precision along a dominant factor;
        # variational identity remains positive and accurate in aligned case.
        d=np.full(12,1e-10);u=np.full((12,1),1e5)
        s=LowRankCovariance(d,u);r=np.ones((3,12))
        expected=math.sqrt(12/(1e-10+12*1e10))
        np.testing.assert_allclose(s.score(r),expected,rtol=1e-3)
        with self.assertRaises(ValueError):LowRankCovariance([0.,1.],[[1],[1]])
        with self.assertRaises(ValueError):LowRankCovariance([1.,1.],[[np.nan],[1]])
        with self.assertRaises(ValueError):s.score(np.zeros((1,18)))

    def test_em_improves_same_rank_spectral_and_known_covariance(self):
        rng=np.random.default_rng(100);D=np.linspace(.3,1.5,12);U=rng.normal(size=(12,1))
        C=np.diag(D)+U@U.T
        s,st=factor_em(C,1)
        self.assertTrue(st['converged']);self.assertGreaterEqual(st['min_accepted_improvement'],0)
        self.assertLessEqual(st['objective'],gaussian_objective(C,spectral_init(C,1))+1e-10)
        np.testing.assert_allclose(s.dense,C,rtol=.005,atol=.005)
        self.assertGreaterEqual(s.diagonal.min(),st['floor'])

    def test_actor_balanced_covariance(self):
        rng=np.random.default_rng(4);r=rng.normal(size=(20,12));g=np.repeat([0,1],10)
        C=residual_covariance(r,g)
        C2=residual_covariance(np.r_[r,r[:10]],np.r_[g,g[:10]])
        np.testing.assert_allclose(C,C2,rtol=1e-12,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(C)[0],0)
