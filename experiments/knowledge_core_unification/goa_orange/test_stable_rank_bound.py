"""Convex-mixture rank upper proof, independent verification and gaps."""
import unittest
from dataclasses import replace
import numpy as np
from .stable_subspace import select_stable_subspace
from .stable_rank_bound import search_rank_upper,verify_upper_certificate

class RankBoundTests(unittest.TestCase):
    def test_uniform_mixture_proves_stronger_global_bound(self):
        q=np.eye(3);folds=(q[:2],q[[0,2]],q)
        p=search_rank_upper(q,folds,threshold=.80,known_feasible_rank=1)
        self.assertEqual(p.individual_upper,2);self.assertEqual(p.mean_upper,1)
        self.assertEqual(p.final_upper,1);self.assertEqual(p.unresolved_rank_gap,0)
        self.assertTrue(verify_upper_certificate(q,folds,p.certificate,expected_threshold=.80))
        self.assertLess(p.certificate.tail_rayleigh_upper,.8)
        self.assertEqual(p.certificate.digest,search_rank_upper(q,folds,threshold=.80,known_feasible_rank=1).certificate.digest)

    def test_pair_mixture_with_diluting_identity_folds(self):
        q=np.eye(3);folds=(q[:2],q[[0,2]],*(q for _ in range(8)))
        p=search_rank_upper(q,folds,threshold=.80,known_feasible_rank=1)
        self.assertEqual(p.individual_upper,2);self.assertEqual(p.mean_upper,2)
        self.assertEqual(p.pair_upper,1);self.assertEqual(p.final_upper,1)
        self.assertEqual(p.winning_method,"pair")
        self.assertTrue(verify_upper_certificate(q,folds,p.certificate))
        complete=search_rank_upper(q,folds,threshold=.80,known_feasible_rank=1,early_stop=False)
        self.assertEqual(p.final_upper,complete.final_upper)
        self.assertLess(p.candidates_evaluated,complete.candidates_evaluated)

    def test_zero_rank_proved_or_explicit_relaxation_gap(self):
        q=np.eye(3);folds=(q[:2],q[[0,2]],q[1:])
        p=search_rank_upper(q,folds,threshold=.70,known_feasible_rank=0)
        self.assertEqual(p.final_upper,0);self.assertTrue(verify_upper_certificate(q,folds,p.certificate))
        # Three equally spaced line subspaces have no rank1 direction
        # at tau .4 (exact 2D envelope), but all convex mixtures trace1,
        # so their max eigenvalue >= .5: convex bound alone cannot prove0.
        q=np.eye(2);angles=(0.,np.pi/3,2*np.pi/3)
        folds=tuple(np.array([[np.cos(a),np.sin(a)]])for a in angles)
        sub=select_stable_subspace(q,folds,threshold=.40)
        self.assertEqual(sub.rank,0);self.assertTrue(sub.optimal_rank_certified)
        p=search_rank_upper(q,folds,threshold=.40,known_feasible_rank=0)
        self.assertEqual(p.final_upper,1);self.assertEqual(p.unresolved_rank_gap,1)

    def test_reject_forged_weights_eigen_tail_and_policy(self):
        q=np.eye(3);folds=(q[:2],q[[0,2]],q[1:])
        p=search_rank_upper(q,folds,threshold=.70,known_feasible_rank=0).certificate
        self.assertFalse(verify_upper_certificate(q,folds,replace(p,weights_counts=(-1,1,1))))
        self.assertFalse(verify_upper_certificate(q,folds,replace(p,weights_counts=(2,2,2))))
        self.assertFalse(verify_upper_certificate(q,folds,replace(p,mixture_eigenvalues=(0.,0.,0.))))
        self.assertFalse(verify_upper_certificate(q,folds,replace(p,obstructed_coefficients=np.zeros_like(p.obstructed_coefficients))))
        self.assertFalse(verify_upper_certificate(q,folds,p,expected_threshold=.75))
        self.assertFalse(verify_upper_certificate(q,(q,q,q),p))
        self.assertFalse(verify_upper_certificate(q,folds,replace(p,tail_rayleigh_upper=0.)))
        with self.assertRaises(ValueError):p.obstructed_coefficients[0,0]=99.

    def test_random_known_feasible_rank_never_contradicted(self):
        for seed in range(10):
            rng=np.random.default_rng(seed);q=np.eye(4)
            folds=tuple(np.linalg.qr(rng.normal(size=(4,3)))[0].T for _ in range(8))
            stable=select_stable_subspace(q,folds,threshold=.60)
            p=search_rank_upper(q,folds,threshold=.60,known_feasible_rank=stable.rank,max_pairs=32,iterations=6)
            self.assertGreaterEqual(p.final_upper,stable.rank)
            self.assertTrue(verify_upper_certificate(q,folds,p.certificate,expected_threshold=.60))
