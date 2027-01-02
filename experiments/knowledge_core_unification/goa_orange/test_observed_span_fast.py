"""Complement upper pruning exact final parity and boundary protection."""
import unittest
from unittest.mock import patch
import numpy as np
from itertools import combinations
from .observed_span import witness_span_frontier_comparison,_exact_coeff,project_observed_span
from .observed_span_fast import witness_span_frontier_fast,complement_probe
from .observed_intermediate_hkb import read_observed_rows,project_with_current_rows
from .test_observed_span import fixture

def same_plan(a,b):
    return (a.coordinate_indices==b.coordinate_indices and a.block_indices==b.block_indices
            and a.exact_rank==b.exact_rank and a.numeric_known_source_rank==b.numeric_known_source_rank
            and a.leakage_singular_values==b.leakage_singular_values and a.null_tolerance==b.null_tolerance
            and a.null_residual==b.null_residual and a.budget==b.budget and a.candidates_evaluated==b.candidates_evaluated
            and a.objective==b.objective and a.inferred_sensitivity==b.inferred_sensitivity
            and a.observed_sensitivity==b.observed_sensitivity and np.array_equal(a.exact_coefficients,b.exact_coefficients))

class ComplementPlannerTests(unittest.TestCase):
    def assert_parity(self,R,W,blocks,budgets):
        raw,cond=witness_span_frontier_comparison(R,W,blocks,budgets)
        f=witness_span_frontier_fast(R,W,blocks,budgets)
        self.assertIsNone(f.fallback_reason)
        self.assertTrue(all(same_plan(a,b)for a,b in zip((*raw,*cond),(*f.lexicographic,*f.conditioned),strict=True)))
        return f

    def test_exact_cost_conditioning_and_rank_parity(self):
        for seed in range(4):
            rng=np.random.default_rng(seed);R=np.linalg.qr(rng.normal(size=(8,2)))[0].T
            W=rng.normal(size=(8,3));blocks=tuple((i,)for i in range(8))
            f=self.assert_parity(R,W,blocks,(0,2,4,6,8))
            self.assertGreater(f.pruned,0)
            # Observation-only, paired coordinate blocks.
            self.assert_parity(np.zeros((0,8)),W,tuple((i,i+1)for i in range(0,8,2)),(0,2,4,6,8))

    def test_all_subsets_bound_never_underestimates_strict_rank(self):
        rng=np.random.default_rng(42);R=np.linalg.qr(rng.normal(size=(8,3)))[0].T;W=rng.normal(size=(8,4))
        for n in range(9):
            for ids in combinations(range(8),n):
                p=complement_probe(R,W,ids);N,*_=_exact_coeff(R,W,ids)
                self.assertGreaterEqual(p.upper_rank,N.shape[1])

    def test_near_boundary_ambiguity_fails_closed(self):
        # Restricted R has a tiny nonzero singular near original threshold;
        # no optimistic prune of exact complement direction.
        R=np.array([[1.,1e-13,0.]])
        R/=np.linalg.norm(R);W=np.array([[1.,0.],[0.,1.],[0.,1e-13]])
        blocks=((0,),(1,),(2,))
        p=complement_probe(R,W,(0,));self.assertEqual(p.upper_rank,2)
        self.assertIsNotNone(p.guard_reason)
        f=self.assert_parity(R,W,blocks,(0,1,2,3))
        self.assertGreater(f.guarded_probes,0)
        # Near machine-null downstream leakage, preserve exact strict
        # classification/refusal rather than treating as known direction.
        R=np.eye(3)[:1];W=np.array([[1.,0.],[0.,1e-12],[1e-15,0.]])
        self.assert_parity(R,W,blocks,(0,1,2,3))

    def test_exact_projection_and_conflict_status_parity(self):
        R=np.array([[1.,.01]]);R/=np.linalg.norm(R);W=np.eye(2);blocks=((0,),(1,))
        f=self.assert_parity(R,W,blocks,(1,2))
        p=f.conditioned[0];y=np.array([.5,.4]);u=y@R.T+.01
        a=project_observed_span(R,W,np.zeros(2),u,p.coordinate_indices,y[list(p.coordinate_indices)],p)
        self.assertEqual(a.status,"conditional_exact_candidate_only")
        from .observed_span import prefix_witness_span
        full=prefix_witness_span(R,W,blocks,budget=2)
        bad=project_observed_span(R,W,np.zeros(2),u,full.coordinate_indices,y,full)
        self.assertEqual(bad.status,"observed_candidate_conflict")

    def test_actual_hkb_current_qualification_same_under_test_patch(self):
        b,kw,req,full,x,data=fixture(seed=631,d=8);bundle=read_observed_rows(b,requests=req,**kw).bundle
        R=np.eye(8)[:2];W=np.eye(8)[:,[4,6]]
        original=project_with_current_rows(b,bundle,R,W,np.zeros(8),x@R.T,budget=4)
        def fast(R,W,blocks,budgets):
            f=witness_span_frontier_fast(R,W,blocks,budgets);return f.lexicographic,f.conditioned
        with patch("experiments.knowledge_core_unification.goa_orange.observed_intermediate_hkb.witness_span_frontier_comparison",side_effect=fast):
            trial=project_with_current_rows(b,bundle,R,W,np.zeros(8),x@R.T,budget=4)
            conflict=project_with_current_rows(b,bundle,R,W,np.zeros(8),x@R.T+1.,budget=4)
        self.assertEqual(original.status,trial.status);self.assertEqual(original.projection,trial.projection)
        self.assertTrue(same_plan(original.plan,trial.plan));self.assertEqual(original.pins,trial.pins)
        self.assertEqual(original.hkb_calls,trial.hkb_calls)
        self.assertEqual(conflict.status,"observed_candidate_conflict")
