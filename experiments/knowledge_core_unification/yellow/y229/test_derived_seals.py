"""Derived-plan compile seals: source pins alone do not authenticate computed arrays."""
import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import sample,pairs
from .test_prefix import fixture
from .recurrence import Program
from .prefix import PrefixProgram
from ..y232.uncertainty import UncertaintyPlan
from ..y234.robust import RobustPlan

class DerivedSealTests(unittest.TestCase):
    def test_prefix_and_program_replacement_refuse(self):
        rng,u,m,_=fixture(10111,256)
        roles=("A","B","A");p=PrefixProgram.compile(m,"context",roles)
        q=sample(rng,u);self.assertTrue(p.current())
        self.assertEqual(p.run(q).status,m.compose(q,"context",roles)[-1].status)
        bad=replace(p,prefixes=np.zeros_like(p.prefixes))
        self.assertFalse(bad.current());self.assertEqual(bad.run(q).status,'stale')
        with self.assertRaises(ValueError):replace(bad,_seal=bad.fingerprint())
        original=Program.compile(m,"context",roles)
        self.assertTrue(original.current())
        malformed=replace(original,K=np.zeros_like(original.K))
        self.assertFalse(malformed.current());self.assertEqual(malformed.run(q).status,'stale')

    def test_uncertainty_and_robust_covariance_replacement_refuse(self):
        rng,u,m,truth=fixture(10513,256,.01)
        roles=("A","B","A","B")
        cal={k:pairs(rng,u,truth[k],"context",k,"uncal-"+k,24,noise=.01) for k in truth}
        p=UncertaintyPlan.compile(m,"context",roles,cal);r=RobustPlan.compile(m,"context",roles,cal)
        self.assertTrue(p.current() and r.current())
        bad=replace(p,covs=tuple((np.zeros_like(P),np.zeros_like(S)) for P,S in p.covs))
        self.assertFalse(bad.current())
        q=sample(rng,u);self.assertEqual(bad.evaluate(q).status,'stale')
        with self.assertRaises(ValueError):replace(bad,_seal=bad.fingerprint())
        bad_r=replace(r,factors=tuple(np.zeros_like(F) for F in r.factors))
        self.assertFalse(bad_r.current())
        denied=bad_r.evaluate(q)
        self.assertIsNone(denied.robust_score);self.assertIsNone(denied.scaled_score)
