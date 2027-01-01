import unittest
from dataclasses import replace
import numpy as np
from .anonymous_transition_discovery import profiles,score_all
from .test_anonymous_transition_discovery import data
from .permutation_graph_qualification import PermutationGraphQualification,max_statistic,permutation_test
from .conditional_observer_geometry import ACTIONS
class TestPermutationGraphQualification(unittest.TestCase):
    def setUp(self):
        edges=tuple((a,s,t)for a,(s,t)in zip(ACTIONS,[(2,0),(0,1),(1,0),(2,1),(0,2),(1,2)]));self.f=data('f',edges);self.c=data('c',edges)
    def test_batch_statistic_and_repeat(self):
        X,*_=profiles(self.f);rng=np.random.default_rng(42);xs=np.stack([X[np.arange(len(X))[:,None],np.stack([rng.permutation(6)for _ in X]),:]for _ in range(10)])
        np.testing.assert_allclose(max_statistic(xs),[max(score_all(t))for t in xs],atol=1e-14)
        u=permutation_test(X,seed=12,repetitions=63);v=permutation_test(X,seed=12,repetitions=63);self.assertEqual(u,v);self.assertGreaterEqual(u[1],1/64)
        zero=np.zeros_like(X);self.assertEqual(permutation_test(zero,seed=12,repetitions=63)[1],1.)
    def test_gate_and_revocation(self):
        q=PermutationGraphQualification(self.f,self.c,seed=399,repetitions=127);r=q.read(expected_qualification=q.pin());self.assertIsNotNone(r);self.assertTrue(q.verify(r,expected_qualification=q.pin()));self.assertFalse(q.verify(replace(r,fit_p=0),expected_qualification=q.pin()))
        q.withdraw(self.c[0].source,expected_qualification=q.pin(),expected_source=self.c[0].pin());self.assertFalse(q.verify(r,expected_qualification=q.pin()))
