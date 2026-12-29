import unittest
import numpy as np
from relational_witness import endpoint_decode,classify,run as witness_run
from relational_adaptive_corrected import run_policy,run as adaptive_run

class RelationalEvidence(unittest.TestCase):
    def test_strict_filter_never_relaxes_geometric_threshold(self):
        q=np.array([[[0.,0.]]]); s=np.array([[[0.,0.],[0.,0.]],[[1.,0.],[1.,0.]]])
        ids=np.array([5,6]);edges=np.array([[0,1],[2,3]])
        for gate in ('one','two','either'):
            selected,ok=classify(q,s,ids,edges,np.array([[2,3]]),.5,gate)
            self.assertFalse(ok.any())
    def test_observed_endpoint_requires_repeated_agreement(self):
        c=np.eye(2);x=np.array([[[[1.,0.],[0.,1.]],[[0.,1.],[0.,1.]]]])
        np.testing.assert_array_equal(endpoint_decode(x,c),np.array([[-1,1]]))
    def test_fixed_probe_caps_even_unavailable(self):
        edges=np.array([[0,1,2,3],[2,3,4,5]])
        r=np.random.default_rng(7)
        for k in (1,2,4):
            pred,n,c=run_policy([0,1],np.array([-1,-1,-1,-1]),edges,np.ones(4),f'fixed{k}',r)
            self.assertEqual(n,k);self.assertEqual(pred,-1)
    def test_known_independent_and_coherent_alias(self):
        a=witness_run(2927,'additive')['gate']
        self.assertGreater(a['two']['known']['correct_accepted'],.9)
        self.assertLess(a['two']['alias_independent']['source_any_accepted'],.2)
        self.assertGreater(a['two']['alias_coherent']['source_any_accepted'],.9)
    def test_adaptive_risk_is_not_guarantee(self):
        a=adaptive_run(3137,.1)['out']
        self.assertGreater(a['known_risk_bits']['correct_accepted'],.9)
        self.assertGreater(a['coherent_alias_risk_bits']['wrong_accepted'],.9)
        self.assertLess(a['partial_alias_risk_bits']['wrong_accepted'],a['partial_alias_greedy']['wrong_accepted'])
if __name__=='__main__':unittest.main()
