"""Independent frozen-feature geometry tests; no production checkpoint."""
import unittest
import numpy as np
from tools.probes.sll_minimal_intervention import minimal_intervention as solve, verify_minimal_intervention as verify


class MinimalInterventionTests(unittest.TestCase):
    def test_two_column_analytic_unit_sphere_minimum(self):
        x=np.array([[0.,1.]])
        w=np.array([[1.,1.],[0.,0.]],dtype=np.float32)
        kw=dict(radius=.6)
        r=solve(x,w,[0],[0],[1],.4,**kw)
        self.assertEqual(r['status'],'VERIFIED_FROZEN_FEATURE_CANDIDATE')
        exact=np.sqrt(4*(1-np.sqrt(1-.2**2)))
        self.assertLessEqual(r['minimum_delta_lower_bound'],exact)
        self.assertGreaterEqual(r['minimum_delta_upper_bound']+1e-7,exact)
        self.assertLess(r['minimum_delta_upper_bound']-exact,.02)
        patch=r['candidate']
        v=verify(x,w,[0],[0],[1],.4,**kw,candidate_columns=patch['column_indices'],candidate_values=patch['values'])
        self.assertTrue(v['verified']);self.assertEqual(v,r['verification'])
        np.testing.assert_array_equal(w,[[1.,1.],[0.,0.]])

    def test_protected_free_sphere_geometry(self):
        q=np.array([[1.],[0.],[0.]])
        w=np.array([[.6,.6],[.8,.8],[0.,0.]],dtype=np.float32)
        x=np.array([[0.,0.,1.]])
        kw=dict(radius=.6,protected_basis=q,protected_radius=1e-7)
        r=solve(x,w,[0],[0],[1],.3,**kw)
        self.assertEqual(r['status'],'VERIFIED_FROZEN_FEATURE_CANDIDATE')
        p=r['candidate'];self.assertTrue(verify(x,w,[0],[0],[1],.3,**kw,candidate_columns=p['column_indices'],candidate_values=p['values'])['verified'])
        np.testing.assert_array_equal(p['values'][0],w[0])
        self.assertLessEqual(r['verification']['protected_drift_frobenius'],1e-7)

    def test_budget_bound_and_zero_columns(self):
        w=np.array([[1.,1.,0.],[0.,0.,0.]],dtype=np.float32)
        x=np.array([[0.,1.]])
        r=solve(x,w,[0],[0],[1],.4,radius=.1)
        self.assertEqual(r['status'],'NUMERICAL_BUDGET_INFEASIBLE')
        self.assertGreater(r['minimum_delta_lower_bound'],.1)
        self.assertIsNone(r['candidate'])
        r=solve(x,w,[0],[0],[2],.2,radius=.5)
        self.assertEqual(r['status'],'VERIFIED_FROZEN_FEATURE_CANDIDATE')
        np.testing.assert_array_equal(r['candidate']['values'][:,1],w[:,2])
        self.assertEqual(r['verification']['changed_columns'],1)
        r=solve(x,w,[0],[0],[1],.2,radius=1.,mutable_columns=[False,False,True])
        self.assertIsNone(r['candidate'])

    def test_already_satisfied_and_inconclusive(self):
        x=np.array([[1.,0.]])
        w=np.array([[1.,-1.],[0.,0.]],dtype=np.float64)
        r=solve(x,w,[0],[0],[1],1.,radius=0.)
        self.assertEqual(r['status'],'ALREADY_SATISFIED')
        self.assertEqual(r['minimum_delta_upper_bound'],0.)
        r=solve(x,w,[0],[0],[1],2.1,radius=2.)
        self.assertEqual(r['status'],'NUMERICAL_CONSTRAINT_INFEASIBLE');self.assertIsNone(r['candidate'])

    def test_nonzero_protection_tolerance_in_lower_bound(self):
        # A known feasible update along the protected dimension is allowed by
        # explicit epsilon; the lower bound cannot assume epsilon == 0.
        x=np.array([[0.,1.]])
        w=np.array([[1.,1.],[0.,0.]],dtype=np.float64)
        q=np.array([[0.],[1.]])
        r=solve(x,w,[0],[0],[1],.2,radius=.2,protected_basis=q,protected_radius=.2)
        self.assertNotEqual(r['status'],'NUMERICAL_BUDGET_INFEASIBLE')
        self.assertLessEqual(r['minimum_delta_lower_bound'],.2)

    def test_independent_verification_rejects_tampered_patch(self):
        x=np.array([[0.,1.]])
        w=np.array([[1.,1.],[0.,0.]],dtype=np.float32)
        kw=dict(radius=.6,mutable_columns=[True,False])
        r=solve(x,w,[0],[0],[1],.3,**kw);patch=r['candidate']
        self.assertIsNotNone(patch)
        altered=patch['values'].copy();altered[:,1]*=-1
        with self.assertRaises(ValueError):
            verify(x,w,[0],[0],[1],.3,**kw,candidate_columns=patch['column_indices'],candidate_values=altered)
        with self.assertRaises(ValueError):
            verify(x,w,[0],[0],[1],.3,**kw,candidate_columns=[1,0],candidate_values=patch['values'])
        with self.assertRaises(ValueError):
            verify(x,w,[0],[0],[1],.3,**kw,candidate_columns=[0,1],candidate_values=patch['values'].astype(np.float64))
        self.assertFalse(verify(x,w,[0],[0],[1],.3,radius=0.,mutable_columns=[True,False],
            candidate_columns=[0,1],candidate_values=patch['values'])['verified'])
        self.assertFalse(verify(x,w,[0],[0],[1],.3,**kw,
            candidate_columns=[0,1],candidate_values=w)['verified'])

    def test_random_known_feasible_bounds_and_candidate_verification(self):
        rng=np.random.default_rng(42);success=0
        for _ in range(20):
            d,v,m=8,6,9
            x=rng.normal(size=(m,d));w=rng.normal(size=(d,v));w/=np.linalg.norm(w,axis=0)
            final=w+.025*rng.normal(size=w.shape);final/=np.linalg.norm(final,axis=0)
            y=rng.integers(v,size=m);z=(y+rng.integers(1,v,size=m))%v
            target=np.einsum('ij,ij->i',x,final[:,y].T-final[:,z].T)-1e-7
            exact_upper=np.linalg.norm(final-w)
            r=solve(x,w,np.arange(m),y,z,target,radius=exact_upper+1e-7,sweeps=64)
            self.assertLessEqual(r['minimum_delta_lower_bound'],exact_upper+1e-7)
            self.assertNotIn(r['status'],('NUMERICAL_BUDGET_INFEASIBLE','NUMERICAL_CONSTRAINT_INFEASIBLE'))
            if r['candidate'] is not None:
                c=r['candidate'];success+=1
                self.assertTrue(verify(x,w,np.arange(m),y,z,target,radius=exact_upper+1e-7,
                    candidate_columns=c['column_indices'],candidate_values=c['values'])['verified'])
        # The heuristic is not required to find every feasible spherical patch.
        self.assertGreaterEqual(success,10)


if __name__=='__main__':
    unittest.main()
