import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,sample
from ..y229.test_prefix import fixture
from .uncertainty import jacobians,propagate,UncertaintyPlan

class UncertaintyTests(unittest.TestCase):
    def test_repeated_shared_parameter_quadratic(self):
        a=np.array([1.]);K=np.eye(1);R={'A':np.zeros((1,1))};cov={'A':(np.eye(1),np.eye(1)*.01)}
        for n in (1,2,8,32):
            end,s,i=propagate(a,K,R,('A',)*n,cov)
            self.assertEqual(end[0],1.)
            self.assertAlmostEqual(s[0,0],.01*n*n);self.assertAlmostEqual(i[0,0],.01*n)

    def test_noncommuting_jacobian_finite_difference(self):
        rng=np.random.default_rng(10501);r=4;K=np.eye(r)+.01*np.ones((r,r));a=rng.normal(size=r);R={k:rng.normal(size=(r,r))*.08 for k in ('A','B')};roles=('A','B','A','A','B')
        end,J=jacobians(a,K,R,roles)
        for role in R:
            for i in range(r):
                for j in range(r):
                    left={k:v.copy() for k,v in R.items()};right={k:v.copy() for k,v in R.items()};left[role][i,j]+=1e-6;right[role][i,j]-=1e-6
                    l,_=jacobians(a,K,left,roles);rr,_=jacobians(a,K,right,roles)
                    np.testing.assert_allclose((l-rr)/2e-6,J[role][:,i*r+j],atol=2e-9)
        c={k:(np.eye(r)*.2,np.eye(r)*.01) for k in R}
        e,s,ind=propagate(a,K,R,roles,c)
        explicit=sum(J[k]@np.kron(*c[k])@J[k].T for k in R)
        np.testing.assert_allclose(e,end,atol=1e-14);np.testing.assert_allclose(s,explicit,atol=1e-12)
        self.assertGreaterEqual(np.min(np.linalg.eigvalsh(s)),-1e-12)

    def test_actual_m_and_revocation(self):
        rng,u,m,truth=fixture(10513,256,.01);roles=('A','B','A','B');cal={k:pairs(rng,u,truth[k],'context',k,'uncal-'+k,24,noise=.01) for k in truth}
        p=UncertaintyPlan.compile(m,'context',roles,cal);self.assertIsNotNone(p);x=sample(rng,u);r=p.evaluate(x);ref=m.compose(x,'context',roles)[-1]
        self.assertEqual(r.status,ref.status);self.assertFalse(r.execution_permitted)
        if r.prediction is not None:
            np.testing.assert_array_equal(r.prediction,ref.vector);self.assertGreaterEqual(r.calibrated_var,r.shared_var-1e-15)
        with self.assertRaises(ValueError):UncertaintyPlan.compile(m,'context',roles,{'A':m.active('context','A'),'B':cal['B']})
        m.revoke(m.active('context','A')[0].pin);self.assertEqual(p.evaluate(x).status,'stale')

if __name__=='__main__':unittest.main()
