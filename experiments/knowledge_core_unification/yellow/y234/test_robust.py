import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,sample
from ..y229.test_prefix import fixture
from ..y232.uncertainty import jacobians
from .robust import factor_covariance,RobustPlan,hc3

class RobustTests(unittest.TestCase):
    def test_exact_factor_covariance_and_shared_reuse(self):
        rng=np.random.default_rng(10701);r=4;K=np.eye(r);R={'A':rng.normal(size=(r,r))*.1,'B':rng.normal(size=(r,r))*.1};a=rng.normal(size=r);_,J=jacobians(a,K,R,('A','B','A'))
        F={k:rng.normal(size=(24,r*r)) for k in R}
        known=sum(J[k]@(F[k].T@F[k])@J[k].T for k in R)
        np.testing.assert_allclose(factor_covariance(J,F),known,atol=1e-10)
    def test_actual_fit_and_current_pins(self):
        rng,u,m,truth=fixture(10709,512,.01);roles=('A','B','A');cal={k:pairs(rng,u,truth[k],'context',k,'uncal-'+k,24,noise=.01) for k in truth}
        p=RobustPlan.compile(m,'context',roles,cal);self.assertIsNotNone(p);x=sample(rng,u);r=p.evaluate(x)
        self.assertEqual(p.factors[0].shape,(40,64));self.assertFalse(r.execution_permitted)
        if r.original.prediction is not None:self.assertGreaterEqual(r.scaled_score,r.robust_score-1e-14)
        m.revoke(m.active('context','A')[0].pin);self.assertEqual(p.evaluate(x).original.status,'stale')

if __name__=='__main__':unittest.main()
