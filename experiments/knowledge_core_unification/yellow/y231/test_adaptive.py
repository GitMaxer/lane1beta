import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,pairs,sample,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from ..y230.acquire import Candidate
from .adaptive import learn,policy_mode,BUDGETS

class AdaptiveTests(unittest.TestCase):
    def test_acquisition_scope_and_validation_independence(self):
        rng=np.random.default_rng(10401);u=np.linalg.qr(rng.normal(size=(256,8)))[0]
        theta=learn_theta(256,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48));mat=orthogonal(rng,8)
        p=pairs(rng,u,mat,'ctx','A','fit',128,noise=.01);cand=tuple(Candidate(x.source,x.group,x.x) for x in p)
        vals=tuple(pairs(rng,u,mat,'ctx','A',f'val-{i}',32,noise=.01) for i in range(4))
        m=Memory(theta);cond,h=learn(m,'ctx','A',cand,p,vals,seed=9)
        self.assertIn(h[-1].budget,BUDGETS);self.assertEqual(len(m.active('ctx','A')),h[-1].budget)
        self.assertEqual(m.theta.pin,theta.pin);self.assertTrue(h[-1].admitted)
        self.assertEqual(policy_mode(theta,cand)[0],'random')
        x=sample(rng,u);np.testing.assert_allclose(m.read(x,'ctx','A').vector,act(x,u,mat),atol=.01)
    def test_cluster_chooses_D(self):
        rng=np.random.default_rng(10409);u=np.linalg.qr(rng.normal(size=(256,8)))[0]
        theta=learn_theta(256,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48));cand=[]
        for i in range(128):
            a=rng.normal(size=8);a[2:]*=.03 if i<115 else 1; x=u@a
            cand.append(Candidate(f's{i}',f'g{i}',x))
        self.assertEqual(policy_mode(theta,tuple(cand))[0],'D')

if __name__=='__main__':unittest.main()
