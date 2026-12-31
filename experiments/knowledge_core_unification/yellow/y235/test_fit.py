import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from .robust_fit import RobustMemory,fit

class FitTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(10807);self.u=np.linalg.qr(self.rng.normal(size=(256,8)))[0]
        self.t=learn_theta(256,8,pairs(self.rng,self.u,orthogonal(self.rng,8),'basis','r','cal',48));self.mat=np.eye(8)+.3*orthogonal(self.rng,8)
    def test_external_rows_retained_and_revision_invalidates(self):
        m=RobustMemory(self.t);rows=pairs(self.rng,self.u,self.mat,'ctx','A','fit',40,noise=.01)
        for p in rows:self.assertTrue(m.acquire(p))
        self.assertTrue(m.certify('ctx','A',pairs(self.rng,self.u,self.mat,'ctx','A','val',32,noise=.01)).passed)
        self.assertEqual(len(m.active('ctx','A')),40);self.assertGreater(m.fit_info['ctx','A'].effective_n,8)
        self.assertEqual(m.theta.pin,self.t.pin)
        pin=m.active('ctx','A')[0].pin;self.assertTrue(m.revoke(pin))
        self.assertEqual(m.read(sample(self.rng,self.u),'ctx','A').status,'unqualified')
    def test_robust_fit_not_majority_authority(self):
        m=RobustMemory(self.t);rows=pairs(self.rng,self.u,self.mat,'ctx','A','fit',40)
        alternative=np.eye(8)-.8*orthogonal(self.rng,8)
        for i,p in enumerate(rows):
            y=act(p.x,self.u,alternative) if i%4==0 else p.y
            self.assertTrue(m.acquire(Pair('ctx','A',p.group,p.source,p.revision,p.x,y)))
        vals=pairs(self.rng,self.u,self.mat,'ctx','A','val',32)
        c=m.certify('ctx','A',vals)
        self.assertTrue(c is None or not c.passed);self.assertEqual(m.read(sample(self.rng,self.u),'ctx','A').status,'unqualified')
        self.assertEqual(len(m.active('ctx','A')),40)
    def test_unweighted_equal_when_no_noise(self):
        rows=pairs(self.rng,self.u,self.mat,'ctx','A','fit',40)
        r,info=fit(self.t,rows);self.assertIsNotNone(r);base=Memory(self.t)._fit(rows)
        np.testing.assert_allclose(r[0],base[0],atol=1e-8)

if __name__=='__main__':unittest.main()
