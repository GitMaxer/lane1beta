import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,pairs,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from .acquire import Candidate,select

class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(10301);self.u=np.linalg.qr(self.rng.normal(size=(256,8)))[0]
        self.t=learn_theta(256,8,pairs(self.rng,self.u,orthogonal(self.rng,8),'basis','r','basis',48))
        self.p=pairs(self.rng,self.u,orthogonal(self.rng,8),'ctx','A','pool',128)
        self.x=tuple(Candidate(p.source,p.group,p.x) for p in self.p)

    def test_exact_input_only_and_nested(self):
        for mode in ('D','A','random'):
            a=select(self.t,self.x,16,mode,seed=77);b=select(self.t,self.x,40,mode,seed=77)
            self.assertEqual(a.indices,b.indices[:16]);self.assertEqual(len(set(b.indices)),40);self.assertGreater(b.logdet,a.logdet)
            # Target permutation is deliberately not representable in selector input.
            shuffled=[Pair(p.context,p.role,p.group,p.source,p.revision,p.x,self.p[(i+1)%len(self.p)].y) for i,p in enumerate(self.p)]
            same=tuple(Candidate(p.source,p.group,p.x) for p in shuffled)
            self.assertEqual(b,select(self.t,same,40,mode,seed=77))
        with self.assertRaises(ValueError):select(self.t,self.x[:5]+(self.x[0],),4)
        with self.assertRaises(ValueError):select(self.t,tuple(self.p),16)

    def test_real_mutation_and_protected_other(self):
        m=Memory(self.t);s=select(self.t,self.x,24,'D');truth=orthogonal(self.rng,8)
        # Same selected sensory inputs, independently witnessed target relation.
        for i in s.indices:
            p=self.p[i];self.assertTrue(m.acquire(Pair('ctx','A',p.group,p.source,0,p.x,act(p.x,self.u,truth))))
        self.assertTrue(m.certify('ctx','A',pairs(self.rng,self.u,truth,'ctx','A','val',24)).passed)
        mat=orthogonal(self.rng,8)
        for p in pairs(self.rng,self.u,mat,'ctx','B','other-fit',24):self.assertTrue(m.acquire(p))
        self.assertTrue(m.certify('ctx','B',pairs(self.rng,self.u,mat,'ctx','B','other-val',24)).passed)
        x=sample(self.rng,self.u);before=m.read(x,'ctx','A');protected=m.read(x,'ctx','B');pin=m.theta.pin
        changed=orthogonal(self.rng,8)
        for p in m.active('ctx','A'):
            self.assertTrue(m.revoke(p.pin));self.assertTrue(m.acquire(Pair(p.context,p.role,p.group,p.source,1,p.x,act(p.x,self.u,changed))))
        self.assertEqual(m.read(x,'ctx','A').status,'unqualified')
        self.assertTrue(m.certify('ctx','A',pairs(self.rng,self.u,changed,'ctx','A','new-val',24)).passed)
        after=m.read(x,'ctx','A');self.assertNotEqual(before.memory_pin,after.memory_pin)
        self.assertEqual(m.theta.pin,pin);np.testing.assert_array_equal(protected.vector,m.read(x,'ctx','B').vector)
        np.testing.assert_allclose(after.vector,act(x,self.u,changed),atol=1e-7)

if __name__=='__main__':unittest.main()
