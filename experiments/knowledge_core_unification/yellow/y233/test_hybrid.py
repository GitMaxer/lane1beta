import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,pairs
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import learn_theta
from ..y230.acquire import Candidate,select
from .hybrid import choose

class HybridTests(unittest.TestCase):
    def test_nested_and_initial_random(self):
        rng=np.random.default_rng(10601);u=np.linalg.qr(rng.normal(size=(256,8)))[0];t=learn_theta(256,8,pairs(rng,u,orthogonal(rng,8),'basis','r','cal',48));cand=[]
        for i in range(160):
            a=rng.normal(size=8);a[2:]*=.03 if i<140 else 1
            cand.append(Candidate(f's{i}',f'g{i}',u@a))
        cand=tuple(cand);a=choose(t,cand,16,seed=7);b=choose(t,cand,40,seed=7)
        self.assertEqual(a.selection.indices,b.selection.indices[:16]);self.assertEqual(a.selection.indices[:8],select(t,cand,8,'random',seed=7).indices)
        self.assertGreater(b.repairs,0);self.assertLess(b.selection.condition,select(t,cand,40,'random',seed=7).condition)

if __name__=='__main__':unittest.main()
