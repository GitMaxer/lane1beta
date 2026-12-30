import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,sample
from ..y229.test_prefix import fixture
from ..y230.acquire import Candidate
from ..y232.uncertainty import jacobians
from .goal import goal_matrices,choose

class GoalTests(unittest.TestCase):
    def test_exact_goal_contraction_and_input_only(self):
        rng,u,m,truth=fixture(10903,256,.01);x=sample(rng,u);path=('A','B','A');C,fits=goal_matrices(m,'context',((x,path),));K=m.theta.basis.T@m.theta.basis;Ki=np.linalg.inv(K);a=x@m.theta.basis
        end,J=jacobians(a,K,{k:v[0].matrix for k,v in fits.items()},path);diff=end-a;den=max(float(diff@Ki@diff),1e-4)
        for k,(_,P,S) in fits.items():
            known=float(np.trace(Ki@J[k]@np.kron(P,S)@J[k].T))/den
            self.assertAlmostEqual(float(np.trace(P@C[k])),known,places=11)
        pool={k:pairs(rng,u,truth[k],'context',k,'new-'+k,64,noise=.025) for k in truth};c={k:tuple(Candidate(p.source,p.group,p.x) for p in v) for k,v in pool.items()}
        q=((x,('A','A')),);d=choose(m,'context',c,q,8,'goal',seed=7)
        self.assertEqual(d.allocation,(('A',8),('B',0)));self.assertLess(d.predicted_after,d.prior)
        self.assertEqual(d,choose(m,'context',c,q,8,'goal',seed=7))
        # B remains untouched because chosen observations concern A only.
        before=m.read(x,'context','B');theta=m.theta.pin
        for k,i in d.selected:self.assertTrue(m.acquire(pool[k][i]))
        self.assertEqual(m.read(x,'context','A').status,'unqualified')
        self.assertTrue(m.certify('context','A',pairs(rng,u,truth['A'],'context','A','new-val',24)).passed)
        self.assertEqual(m.theta.pin,theta);np.testing.assert_array_equal(before.vector,m.read(x,'context','B').vector)

    def test_equal_budgets_and_frozen_path(self):
        rng,u,m,truth=fixture(10909,512);pool={k:pairs(rng,u,truth[k],'context',k,'new-'+k,64) for k in truth};c={k:tuple(Candidate(p.source,p.group,p.x) for p in v) for k,v in pool.items()}
        q=tuple((sample(rng,u),('A','B','A','A')) for _ in range(8))
        modes={k:choose(m,'context',c,q,16,k,seed=8) for k in ('goal','D_global','D_equal','random_equal')}
        self.assertTrue(all(len(d.selected)==16 and len(set(d.selected))==16 for d in modes.values()))
        self.assertEqual(modes['D_equal'].allocation,(('A',8),('B',8)))
        self.assertEqual(modes['random_equal'].allocation,(('A',8),('B',8)))
        self.assertLessEqual(modes['goal'].predicted_after,modes['D_equal'].predicted_after+1e-12)

if __name__=='__main__':unittest.main()
