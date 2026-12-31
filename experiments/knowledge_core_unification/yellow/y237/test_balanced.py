import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,sample
from ..y229.test_prefix import fixture
from ..y230.acquire import Candidate
from .balanced import choose_balanced

class BalanceTests(unittest.TestCase):
    def test_quota_and_both_goal_reductions(self):
        rng,u,m,truth=fixture(11003,256,.01)
        p={k:pairs(rng,u,truth[k],'context',k,'new-'+k,64,noise=.025) for k in truth};c={k:tuple(Candidate(x.source,x.group,x.x) for x in v) for k,v in p.items()}
        q=tuple((sample(rng,u),('A','A')) for _ in range(12));protect=tuple((sample(rng,u),('B','B')) for _ in range(12));d=choose_balanced(m,'context',c,q,protect)
        self.assertEqual(len(set(d.selected)),16);self.assertTrue(all(v>=4 for _,v in d.allocation));self.assertLess(d.target_after,d.target_before);self.assertLess(d.protected_after,d.protected_before)
        self.assertEqual(d,choose_balanced(m,'context',c,q,protect))

if __name__=='__main__':unittest.main()
