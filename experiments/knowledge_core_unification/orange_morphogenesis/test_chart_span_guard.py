import unittest,numpy as np,torch
from ziwago.core.dendrite import DendriticTree
from .goal_context_owner import Chart
from .branch_local_credit import measured_voltage
from .chart_span_guard import chart_guard
class TestChartSpan(unittest.TestCase):
    def test_unseen_linear_combination(self):
        rng=np.random.default_rng(109);d=256
        mean=rng.normal(size=d);alpha=rng.normal(size=(4,d));chart=Chart('a','b',(0.,)*d,tuple(mean),(),tuple(map(tuple,alpha)),(),1.)
        perm=rng.permutation(d);sgn=rng.choice((-1.,1.),size=d)
        def enc(c,x):return x[perm]*sgn
        def v(coef):
            x=enc(chart,mean+coef@alpha);return torch.tensor(np.r_[np.zeros(64),12*x/np.linalg.norm(x)],dtype=torch.float32)[None,:]
        tree=DendriticTree(32,320,7,seed=109);guard=chart_guard(tree,[v(rng.normal(size=4)) for _ in range(2)],[chart],enc)
        before=tree.w_syn.clone();x=torch.randn(1,320,generator=torch.Generator().manual_seed(1091));y=measured_voltage(tree,x)+.4
        for _ in range(40):guard.step(tree,x,y,eta=.005)
        self.assertLessEqual(guard.drift(tree,before),2e-6)
        for _ in range(30):
            q=v(rng.normal(size=4));self.assertLess(float((q.double()@(tree.w_syn-before).double().T).abs().max()),5e-6)
