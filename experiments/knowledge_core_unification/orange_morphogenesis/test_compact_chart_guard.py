import unittest,numpy as np,torch
from ziwago.core.dendrite import DendriticTree
from .goal_context_owner import Chart
from .branch_local_credit import measured_voltage
from .chart_span_guard import span_inputs
from .compact_chart_guard import compact_chart_guard

class TestCompactGuard(unittest.TestCase):
    def test_certificate_and_stale(self):
        rng=np.random.default_rng(111);d=256
        mean=rng.normal(size=d);alpha=rng.normal(size=(4,d));chart=Chart('a','b',(0.,)*d,tuple(mean),(),tuple(map(tuple,alpha)),(),1.)
        perm=rng.permutation(d);sgn=rng.choice((-1.,1.),size=d)
        def enc(c,x):return x[perm]*sgn
        def v(coef):
            x=enc(chart,mean+coef@alpha);return torch.tensor(np.r_[np.zeros(64),12*x/np.linalg.norm(x)],dtype=torch.float32)[None,:]
        tree=DendriticTree(32,320,7,seed=111);old=[v(rng.normal(size=4)) for _ in range(2)]
        source_rows=torch.cat(old+span_inputs([chart],d,enc)).double()
        g=compact_chart_guard(tree,old,[chart],enc,source_pin='current')
        before=tree.w_syn.clone();x=torch.randn(1,320,generator=torch.Generator().manual_seed(1111));y=measured_voltage(tree,x)+.4
        with self.assertRaises(ValueError):g.step(tree,x,y,expected_source='stale')
        self.assertTrue(torch.equal(before,tree.w_syn))
        for _ in range(40):
            _,_,cert=g.step(tree,x,y,expected_source='current')
            drift=float((source_rows@(tree.w_syn-before).double().T).abs().max())
            self.assertLessEqual(drift,g.bound(tree)+1e-12)
            self.assertLessEqual(g.bound(tree),2e-6)
        for _ in range(30):
            q=v(rng.normal(size=4));self.assertLess(float((q.double()@(tree.w_syn-before).double().T).abs().max()),5e-6)
        self.assertTrue(torch.equal(tree.w_syn[:,:64],before[:,:64]))
