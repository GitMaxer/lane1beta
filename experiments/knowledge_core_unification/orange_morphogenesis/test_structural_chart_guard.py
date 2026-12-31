import unittest,numpy as np,torch
from ziwago.core.dendrite import DendriticTree
from .goal_context_owner import Chart
from .compact_chart_guard import compact_chart_guard,structural_chart_guard
from .chart_span_guard import span_inputs
from .branch_local_credit import measured_voltage

class TestStructuralChart(unittest.TestCase):
    def test_float_rounding_not_domain_rank(self):
        rng=np.random.default_rng(120);d=256;mean=rng.normal(size=d);alpha=rng.normal(size=(4,d));chart=Chart('a','b',(0.,)*d,tuple(mean),(),tuple(map(tuple,alpha)),(),1.)
        def enc(c,x):return x
        old=[]
        for _ in range(24):
            x=mean+rng.normal(size=4)@alpha;old.append(torch.tensor(np.r_[np.zeros(64),12*x/np.linalg.norm(x)],dtype=torch.float32)[None,:])
        t=DendriticTree(32,320,7,seed=120);a=compact_chart_guard(t,old,[chart],enc,source_pin='current');b=structural_chart_guard(t,old,[chart],enc,source_pin='current')
        self.assertLessEqual(sum(b.ranks()),sum(a.ranks()));self.assertTrue(all(k<=5 for k in b.ranks()))
        w=t.w_syn.clone();x=torch.randn(1,320);y=measured_voltage(t,x)+.4;src=torch.cat([v.double() for v in old]+span_inputs([chart],d,enc,dtype=torch.float64))
        for _ in range(40):
            b.step(t,x,y,expected_source='current')
            drift=float((src@(t.w_syn-w).double().T).abs().max());self.assertLessEqual(drift,b.bound(t)+1e-12);self.assertLessEqual(b.bound(t),2e-6)
