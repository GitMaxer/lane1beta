import copy,sys,unittest
import torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from run import pool_observer
from qualification import verify_tick,summarize
class TestComparator(unittest.TestCase):
    def make(self):
        p=USNeuronPool(5,USNeuronCfg(stochastic=False));p.reset_state(1);return p
    def test_native_observer_preserves_state_and_events(self):
        p=self.make();q=copy.deepcopy(p);trace=[]
        x=torch.tensor([[0.1,0.2,0.5,1.,2.]])
        a=pool_observer(p,2,lambda:3,trace)(x,x,x);b=q.step(x,x,x)
        self.assertTrue(torch.equal(a.s,b.s))
        for k in ("v_s","v_d","v_a","theta","refr","theta_base","energy"):self.assertTrue(torch.equal(getattr(p,k),getattr(q,k)))
        self.assertEqual(len(trace),1);verify_tick(trace[0]);self.assertIsNone(sys.gettrace())
    def test_real_native_event(self):
        p=self.make();p.v_s.fill_(-20);p.theta.fill_(-70);trace=[];x=torch.zeros(1,5);a=pool_observer(p,0,lambda:1,trace)(x,x,x)
        self.assertGreater(trace[0]["raw_supra"],0);self.assertEqual(trace[0]["emitted"],int(a.s.sum()));verify_tick(trace[0])
    def test_refuse_fabricated_emission(self):
        p=self.make();r=[];x=torch.zeros(1,5);pool_observer(p,0,lambda:1,r)(x,x,x)
        r[0]["emitted"]=1
        with self.assertRaises(ValueError):verify_tick(r[0])
    def test_aggregate_native_counts(self):
        p=self.make();r=[];x=torch.zeros(1,5);pool_observer(p,0,lambda:1,r)(x,x,x)
        o=summarize(r+r);self.assertEqual(o["cells"],10);self.assertEqual(o["active_pool_ticks"],2)
if __name__=="__main__":unittest.main()
