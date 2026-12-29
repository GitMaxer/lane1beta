import copy,unittest
from types import SimpleNamespace
import torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from run import cap_scope
class TestNativeCap(unittest.TestCase):
    def make(self):
        p=USNeuronPool(5,USNeuronCfg(stochastic=False));p.reset_state(1);return p
    def host(self,p):return SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(pyr=p)]))
    def test_explicit_native_cap_exact(self):
        p=self.make();q=copy.deepcopy(p);x=torch.ones(1,5);z=torch.zeros_like(x)
        with cap_scope(self.host(p),20.):a=p.step(x,z,z)
        b=q.step(x,z,z)
        for k in ("v_s","v_d","v_a","theta","refr","theta_base"):self.assertTrue(torch.equal(getattr(p,k),getattr(q,k)))
        self.assertTrue(torch.equal(a.s,b.s));self.assertFalse(hasattr(p,"basal_rise_cap_ms"))
    def test_basal_attack_not_direct_spike(self):
        p=self.make();q=copy.deepcopy(p);x=torch.ones(1,5);z=torch.zeros_like(x)
        with cap_scope(self.host(p),4.):p.step(x,z,z)
        q.step(x,z,z);self.assertGreater(float(p.v_d.mean()),float(q.v_d.mean()));self.assertFalse(hasattr(p,"basal_rise_cap_ms"))
    def test_exception_restores_cap(self):
        p=self.make();p.basal_rise_cap_ms=20.
        with self.assertRaises(RuntimeError):
            with cap_scope(self.host(p),8.):raise RuntimeError("abort")
        self.assertEqual(p.basal_rise_cap_ms,20.)
    def test_non_native_baseline_refused(self):
        p=self.make();p.basal_rise_cap_ms=3.
        with self.assertRaises(RuntimeError):
            with cap_scope(self.host(p),8.):pass
        self.assertEqual(p.basal_rise_cap_ms,3.)
if __name__=="__main__":unittest.main()
